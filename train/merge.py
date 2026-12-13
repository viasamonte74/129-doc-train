"""Fold a LoRA adapter into the base weights and write a submission-ready model folder.

Works directly on the base safetensors files, so every tensor name, shape and dtype stays identical to
Qwen/Qwen3.5-4B (including the mtp.* tensors that transformers does not load) and the weights stay bf16.

Usage: python merge.py runs/r1/final merged/r1
"""
import json, os, re, shutil, sys, glob
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from common import base_path

adapter, out = sys.argv[1], sys.argv[2]
BASE = base_path()
cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
r, alpha = cfg["r"], cfg["lora_alpha"]
scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
sd = load_file(os.path.join(adapter, "adapter_model.safetensors"))
pairs = {}
for k, v in sd.items():
    m = re.match(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight$", k)
    assert m, f"unexpected adapter tensor {k}"
    pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = v
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
changed, seen = 0, set()
for f in sorted(glob.glob(os.path.join(BASE, "*.safetensors"))):
    t = load_file(f)
    with safe_open(f, "pt") as s: meta = s.metadata() or {"format": "pt"}
    for name in list(t):
        seen.add(name)
        if name in pairs:
            w = t[name]; A, B = pairs[name]["A"], pairs[name]["B"]
            delta = (B.to(dev, torch.float32) @ A.to(dev, torch.float32)) * scale
            assert delta.shape == w.shape, (name, delta.shape, w.shape)
            t[name] = (w.to(dev, torch.float32) + delta).to(w.dtype).cpu()
            changed += 1
    save_file(t, os.path.join(out, os.path.basename(f)), metadata=meta)
    del t
missing = set(pairs) - seen
assert not missing, f"adapter targets not found in base: {sorted(missing)[:3]}"
for f in os.listdir(BASE):
    p = os.path.join(BASE, f)
    if os.path.isfile(p) and not f.endswith(".safetensors") and f not in ("README.md", ".gitattributes"):
        shutil.copy(p, os.path.join(out, f))
open(os.path.join(out, "README.md"), "w").write(
    "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.5-4B\npipeline_tag: image-text-to-text\nlibrary_name: transformers\n---\n\n"
    "# Document page parser (Qwen3.5-4B fine-tune)\n\nFine-tuned from `Qwen/Qwen3.5-4B` to convert one document page image into Markdown "
    "(HTML tables, LaTeX equations, chart data tables). Same architecture and tensor layout as the base; bf16 safetensors.\n")

# verify: same tensor names, shapes and dtypes as the base
def layout(d):
    o = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                sl = s.get_slice(k); o[k] = (os.path.basename(f), tuple(sl.get_shape()), sl.get_dtype())
    return o
a, b = layout(BASE), layout(out)
assert a == b, "merged layout differs from base"
need = ["README.md", "LICENSE", "config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja"]
lack = [f for f in need if not os.path.exists(os.path.join(out, f))]
print(f"merged {changed} tensors (scale {scale}); {len(b)} tensors, layout identical to base; missing required files: {lack or 'none'}")
