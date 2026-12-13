"""Store every float tensor as bf16 (the arena's pre-flight check refuses a file holding f32 tensors; the base
ships 48 of them). The engine loads the model as bf16 anyway, so the served weights do not change.
Usage: python to_bf16.py MODEL_DIR"""
import glob, sys, os, torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.safetensors"))):
    with safe_open(f, "pt") as h: meta = h.metadata() or {"format": "pt"}
    t = load_file(f); n = 0
    for k, v in t.items():
        if v.dtype in (torch.float32, torch.float64, torch.float16):
            t[k] = v.to(torch.bfloat16); n += 1
    if n:
        save_file(t, f + ".tmp", metadata=meta); os.replace(f + ".tmp", f)
    print(os.path.basename(f), "tensors", len(t), "cast", n)
