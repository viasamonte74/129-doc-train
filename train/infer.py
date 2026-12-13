"""Greedy generation with the arena's exact prompt, one page per call (as the specialist pool runs it).
Usage: python infer.py MODEL_DIR OUT.jsonl [--items heldout.json] [--limit N] [--adapter runs/r1/final]"""
import argparse, json, os, time
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from common import DATA, HERE, prompt, fit, STOP, base_path
from render import eval_render

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--items", default=os.path.join(HERE, "heldout_docs.json"))
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--adapter", default="", help="unmerged LoRA folder to apply on top of MODEL_DIR")
ap.add_argument("--max-new-tokens", type=int, default=4096)
ap.add_argument("--batch", type=int, default=1, help="pages per generate call (the arena runs 1; larger is faster for local scoring)")
a = ap.parse_args()
P = base_path() if a.model == "base" else a.model
proc = AutoProcessor.from_pretrained(P); tok = proc.tokenizer
m = AutoModelForImageTextToText.from_pretrained(P, dtype=torch.bfloat16, device_map="cuda").eval()
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter).eval()
stop = [tok.convert_tokens_to_ids(s) for s in STOP]
items = json.load(open(a.items))
done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
tok.padding_side = "left"
todo = [it for it in items if it["id"] not in done and os.path.exists(os.path.join(DATA, it.get("pdf") or it["image"]))]
if a.limit: todo = todo[:a.limit]
for b in range(0, len(todo), a.batch):
    chunk = todo[b:b + a.batch]; ims, texts = [], []
    for it in chunk:
        if "pdf" in it: im, page_no = eval_render(os.path.join(DATA, it["pdf"]), it["page"], it.get("variant", "A")), it["page"]
        else: im, page_no = fit(Image.open(os.path.join(DATA, it["image"]))), 1
        ims.append(im); texts.append(prompt(page_no))
    x = proc(text=texts, images=ims, return_tensors="pt", padding=True).to("cuda")
    t = time.time()
    with torch.inference_mode():
        y = m.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    dt = time.time() - t; total = 0
    for i, it in enumerate(chunk):
        new = y[i, x["input_ids"].shape[1]:].cpu()
        ends = [j for j, v in enumerate(new.tolist()) if v in stop]
        if ends: new = new[:ends[0] + 1]
        total += len(new)
        rec = {"id": it["id"], "kind": it["kind"], "output": tok.decode(new, skip_special_tokens=True),
               "in_tokens": int(x["attention_mask"][i].sum()), "out_tokens": int(len(new)), "secs": round(dt / len(chunk), 1)}
        with open(a.out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(chunk[0]["id"], f"batch {len(chunk)}  {dt:.1f}s  {total/dt:.1f} tok/s", flush=True)
