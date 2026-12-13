"""Specialist calls through the official engine image, built the way the subnet's gateway builds them.
Usage: python engine_infer.py OUT.jsonl [--items heldout_docs.json] [--limit N] [--url http://127.0.0.1:8000]"""
import argparse, base64, io, json, os, time
import httpx
from microtensor_subnet.core import vision
from common import DATA, HERE, prompt, STOP
from render import eval_render

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--items", default=os.path.join(HERE, "heldout_docs.json"))
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--url", default="http://127.0.0.1:8000")
a = ap.parse_args()
items = json.load(open(a.items))
done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [it for it in items if it["id"] not in done]
if a.limit: todo = todo[:a.limit]
http = httpx.Client(timeout=900.0)
for it in todo:
    im = eval_render(os.path.join(DATA, it["pdf"]), it["page"], it.get("variant", "A"))
    b = io.BytesIO(); im.save(b, "PNG"); image = base64.b64encode(b.getvalue()).decode()
    params = {"model": "slm", "prompt": prompt(it["page"]), "max_tokens": 4096, "stop": STOP, "temperature": 0, "seed": 0, "stream": True,
              "stream_options": {"include_usage": True}}
    body = vision.chat_body(params["prompt"], [image], params)
    t0 = time.time(); first = None; text = []; usage = {}; finish = ""
    with http.stream("POST", a.url + "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            print(it["id"], "HTTP", r.status_code, r.read()[:300]); continue
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices") or []:
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and first is None: first = time.time() - t0
                text.append(piece); finish = c.get("finish_reason") or finish
    dt = time.time() - t0; n = int(usage.get("completion_tokens") or 0)
    rec = {"id": it["id"], "kind": it["kind"], "output": "".join(text), "in_tokens": int(usage.get("prompt_tokens") or 0), "out_tokens": n,
           "secs": round(dt, 1), "ttft": round(first or 0, 2), "tpot_ms": round(1000 * (dt - (first or 0)) / max(1, n - 1), 1), "finish": finish,
           "image": list(im.size)}
    with open(a.out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(it["id"], f"{n} tok  {dt:.1f}s  ttft {rec['ttft']}s  {rec['tpot_ms']} ms/tok  {finish}", flush=True)
