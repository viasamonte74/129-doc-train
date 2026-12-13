"""Call the packaged artifact's own web service (/health, /harness/run, /system/run) on a few test files and grade the answers."""
import json, sys, os, base64, io, time, httpx
sys.path.insert(0, "/workspace/sn129/train")
os.environ.setdefault("DOCPARSE_DATA", "/workspace/sn129/data")
from common import DATA
from render import eval_render
import official_docparse as G
app = sys.argv[1]; want = sys.argv[2].split(","); ref = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[3])}
items = {i["id"]: i for i in json.load(open("/workspace/sn129/train/sys_items.json"))}
settings = G.Settings.from_grading({"system_pass_threshold": 0.70, "system_weights": {"split": 0.15, "type": 0.15, "fields": 0.7}, "field_weights": {"value": 0.5, "box": 0.3, "page": 0.2}})
def png(im):
    b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()
print("health", httpx.get(app + "/health", timeout=30).json())
for fid in want:
    f = items[fid]
    task = {"pages": [{"page": n, "image": png(eval_render(os.path.join(DATA, p["pdf"]), p["page"], "A"))} for n, p in enumerate(f["pages"], 1)], "types": f["types"]}
    for route, extra in (("/system/run", {"floor": 0.99, "ticket": ""}), ("/harness/run", {})):
        t = time.time(); r = httpx.post(app + route, json={"item_id": fid, "task": task, **extra}, timeout=3600)
        d = r.json() if r.status_code == 200 else {}
        ans = d.get("answer"); res = G.file_result(ans, f["label"], task, settings) if ans is not None else None
        print(fid, route, "status", r.status_code, "route", d.get("route"), "p", d.get("p"), "self_check", d.get("self_check"), "steps", d.get("steps"),
              "score", None if res is None else round(res.score, 3), "valid", None if res is None else res.valid,
              "same answer as test driver:", ans == ref[fid]["answer"] if fid in ref else "n/a", f"{time.time()-t:.0f}s", flush=True)
