import json, sys, collections
sys.path.insert(0, "/workspace/sn129/train")
import official_docparse as G
items = {i["id"]: i for i in json.load(open("/workspace/sn129/train/sys_gate.json"))}
rows = {json.loads(l)["id"]: json.loads(l) for l in open("/workspace/sn129/train/out/gate_s4_sys.jsonl")}
settings = G.Settings.from_grading({"system_pass_threshold": 0.70, "system_weights": {"split": 0.15, "type": 0.15, "fields": 0.7}, "field_weights": {"value": 0.5, "box": 0.3, "page": 0.2}})
C = collections.Counter(); shown = 0
for fid, r in rows.items():
    it = items[fid]; seg = it["label"]["segments"]
    if len(seg) != 1 or seg[0]["type"] != "receipt": continue
    task = {"pages": [{"page": 1}], "types": it["types"]}
    res = G.file_result(r["answer"], it["label"], task, settings)
    t = seg[0]; a = r["answer"]["segments"][0]; rules = t["rules"]
    mine = G.leaves(a.get("data") or {}, rules, t["data"]); theirs = G.leaves(t["data"], rules)
    miss = [p for p, v in theirs.items() if v is not None and mine.get(p) is None]
    wrong = [p for p, v in theirs.items() if v is not None and mine.get(p) is not None and not G.same_value(mine[p], v, rules.get(p) or {})]
    extra = [p for p, v in mine.items() if v is not None and theirs.get(p) is None]
    gi = len(t["data"].get("items") or []) if isinstance(t["data"], dict) else -1; mi = len((a.get("data") or {}).get("items") or [])
    C["files"] += 1; C["fail"] += res.score < 0.7; C["items count differs"] += gi != mi
    if res.score < 0.7 and shown < 5:
        shown += 1
        print("=" * 20, fid, t["doc_id"], "score", round(res.score, 3), "| gold items", gi, "mine", mi, "| missing", len(miss), "wrong", len(wrong), "extra", len(extra))
        print("PARSED PAGE:", repr(r["markdown"][0][:420]))
        print("GOLD :", json.dumps(t["data"], ensure_ascii=False)[:520])
        print("MINE :", json.dumps(a.get("data"), ensure_ascii=False)[:520])
        print("wrong:", [(p, mine[p], theirs[p]) for p in wrong[:5]]); print("missing:", miss[:6], "extra:", extra[:6])
print(dict(C))
print("schema:", json.dumps([x for x in items[next(iter(rows))]["types"] if x["name"] == "receipt"][0]["schema"])[:900])
