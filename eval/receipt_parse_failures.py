import json, sys, difflib
sys.path.insert(0, "/workspace/sn129/train")
items = {i["id"]: i for i in json.load(open("/workspace/sn129/train/heldout_docs.json"))}
def load(p): return {json.loads(l)["id"]: json.loads(l) for l in open(p)}
s4 = load("/workspace/sn129/train/out/s4_receipts.jsonl"); par = load("/workspace/sn129/train/out/final.jsonl"); s3 = load("/workspace/sn129/train/out/s3final.jsonl")
print("item keys", sorted(items[next(iter(s4))].keys()))
for rid in ("dense_forms/receipt_cord_00103#1", "dense_forms/receipt_cord_00667#1", "dense_forms/receipt_cord_00369#1", "dense_forms/receipt_cord_00072#1", "dense_forms/receipt_cord_00301#1"):
    it = items[rid]; gold = it.get("expected") or it.get("markdown") or ""
    print("=" * 30, rid)
    print("GOLD:\n" + gold[:700])
    for name, src in (("receipt-pass", s4), ("committed", s3), ("parse-only", par)):
        o = src[rid]["output"]
        d = [x for x in difflib.unified_diff(gold.split("\n"), o.split("\n"), lineterm="", n=0) if not x.startswith(("---", "+++", "@@"))]
        print(f"-- {name}: {len(d)} differing lines:", " | ".join(d[:14])[:600])
