"""Rows of the receipt pass: mined parsing rows (pages the model got wrong, mostly receipts) plus a sample of the system tasks so they are kept."""
import json, random, collections, sys
rng = random.Random(13)
mined = [json.loads(l) for l in open("train_pass2.jsonl")]
kinds = collections.Counter(("receipt" if "receipt" in str(r.get("doc_id") or r.get("id")) else "other") for r in mined); print("mined rows", len(mined), dict(kinds), "keys", sorted(mined[0].keys()))
rec = [r for r in mined if "receipt" in str(r.get("doc_id") or r.get("id"))]; oth = [r for r in mined if r not in rec]
allp = [json.loads(l) for l in open("train.jsonl")]
recall = [r for r in allp if r.get("type") == "receipt"]; print("receipt rows in train.jsonl", len(recall))
rng.shuffle(recall); rng.shuffle(oth); pick = rec + recall[:800] + oth[:150]
rows = [json.loads(l) for l in open("train_stages3.jsonl")]
by = collections.defaultdict(list)
for r in rows:
    t = r["type"] if r.get("kind") == "stage" else "parse"
    if t == "sys_ground": t = "ground_fin" if "financial_statements" in r["doc_id"] else "ground_other"
    if t == "sys_extract_page" and '"line_items"' in r["target"]: t = "fin_page"
    by[t].append(r)
take = {"ground_fin": 300, "ground_other": 150, "fin_page": 150, "sys_extract_page": 80, "sys_extract": 120, "sys_split": 60}
for t, n in take.items():
    rng.shuffle(by[t]); pick += by[t][:n]; print(t, len(by[t]), "->", min(n, len(by[t])))
rng.shuffle(pick)
open("train_receipt.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick)); print("wrote train_receipt.jsonl", len(pick))
