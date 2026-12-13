"""One training set for a single run from the base model: every task from the first step, with the corrected targets.
parse: the whole parsing set twice (pages are re-rendered with new damage each time), receipts and mined hard pages once more;
system: every split, extract and ground row in the form the harness asks."""
import json, random, collections, hashlib
rng = random.Random(2027)
parse = [json.loads(l) for l in open("train.jsonl")]
mined = [json.loads(l) for l in open("train_pass2.jsonl")]
stage = [r for r in map(json.loads, open("train_stages3.jsonl")) if r.get("kind") == "stage"]
receipts = [r for r in parse if r.get("type") == "receipt"]
rows = parse + parse + receipts + mined + stage
held = {i["doc_id"] for i in json.load(open("heldout_docs.json"))}
assert not any(r.get("doc_id") in held for r in rows), "held-out document in the training set"
rng.shuffle(rows)
with open("train_clean.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
kinds = collections.Counter(r["type"] if r.get("kind") == "stage" else "parse:" + str(r.get("type")) for r in rows)
print("rows", len(rows), dict(sorted(kinds.items())))
print("sha256", hashlib.sha256(open("train_clean.jsonl", "rb").read()).hexdigest())
