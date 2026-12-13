"""Rows of the image-extract pass: every short one-page document (receipts) extracted with the page in view, twice
(each time a new render), plus a sample of the other tasks so they are kept."""
import json, random, collections, hashlib
rng = random.Random(17)
rows = [json.loads(l) for l in open("train_stages4.jsonl")]
by = collections.defaultdict(list)
for r in rows:
    t = r["type"] if r.get("kind") == "stage" else "parse"
    if t == "sys_ground": t = "ground_fin" if "financial_statements" in r["doc_id"] else "ground_other"
    if t == "sys_extract_page" and '"line_items"' in r["target"]: t = "fin_page"
    if t == "parse" and r.get("type") == "receipt": t = "parse_receipt"
    by[t].append(r)
img = by["sys_extract_image"]; print("image-extract rows", len(img), collections.Counter(r["doc_id"].split("/")[1].rsplit("_", 1)[0] for r in img).most_common(4))
pick = img + img
take = {"ground_fin": 250, "ground_other": 250, "fin_page": 150, "sys_extract_page": 80, "sys_extract": 120, "sys_split": 60, "parse_receipt": 150, "parse": 150}
for t, n in take.items():
    rng.shuffle(by[t]); pick += by[t][:n]; print(t, len(by[t]), "->", min(n, len(by[t])))
held = {i["doc_id"] for i in json.load(open("heldout_docs.json"))}
assert not any(r.get("doc_id") in held for r in pick)
rng.shuffle(pick)
open("train_image.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick))
print("wrote train_image.jsonl", len(pick), "sha256", hashlib.sha256(open("train_image.jsonl", "rb").read()).hexdigest()[:16])
