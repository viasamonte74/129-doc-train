"""Rows of the grounding pass: every financial-statement grounding row in the form the harness now asks (repeated
headings once), other grounding rows, and a sample of the other tasks so they are kept."""
import json, random, collections, sys
src, out = sys.argv[1], sys.argv[2]
rng = random.Random(11)
rows = [json.loads(l) for l in open(src)]
by = collections.defaultdict(list)
for r in rows:
    t = r["type"] if r.get("kind") == "stage" else "parse"
    if t == "sys_ground": t = "ground_fin" if "financial_statements" in r["doc_id"] else "ground_other"
    if t == "sys_extract_page" and '"line_items"' in r["target"]: t = "fin_page"
    if t == "parse" and "receipt" in str(r.get("doc_id") or r.get("id")): t = "parse_receipt"
    by[t].append(r)
take = {"ground_fin": 1500, "ground_other": 500, "fin_page": 300, "sys_extract_page": 150, "sys_extract": 200, "sys_split": 100, "parse_receipt": 200, "parse": 250}
pick = []
for t, n in take.items():
    rng.shuffle(by[t]); pick += by[t][:n]; print(t, len(by[t]), "->", min(n, len(by[t])))
rng.shuffle(pick)
open(out, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick)); print("wrote", out, len(pick))
L = sorted(len(json.loads(r["target"])["boxes"]) for r in by["ground_fin"]); print("boxes per 10-Q grounding row: median", L[len(L)//2], "p90", L[int(len(L)*.9)], "max", L[-1])
