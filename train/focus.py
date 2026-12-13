"""Pick the rows of the extra pass: every 10-Q page-by-page row, plus a sample of everything else."""
import json, random, collections, re, sys
src, out = sys.argv[1], sys.argv[2]
rng = random.Random(7)
rows = [json.loads(l) for l in open(src)]
by = collections.defaultdict(list)
for r in rows:
    t = r["type"] if r.get("kind") == "stage" else "parse"
    if t == "sys_extract_page" and '"line_items"' in r["target"]: t = "fin_page"
    by[t].append(r)
take = {"fin_page": 10**9, "sys_extract_page": 350, "sys_extract": 300, "sys_ground": 500, "sys_split": 150, "parse": 400}
pick = []
for t, n in take.items():
    rng.shuffle(by[t]); pick += by[t][:n]; print(t, len(by[t]), "->", min(n, len(by[t])))
rng.shuffle(pick)
open(out, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick)); print("wrote", out, len(pick))
# the fault this pass fixes: continuation pages with a table but an empty answer
bad = 0; cont = 0
for r in by["fin_page"]:
    pg = re.findall(r"<!-- page (\d+) -->", r["prompt"])
    if len(pg) == 2:
        cont += 1; bad += not json.loads(r["target"])["data"].get("line_items")
print("10-Q continuation rows", cont, "with empty answer", bad)
