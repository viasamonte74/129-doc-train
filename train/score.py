"""Score outputs with the arena's official page grader (official_docparse.py).

Usage: python score.py OUT.jsonl [--items heldout_docs.json] [--against OTHER.jsonl] [--fails 5]
Reports what the arena ranks on: pass rate at 0.85, its Wilson lower bound, the twin gap, and every
condition an entry must meet in the specialist pool."""
import argparse, collections, json, math, os, random, statistics as st
import official_docparse as G
from common import HERE

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--items", default=os.path.join(HERE, "heldout_docs.json"))
ap.add_argument("--against", default="", help="another outputs file (e.g. the base model) for a paired comparison")
ap.add_argument("--fails", type=int, default=0, help="print this many of the lowest-scoring pages")
ap.add_argument("--max-tokens", type=int, default=4096)
a = ap.parse_args()
items = {o["id"]: o for o in json.load(open(a.items))}
S = G.Settings()


def grade(path):
    res = {}
    for l in open(path):
        r = json.loads(l)
        if r["id"] not in items: continue
        p = G.page_result(r["output"], {"markdown": items[r["id"]]["expected"]}, S)
        res[r["id"]] = {"p": p, "pass": p.score >= S.pass_threshold, "loop": p.looped or r.get("out_tokens", 0) >= a.max_tokens}
    return res


def wilson(k, n, z=1.96):
    if n == 0: return 0.0
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def mean(xs): return st.fmean(xs) if xs else float("nan")


R = grade(a.out)
orig = [i for i in R if not items[i].get("twin_of")]
twin = [i for i in R if items[i].get("twin_of")]
n = len(orig); k = sum(R[i]["pass"] for i in orig)
print(f"pages {n} (+{len(twin)} twins)   pass rate {k/n:.3f}   Wilson lower bound {wilson(k, n):.3f}   clean score {mean([R[i]['p'].score for i in orig]):.3f}")
for c in ("text", "order", "tables", "equations", "charts"):
    v = [R[i]["p"].checks[c] for i in orig if c in R[i]["p"].checks]
    if v: print(f"  {c:10s} mean {mean(v):.3f}  (on {len(v)} pages)")
hall = mean([R[i]["p"].hallucination for i in orig]); inv = mean([not R[i]["p"].valid for i in orig]); loop = mean([R[i]["loop"] for i in orig])
tm = [R[i]["p"].checks["tables"] for i in orig if "tables" in R[i]["p"].checks]
conds = [("no_looping <= 0.02", loop, loop <= 0.02), ("valid_markdown: invalid <= 0.05", inv, inv <= 0.05),
         ("text >= 0.80", mean([R[i]["p"].checks["text"] for i in orig]), mean([R[i]["p"].checks["text"] for i in orig]) >= 0.80),
         ("tables >= 0.60", mean(tm) if tm else 1.0, (mean(tm) if tm else 1.0) >= 0.60), ("hallucination <= 0.05", hall, hall <= 0.05)]
print("conditions:"); [print(f"  {'PASS' if ok else 'FAIL'}  {name:34s} measured {v:.3f}") for name, v, ok in conds]
both = [i for i in twin if items[i]["twin_of"] in R]
if both:
    pr = mean([R[items[i]["twin_of"]]["pass"] for i in both]); tr = mean([R[i]["pass"] for i in both])
    factor = 1 - min(1.0, max(0.0, (pr - tr) - 0.02) / 0.1)
    print(f"twins: original {pr:.3f}  twin {tr:.3f}  gap {pr-tr:+.3f}  twin factor {factor:.2f}")
    print(f"estimated specialist score (lower bound x twin factor / 1.25): {wilson(k, n) * factor / 1.25:.3f}")
by = collections.defaultdict(list)
for i in orig: by[items[i].get("type", items[i].get("kind"))].append(i)
print("by type:")
for t, ids in sorted(by.items()):
    print(f"  {t:32s} n {len(ids):3d}  pass {mean([R[i]['pass'] for i in ids]):.2f}  score {mean([R[i]['p'].score for i in ids]):.3f}  halluc {mean([R[i]['p'].hallucination for i in ids]):.3f}")
if a.against:
    B = grade(a.against); com = [i for i in orig if i in B]
    d = {i: R[i]["pass"] - B[i]["pass"] for i in com}
    fam = collections.defaultdict(list)
    for i in com: fam[items[i].get("doc_id", i)].append(d[i])
    fams = list(fam.values()); rng = random.Random(0); boots = []
    for _ in range(2000):
        pick = [rng.choice(fams) for _ in fams]; flat = [x for f in pick for x in f]; boots.append(sum(flat) / len(flat))
    boots.sort()
    print(f"paired vs {os.path.basename(a.against)} on {len(com)} pages: this {mean([R[i]['pass'] for i in com]):.3f}  other {mean([B[i]['pass'] for i in com]):.3f}  "
          f"difference {mean(list(d.values())):+.3f}  bootstrap 5th percentile by document {boots[int(0.05*len(boots))]:+.3f} (must be above 0)")
if a.fails:
    for i in sorted(orig, key=lambda i: R[i]["p"].score)[:a.fails]:
        p = R[i]["p"]; print(f"  {i}: score {p.score:.3f} valid {p.valid} looped {R[i]['loop']} halluc {p.hallucination:.3f} " + " ".join(f"{c} {v:.2f}" for c, v in p.checks.items()))
