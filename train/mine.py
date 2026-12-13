"""Find training pages the current model fails on (loops, token limit, score under the pass line) and build
a second-pass training list that repeats them.

  python mine.py items --types receipt --variants A,B --out mine_items.json [--other 0]
  python infer.py merged/<ckpt> out/mine.jsonl --items mine_items.json --batch 8
  python mine.py select --outputs out/mine.jsonl --items mine_items.json --repeat 4 --mix 1500 --out train_pass2.jsonl
"""
import argparse, collections, json, os, random
import official_docparse as G
from common import HERE, read_jsonl

ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("items"); p.add_argument("--types", default="receipt"); p.add_argument("--variants", default="A,B")
p.add_argument("--other", type=int, default=0, help="also sample this many pages of the other document types")
p.add_argument("--out", default="mine_items.json")
p = sub.add_parser("select"); p.add_argument("--outputs", required=True); p.add_argument("--items", default="mine_items.json")
p.add_argument("--repeat", type=int, default=4, help="copies of each failed page"); p.add_argument("--mix", type=int, default=1500, help="ordinary pages mixed in")
p.add_argument("--out", default="train_pass2.jsonl"); p.add_argument("--max-tokens", type=int, default=4096)
a = ap.parse_args()
train = [r for r in read_jsonl(os.path.join(HERE, "train.jsonl")) if "pdf" in r]

if a.cmd == "items":
    types = set(a.types.split(",")); rng = random.Random(0)
    rows = [r for r in train if r["type"] in types] + rng.sample([r for r in train if r["type"] not in types], a.other)
    items = [{"id": f"{r['id']}@{v}", "row": r["id"], "pdf": r["pdf"], "page": r["page"], "variant": v, "kind": "doc", "type": r["type"],
              "doc_id": r["doc_id"], "expected": r["target"]} for r in rows for v in a.variants.split(",")]
    json.dump(items, open(a.out, "w"), ensure_ascii=False)
    print(len(items), "items from", len(rows), "training pages", dict(collections.Counter(r["type"] for r in rows)))
else:
    items = {o["id"]: o for o in json.load(open(a.items))}; S = G.Settings()
    why = collections.Counter(); failed = collections.Counter(); n = 0
    for l in open(a.outputs):
        r = json.loads(l)
        if r["id"] not in items: continue
        it = items[r["id"]]; n += 1
        pg = G.page_result(r["output"], {"markdown": it["expected"]}, S)
        limit = r.get("out_tokens", 0) >= a.max_tokens
        if pg.looped or limit: why["looped or hit the token limit"] += 1; failed[it["row"]] += 2      # loops count double
        elif not pg.valid: why["invalid Markdown"] += 1; failed[it["row"]] += 1
        elif pg.score < S.pass_threshold: why["score under 0.85"] += 1; failed[it["row"]] += 1
    print(f"{n} outputs graded; failures: {dict(why)}; distinct failed pages: {len(failed)}")
    by_id = {r["id"]: r for r in train}; rng = random.Random(1); out = []
    for rid, weight in failed.items(): out += [by_id[rid]] * (a.repeat * min(2, weight))
    allrows = read_jsonl(os.path.join(HERE, "train.jsonl"))
    out += rng.sample(allrows, min(a.mix, len(allrows))); rng.shuffle(out)
    with open(a.out, "w") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}: {len(out)} rows ({len(out) - min(a.mix, len(allrows))} failure copies + {min(a.mix, len(allrows))} ordinary)")
