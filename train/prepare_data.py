"""Build train.jsonl / val.jsonl / heldout_docs.json.

Core data: the 6,949 labelled document pages (mt_pages in dense_forms / long_lists / needle_in_haystack),
rendered from their PDFs at training time. Whole documents are held out, never single pages.
Supplement: a capped sample of the open sets (DocLayNet pages, table crops, chart crops).

Usage: python prepare_data.py [--heldout-docs 150] [--val-docs 40] [--open-pages 1000] [--open-tables 1500] [--open-charts 300]"""
import json, os, random, argparse, collections
from common import DATA, HERE, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--heldout-docs", type=int, default=150)
ap.add_argument("--val-docs", type=int, default=40)
ap.add_argument("--open-pages", type=int, default=1000)
ap.add_argument("--open-tables", type=int, default=1500)
ap.add_argument("--open-charts", type=int, default=300)
ap.add_argument("--seed", type=int, default=129)
a = ap.parse_args()
rng = random.Random(a.seed)

docs = []
for f in ("dense_forms", "long_lists", "needle_in_haystack"):
    for r in read_jsonl(os.path.join(DATA, f + ".jsonl")):
        if not os.path.exists(os.path.join(DATA, r["pdf"])): continue
        pages = [p for p in json.loads(r["mt_pages"]) if (p.get("markdown") or "").strip()]
        scanned = any(t == "perception:scan" for t in r.get("tags", []))
        docs.append({"doc_id": r["id"], "pdf": r["pdf"], "type": r["mt_type"], "scanned": scanned,
                     "pages": [{"page": p["page"], "target": p["markdown"].strip()} for p in pages]})
# hold out whole documents, spread over the document types
by_type = collections.defaultdict(list)
for d in docs: by_type[d["type"]].append(d)
held, val, train_docs = [], [], []
for t, ds in sorted(by_type.items()):
    rng.shuffle(ds)
    nh = max(2, round(a.heldout_docs * len(ds) / len(docs))); nv = max(1, round(a.val_docs * len(ds) / len(docs)))
    held += ds[:nh]; val += ds[nh:nh + nv]; train_docs += ds[nh + nv:]


def rows_of(ds):
    return [{"id": f"{d['doc_id']}#{p['page']}", "pdf": d["pdf"], "page": p["page"], "kind": "doc", "type": d["type"],
             "doc_id": d["doc_id"], "scanned": d["scanned"], "target": p["target"]} for d in ds for p in d["pages"]]


train, valrows = rows_of(train_docs), rows_of(val)

# held-out test: at most 2 pages per document, each with a twin render
items = []
for d in held:
    for p in rng.sample(d["pages"], min(2, len(d["pages"]))):
        base = {"pdf": d["pdf"], "page": p["page"], "kind": "doc", "type": d["type"], "doc_id": d["doc_id"], "expected": p["target"]}
        i = f"{d['doc_id']}#{p['page']}"
        items.append({"id": i, "variant": "A", **base}); items.append({"id": i + "@twin", "twin_of": i, "variant": "B", **base})
pairs = [items[i:i + 2] for i in range(0, len(items), 2)]; random.Random(a.seed + 1).shuffle(pairs)   # mix the types, keep twins adjacent
items = [x for p in pairs for x in p]
json.dump(items, open(os.path.join(HERE, "heldout_docs.json"), "w"), ensure_ascii=False)

# supplement from the open sets (their own held-out ids stay out)
open_held = {o["id"] for o in json.load(open(os.path.join(HERE, "heldout.json")))}
for f, key, kind, cap in (("pages/doclaynet.jsonl", "expected_markdown", "page", a.open_pages),
                          ("elements/pubtables.jsonl", "target", "table", a.open_tables),
                          ("elements/chartnet.jsonl", "target", "chart", a.open_charts)):
    rows = [r for r in read_jsonl(os.path.join(DATA, f)) if r["id"] not in open_held and (r.get(key) or "").strip()
            and len(r[key]) <= 12000 and os.path.exists(os.path.join(DATA, r["image"]))]
    for r in rng.sample(rows, min(cap, len(rows))):
        train.append({"id": r["id"], "image": r["image"], "kind": kind, "type": "open_" + kind, "target": r[key].strip()})
rng.shuffle(train)
for name, part in (("train", train), ("val", valrows)):
    with open(os.path.join(HERE, name + ".jsonl"), "w") as f:
        for r in part: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(part), dict(collections.Counter(r["type"] for r in part)))
print("heldout_docs.json:", len(items), "items =", len(items) // 2, "pages + twins from", len(held), "documents",
      dict(collections.Counter(i["type"] for i in items if "twin_of" not in i)))
