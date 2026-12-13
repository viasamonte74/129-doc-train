"""Build training rows for the system stages (split, extract, ground) from the dataset's labels, mixed with page
parsing rows. Every prompt is built by the harness's own functions, so training sees exactly what the harness sends.

Usage: python prepare_stages.py [--artifact ../artifact] [--parse 3000] [--ground 3500] [--singles 400] [--out train_stages.jsonl]"""
import argparse, collections, json, os, random, re, sys
from common import DATA, HERE, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--artifact", default=os.path.join(HERE, "..", "artifact"))
ap.add_argument("--parse", type=int, default=2500); ap.add_argument("--ground", type=int, default=3000)
ap.add_argument("--singles", type=int, default=250); ap.add_argument("--seed", type=int, default=129)
ap.add_argument("--train", default=os.path.join(HERE, "train.jsonl")); ap.add_argument("--val", default=os.path.join(HERE, "val.jsonl"))
ap.add_argument("--out", default=os.path.join(HERE, "train_stages.jsonl"))
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.artifact))
import harness.adapters.document_intelligence as H

rng = random.Random(a.seed)
J = lambda o: json.dumps(o, ensure_ascii=False)
docs = {}
for f in ("dense_forms", "long_lists", "needle_in_haystack"):
    for r in read_jsonl(os.path.join(DATA, f + ".jsonl")): docs[r["id"]] = r
held = {i["doc_id"] for i in json.load(open(os.path.join(HERE, "heldout_docs.json")))}
val = {r["doc_id"] for r in read_jsonl(a.val) if r.get("doc_id")}
train_rows = read_jsonl(a.train)
train_ids = sorted({r["doc_id"] for r in train_rows if r.get("doc_id")} - held - val)
print(f"documents: {len(docs)}  train {len(train_ids)}  held out {len(held)}  validation {len(val)}")


def pages_of(r): return [p["markdown"].strip() for p in sorted(json.loads(r["mt_pages"]), key=lambda p: p["page"])]


def leaf_pages(rules, path):
    return [e["page"] for e in (rules.get(path) or {}).get("evidence") or [] if e.get("page") is not None]


def item_page(value, rules, path, default):
    """The page a list item is printed on: the last page that one of its values is evidenced on alone. A row at the
    top of a continuation page takes its table title and section from the page before, so a majority vote would
    put it on the wrong page."""
    alone = []
    for leaf in H.leaf_paths(value, path):
        pages = set(leaf_pages(rules, leaf))
        if len(pages) == 1: alone.append(next(iter(pages)))
    if alone: return max(alone)
    first = [p for leaf in H.leaf_paths(value, path) for p in leaf_pages(rules, leaf)]
    return first[0] if first else default


def page_part(value, rules, page, path, state):
    """The part of a document's expected data that page `page` shows."""
    if isinstance(value, dict):
        return {k: page_part(v, rules, page, f"{path}.{k}" if path else k, state) for k, v in value.items()}
    if isinstance(value, list):
        out = []
        for i, item in enumerate(value):
            state["last"] = at = item_page(item, rules, f"{path}[{i}]", state["last"])
            if at == page: out.append(item)
        return out
    if value is None: return None
    pages = leaf_pages(rules, path)
    return value if (page in pages or (not pages and page == 1)) else None


def chosen_box(rule, page):
    here = [e for e in rule.get("evidence") or [] if e.get("page") == page and isinstance(e.get("bbox"), list)]
    if not here: return None
    coarse = [e for e in here if e.get("coarse")]
    return (coarse or here)[0]


rows = []
count = collections.Counter()
scanned = {r["doc_id"]: bool(r.get("scanned")) for r in train_rows if r.get("doc_id")}
for d in train_ids:
    r = docs[d]; md = pages_of(r); n = len(md)
    schema, expected, rules = json.loads(r["data_schema"]), json.loads(r["expected_output"]), json.loads(r["field_rules"])
    off = rng.choice([0, 0, 0, 1, 2, 3, 5, 8])                      # in a packet the document does not start on page 1
    numbered = [(p + off, md[p - 1]) for p in range(1, n + 1)]
    # extract
    if H.paged(md):
        for p in range(1, n + 1):
            part = page_part(expected, rules, p, "", {"last": 1})
            shown = numbered[max(0, p - 2):p]
            rows.append({"id": f"{d}#x{p}", "kind": "stage", "type": "sys_extract_page", "doc_id": d,
                         "prompt": H.extract_prompt(schema, shown, p + off), "target": J({"data": H.pack(part)})})
            count["extract_page"] += 1
    else:
        rows.append({"id": f"{d}#x", "kind": "stage", "type": "sys_extract", "doc_id": d,
                     "prompt": H.extract_prompt(schema, numbered), "target": J({"data": expected})})
        count["extract"] += 1
    # extract with the page image in view: short one-page documents (receipts), as the harness does it
    if hasattr(H, "by_image") and H.by_image(md):
        rows.append({"id": f"{d}#xi", "kind": "stage", "type": "sys_extract_image", "doc_id": d, "pdf": r["pdf"], "page": 1, "scanned": scanned.get(d, False),
                     "prompt": H.extract_image_prompt(schema, 1 + off, md[0]), "target": J({"data": expected})})
        count["extract_image"] += 1
    # ground: per page, the values evidenced on it, in the order the harness lists them
    for p in range(1, n + 1):
        entries = []
        for path in sorted(H.leaf_paths(expected)):
            e = chosen_box(rules.get(path) or {}, p)
            if e is None: continue
            value = H.value_at(expected, path)
            quote = value if isinstance(value, str) else str(e.get("quote") or "")
            if not H.quote_line(quote): continue
            entries.append((path, quote, [round(1000 * float(v)) for v in e["bbox"]]))
        if getattr(H, "GROUND_SHARE", ""):                        # the harness asks for a repeated heading's box once
            kept, _ = H.share_boxes([(x, q) for x, q, _ in entries]); keep = {x for x, _ in kept}
            entries = [e for e in entries if e[0] in keep]
        for start in range(0, len(entries), H.GROUND_BATCH):
            chunk = entries[start:start + H.GROUND_BATCH]
            rows.append({"id": f"{d}#g{p}.{start}", "kind": "stage", "type": "sys_ground", "doc_id": d, "pdf": r["pdf"], "page": p, "clean": True,
                         "prompt": H.ground_prompt(p + off, [(x, q) for x, q, _ in chunk]), "target": J({"boxes": [b for _, _, b in chunk]})})
            count["ground"] += 1

ground = [r for r in rows if r["type"] == "sys_ground"]; other = [r for r in rows if r["type"] != "sys_ground"]
rng.shuffle(ground); rows = other + ground[:a.ground]

# split and classify: the dataset's packets that hold only training documents, and single documents
packets = read_jsonl(os.path.join(DATA, "packets.jsonl")); train_set = set(train_ids)
types = [{"name": t["type"], "description": t["description"]} for t in packets[0]["type_list"] if t["type"] != "other"]
for p in packets:
    if not all(s["doc_id"] in train_set for s in p["segments"]): continue
    md = [m for s in p["segments"] for m in pages_of(docs[s["doc_id"]])]
    segs = [{"pages": list(range(s["first_page"], s["last_page"] + 1)), "type": s["type"]} for s in p["segments"]]
    rows.append({"id": p["id"], "kind": "stage", "type": "sys_split", "prompt": H.split_prompt(md, types), "target": J({"segments": segs})})
    count["split"] += 1
for d in rng.sample(train_ids, min(a.singles, len(train_ids))):
    md = pages_of(docs[d])
    rows.append({"id": d + "#s", "kind": "stage", "type": "sys_split", "prompt": H.split_prompt(md, types),
                 "target": J({"segments": [{"pages": list(range(1, len(md) + 1)), "type": docs[d]["mt_type"]}]})})
    count["split"] += 1

parse = rng.sample(train_rows, min(a.parse, len(train_rows)))
rows += parse
rng.shuffle(rows)
with open(a.out, "w") as f:
    for r in rows: f.write(J(r) + "\n")
kinds = collections.Counter(r["type"] if r.get("kind") == "stage" else "parse" for r in rows)
print("built", dict(count)); print(f"wrote {a.out}: {len(rows)} rows", dict(kinds))
for t in ("sys_extract", "sys_extract_page", "sys_extract_image", "sys_ground", "sys_split"):
    L = sorted(len(r["target"]) for r in rows if r.get("type") == t); P = sorted(len(r["prompt"]) for r in rows if r.get("type") == t)
    if L: print(f"  {t:17s} target chars median {L[len(L)//2]} p90 {L[int(len(L)*.9)]} max {L[-1]} | prompt chars median {P[len(P)//2]} p90 {P[int(len(P)*.9)]} max {P[-1]}")
