import json, sys, os, collections, random
sys.path.insert(0, "/workspace/sn129/artifact"); sys.path.insert(0, "/workspace/sn129/train")
import harness.adapters.document_intelligence as H
from transformers import AutoTokenizer, AutoProcessor
from common import DATA, read_jsonl, base_path, prompt as parse_prompt
tok = AutoTokenizer.from_pretrained(base_path())
rows = read_jsonl("/workspace/sn129/train/train_stages.jsonl")
kind = lambda r: r["type"] if r.get("kind") == "stage" else "parse"
print("A. rows", len(rows), dict(collections.Counter(kind(r) for r in rows)))
# B. token lengths and how many rows the trainer skips
MAXT, MAXP = 3800, 14000
stat = collections.defaultdict(lambda: {"n": 0, "skipT": 0, "skipP": 0, "t": [], "p": []})
for r in rows:
    k = kind(r); s = stat[k]; s["n"] += 1
    nt = len(tok(r["target"], add_special_tokens=False)["input_ids"]) + 1; s["t"].append(nt)
    if nt > MAXT: s["skipT"] += 1
    if "prompt" in r:
        np_ = len(tok(r["prompt"], add_special_tokens=False)["input_ids"]); s["p"].append(np_)
        if "pdf" not in r and np_ > MAXP: s["skipP"] += 1
print("B. tokens per row type (target median / p90 / max; prompt median / max; skipped)")
for k, s in stat.items():
    t = sorted(s["t"]); p = sorted(s["p"]) or [0]
    print(f"   {k:17s} n {s['n']:5d}  target {t[len(t)//2]:5d} {t[int(len(t)*.9)]:5d} {t[-1]:5d}   prompt {p[len(p)//2]:6d} {p[-1]:6d}   skipped: target too long {s['skipT']}, prompt too long {s['skipP']}")
# C. special tokens in a stage prompt are single tokens, and nothing is added
r = next(x for x in rows if kind(x) == "sys_split"); ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
print("C. prompt starts", tok.convert_ids_to_tokens(ids[:3]), "ends", tok.convert_ids_to_tokens(ids[-6:]))
# D. held-out and validation documents are absent
held = {i["doc_id"] for i in json.load(open("/workspace/sn129/train/heldout_docs.json"))}
val = {r["doc_id"] for r in read_jsonl("/workspace/sn129/train/val.jsonl") if r.get("doc_id")}
used = {r.get("doc_id") for r in rows if r.get("doc_id")}
docs = {}
for f in ("dense_forms", "long_lists", "needle_in_haystack"):
    for d in read_jsonl(os.path.join(DATA, f + ".jsonl")): docs[d["id"]] = d
pk = {p["id"]: p for p in read_jsonl(os.path.join(DATA, "packets.jsonl"))}
leak = 0
for r in rows:
    if kind(r) == "sys_split" and r["id"] in pk: leak += sum(s["doc_id"] in held or s["doc_id"] in val for s in pk[r["id"]]["segments"])
print("D. rows from held-out docs", len(used & held), " from validation docs", len(used & val), " split packets touching them", leak)
# E. page-by-page answers put back together give exactly the expected data
bad = n = 0; badids = []
by = collections.defaultdict(list)
for r in rows:
    if kind(r) == "sys_extract_page": by[r["doc_id"]].append(r)
for d, rs in by.items():
    rs.sort(key=lambda r: int(r["id"].split("#x")[1])); exp = json.loads(docs[d]["expected_output"]); schema = json.loads(docs[d]["data_schema"])
    npages = len(json.loads(docs[d]["mt_pages"]))
    if len(rs) != npages: continue          # a page row was dropped by the ground/length sampling? (should not happen)
    parts = [H.unpack(json.loads(r["target"])["data"]) for r in rs]
    merged, origin = H.merge_pages(parts, list(range(1, npages + 1)))
    n += 1
    if H.fit(merged, schema) != H.fit(exp, schema):
        bad += 1; badids.append(d)
print(f"E. documents extracted page by page: {len(by)}; checked {n}; merged answer differs from expected: {bad}", badids[:5])
# F. whole-document extract targets equal the expected data
bad = 0
for r in rows:
    if kind(r) == "sys_extract" and json.loads(r["target"])["data"] != json.loads(docs[r["doc_id"]]["expected_output"]): bad += 1
print("F. whole-document extract targets that differ from the dataset:", bad)
# G. ground rows: one box per listed line, boxes inside the page, and equal to a labelled box
bad = cnt = outside = 0
for r in rows:
    if kind(r) != "sys_ground": continue
    lines = [l for l in r["prompt"].split("\n") if l[:1].isdigit() and ". " in l[:6]]
    boxes = json.loads(r["target"])["boxes"]; cnt += 1
    if len(lines) != len(boxes): bad += 1
    rules = json.loads(docs[r["doc_id"]]["field_rules"])
    for l, b in zip(lines, boxes):
        path = l.split(". ", 1)[1].split(": ", 1)[0]
        ok = any(e.get("page") == r["page"] and [round(1000 * v) for v in e["bbox"]] == b for e in rules[path]["evidence"])
        if not ok or min(b) < 0 or b[0] + b[2] > 1001 or b[1] + b[3] > 1001: outside += 1
print(f"G. ground rows {cnt}; rows whose box count differs from the list: {bad}; boxes not matching a label or outside the page: {outside}")
# H. quotes the harness would send at test time vs the quotes in training (does the value text appear in the page text?)
found = total = 0
for r in random.Random(0).sample([x for x in rows if kind(x) == "sys_ground"], 300):
    md = {p["page"]: H.plain(p["markdown"]) for p in json.loads(docs[r["doc_id"]]["mt_pages"])}
    exp = json.loads(docs[r["doc_id"]]["expected_output"])
    for l in [l for l in r["prompt"].split("\n") if l[:1].isdigit() and ". " in l[:6]]:
        path = l.split(". ", 1)[1].split(": ", 1)[0]; total += 1
        v = H.value_at(exp, path)
        if any(s.lower() in md[r["page"]].lower() for s in H.spellings(v)): found += 1
print(f"H. values whose text the harness can find in the page Markdown (so it will ask for their box): {found}/{total} = {found/total:.2f}")
# I. split targets cover every page once, in order
bad = 0
for r in rows:
    if kind(r) != "sys_split": continue
    segs = json.loads(r["target"])["segments"]; flat = [p for s in segs for p in s["pages"]]
    npg = r["prompt"].count("<!-- page ")
    if flat != list(range(1, len(flat) + 1)) or not (r["prompt"].startswith("<|im_start|>system")): bad += 1
print("I. split rows with pages not covering 1..n in order:", bad)
# J. parse rows are unchanged from train.jsonl and use the arena prompt in the trainer
orig = {r["id"]: r for r in read_jsonl("/workspace/sn129/train/train.jsonl")}
print("J. parse rows identical to train.jsonl rows:", sum(orig.get(r["id"]) == r for r in rows if kind(r) == "parse"), "of", sum(kind(r) == "parse" for r in rows))
