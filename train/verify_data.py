"""Check that what training feeds the model matches the arena: prompt, rendered image, label.
Usage: python verify_data.py [--pages 0]   (0 = every document page in train.jsonl)"""
import argparse, collections, json, os, random, re, sys
import pypdfium2 as pdfium
import official_docparse as G
from common import DATA, HERE, read_jsonl, prompt, MAX_SIDE, MAX_PIXELS
from render import train_render, eval_render

ap = argparse.ArgumentParser(); ap.add_argument("--pages", type=int, default=0); a = ap.parse_args()
train = read_jsonl(os.path.join(HERE, "train.jsonl")); val = read_jsonl(os.path.join(HERE, "val.jsonl"))
held = json.load(open(os.path.join(HERE, "heldout_docs.json")))
print("train rows", len(train), dict(collections.Counter("pdf" if "pdf" in r else "open-set image" for r in train)))

# A. no held-out or validation document is in training
td = {r["doc_id"] for r in train if "pdf" in r}
print("A. documents shared train/held-out:", len(td & {h["doc_id"] for h in held}), " train/val:", len(td & {r["doc_id"] for r in val}))

# B. every label is exactly the dataset's gold Markdown for that page
gold = {}
for f in ("dense_forms", "long_lists", "needle_in_haystack"):
    for r in read_jsonl(os.path.join(DATA, f + ".jsonl")):
        for p in json.loads(r["mt_pages"]): gold[(r["id"], p["page"])] = (p["markdown"].strip(), r["pdf"])
docrows = [r for r in train if "pdf" in r]
bad = [r["id"] for r in docrows if gold.get((r["doc_id"], r["page"]), ("", ""))[0] != r["target"] or gold[(r["doc_id"], r["page"])][1] != r["pdf"]]
print("B. document rows whose label or PDF differs from the dataset:", len(bad), "of", len(docrows))

# C. every label is valid for the official grader and scores 1.0 against itself
S = G.Settings(); inv = low = 0
for r in train:
    p = G.page_result(r["target"], {"markdown": r["target"]}, S)
    inv += not p.valid; low += p.score < 0.999
    if not p.valid and inv <= 3: print("   invalid label:", r["id"], r["type"])
print(f"C. labels the official grader calls invalid: {inv}   labels scoring under 1.0 against themselves: {low}   (of {len(train)})")

# D. the PDF page really shows the label's text (digital PDFs have a text layer)
rows = docrows if not a.pages else random.Random(0).sample(docrows, a.pages)
W = re.compile(r"\w+"); cov = collections.defaultdict(list); worst = []
for r in rows:
    doc = pdfium.PdfDocument(os.path.join(DATA, r["pdf"]))
    try:
        if r["page"] > len(doc): cov["PAGE MISSING"].append(0); continue
        tp = doc[r["page"] - 1].get_textpage(); text = tp.get_text_range().casefold()
    finally: doc.close()
    pdfw = set(W.findall(text)); lab = [w for w in G._words(r["target"]) if len(w) > 2]
    if not pdfw: cov[r["type"] + " (no text layer, scan)"].append(None); continue
    c = sum(w in pdfw for w in lab) / max(1, len(lab)); cov[r["type"]].append(c)
    worst.append((c, r["id"]))
print("D. share of label words found in the PDF page's own text layer:")
for t, v in sorted(cov.items()):
    v2 = [x for x in v if x is not None]
    print(f"   {t:44s} pages {len(v):5d}" + (f"  mean {sum(v2)/len(v2):.3f}  pages under 0.90: {sum(x < 0.9 for x in v2)}" if v2 else ""))
print("   lowest:", [(round(c, 2), i) for c, i in sorted(worst)[:5]])

# E. rendered images obey the arena's limits; receipts (scans) are not blank
rng = random.Random(1); sizes = collections.Counter(); over = blank = 0
for r in rng.sample(docrows, 300):
    im = train_render(os.path.join(DATA, r["pdf"]), r["page"], rng, 0.35, r.get("scanned", False))
    w, h = im.size; over += max(w, h) > MAX_SIDE or w * h > MAX_PIXELS; sizes[max(w, h)] += 1
    lo, hi = im.convert("L").getextrema(); blank += (hi - lo) < 40
print("E. 300 training renders: over the size limits:", over, " blank:", blank, " long sides:", dict(sorted(sizes.items())))

# F. one full example exactly as the model sees it
from transformers import AutoProcessor
from common import base_path
proc = AutoProcessor.from_pretrained(base_path()); tok = proc.tokenizer
r = next(x for x in docrows if x["type"] == "financial_statements")
im = eval_render(os.path.join(DATA, r["pdf"]), r["page"], "A")
x = proc(text=[prompt(r["page"])], images=[im], return_tensors="pt")
ids = x["input_ids"][0].tolist(); pad = tok.convert_tokens_to_ids("<|image_pad|>")
txt = tok.decode([i for i in ids if i != pad])
print("F. example", r["id"], "image", im.size, "-> image tokens", ids.count(pad), " prompt tokens", len(ids))
print("   prompt as the model reads it (image tokens removed):"); print("   " + txt.replace("\n", "\n   "))
tgt = tok(r["target"], add_special_tokens=False)["input_ids"]
print("   answer tokens:", len(tgt) + 1, " answer starts:", repr(tok.decode(tgt[:40])), " ends with <|im_end|>")
im.save(os.path.join(HERE, "out", "verify_example.png")); open(os.path.join(HERE, "out", "verify_example.md"), "w").write(r["target"])
