"""Run the harness with a perfect model (every stage answers with the dataset's own labels) and grade the result.
Shows what the harness itself loses. Usage: python oracle_test.py [--items sys_items.json] [--artifact ../artifact]"""
import argparse, collections, json, os, re, sys
from common import DATA, HERE, read_jsonl
ap = argparse.ArgumentParser(); ap.add_argument("--items", default=os.path.join(HERE, "sys_items.json")); ap.add_argument("--artifact", default=os.path.join(HERE, "..", "artifact"))
ap.add_argument("--noboxes", action="store_true"); ap.add_argument("--share", default="keep"); ap.add_argument("--chaos", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
import random; CH = random.Random(a.seed); CRASH = []
JUNK = ["", "null", "[]", "{}", "{\"data\": []}", "{\"data\": \"x\"}", "{\"data\": {\"line_items\": {\"keys\": 3, \"rows\": \"a\"}}}", "{\"data\": {\"line_items\": {\"keys\": [\"a\"], \"rows\": [[1, 2, 3], \"^\", null]}}}",
        "{\"segments\": [{\"pages\": \"all\", \"type\": 5}]}", "{\"segments\": [{\"pages\": [99, -1], \"type\": null}, 7]}", "{\"boxes\": \"none\"}", "{\"boxes\": [[1, 2], null, \"x\", [1e99, -5, 0, 0], {\"a\": 1}]}",
        "{\"boxes\": [[", "I cannot help with that.", "\u0000\ufffd{{{", "{\"data\": {\"a\": {\"0\": 1, \"x\": 2}}}", "[[[[[[[[[[", "{\"data\": null, \"segments\": null, \"boxes\": null}", "9" * 5000]

sys.path.insert(0, os.path.abspath(a.artifact))
import harness.adapters.document_intelligence as H
if a.share != "keep": H.GROUND_SHARE = "" if a.share == "off" else a.share
ASKED = collections.Counter()
from harness.adapters.base import Reply
import official_docparse as G
docs = {}
for f in ("dense_forms", "long_lists", "needle_in_haystack"):
    for r in read_jsonl(os.path.join(DATA, f + ".jsonl")): docs[r["id"]] = r
J = lambda o: json.dumps(o, ensure_ascii=False)
def pages_of(r): return [p["markdown"].strip() for p in sorted(json.loads(r["mt_pages"]), key=lambda p: p["page"])]
def leaf_pages(rules, path): return [e["page"] for e in (rules.get(path) or {}).get("evidence") or [] if e.get("page") is not None]
def item_page(value, rules, path, default):
    alone = []
    for leaf in H.leaf_paths(value, path):
        pages = set(leaf_pages(rules, leaf))
        if len(pages) == 1: alone.append(next(iter(pages)))
    if alone: return max(alone)
    first = [p for leaf in H.leaf_paths(value, path) for p in leaf_pages(rules, leaf)]
    return first[0] if first else default
def page_part(value, rules, page, path, state):
    if isinstance(value, dict): return {k: page_part(v, rules, page, f"{path}.{k}" if path else k, state) for k, v in value.items()}
    if isinstance(value, list):
        out = []
        for i, item in enumerate(value):
            state["last"] = at = item_page(item, rules, f"{path}[{i}]", state["last"])
            if at == page: out.append(item)
        return out
    if value is None: return None
    pages = leaf_pages(rules, path)
    return value if (page in pages or (not pages and page == state["first"])) else None

settings = G.Settings.from_grading({"system_pass_threshold": 0.70, "system_weights": {"split": 0.15, "type": 0.15, "fields": 0.7}, "field_weights": {"value": 0.5, "box": 0.3, "page": 0.2}})
adapter = H.DocumentAdapter(); rows = []
for f in json.load(open(a.items)):
    segs = f["label"]["segments"]; md = [m for s in segs for m in pages_of(docs[s["doc_id"]])]
    images = [f"img{n}" for n in range(1, len(md) + 1)]
    types = f["types"]; answers = {}
    for n in range(1, len(md) + 1): answers[H.chat(H.INSTRUCTION, f"Page {n}", image=True)] = md[n - 1]
    answers[H.split_prompt(md, types)] = J({"segments": [{"pages": s["pages"], "type": s["type"]} for s in segs]})
    schemas = {t["name"]: t["schema"] for t in types}
    for s in segs:
        numbers = s["pages"]; first = numbers[0]; mine = [md[p - 1] for p in numbers]
        if hasattr(H, "by_image") and H.by_image(mine):
            answers[H.extract_image_prompt(schemas[s["type"]], first, md[first - 1])] = J({"data": s["data"]})
        elif H.paged(mine):
            for at, p in enumerate(numbers):
                shown = [(q, md[q - 1]) for q in numbers[max(0, at - 1):at + 1]]
                answers[H.extract_prompt(schemas[s["type"]], shown, p)] = J({"data": H.pack(page_part(s["data"], s["rules"], p, "", {"last": first, "first": first}))})
        else:
            answers[H.extract_prompt(schemas[s["type"]], [(p, md[p - 1]) for p in numbers])] = J({"data": s["data"]})
    def call(prompt, tokens, stop, imgs, segs=segs):
        if a.chaos and CH.random() < a.chaos:
            kind = CH.randrange(4)
            if kind == 0: return Reply(text="", failed=CH.choice(["timeout", "error", "malformed"]), cap=tokens)
            if kind == 1: return Reply(text=CH.choice(JUNK), finish=CH.choice(["stop", "length"]), tokens=CH.choice([0, 5, tokens]), cap=tokens)
            good = honest(prompt, tokens, stop, imgs, segs); cut = CH.randrange(0, max(1, len(good.text)))
            return Reply(text=good.text[:cut] if kind == 2 else good.text[cut:], finish="length" if kind == 2 else "stop", tokens=5, cap=tokens)
        return honest(prompt, tokens, stop, imgs, segs)
    def honest(prompt, tokens, stop, imgs, segs=segs):
        if prompt in answers: return Reply(text=answers[prompt], finish="stop", tokens=10, cap=tokens)
        m = re.search(r"This is page (\d+)\.", prompt)                       # ground: answer with the labelled boxes
        if m and not a.noboxes:
            page = int(m.group(1)); out = []
            ASKED["calls"] += 1; ASKED["lines"] += len(re.findall(r"^\d+\. (\S+): ", prompt, re.M))
            for line in re.findall(r"^\d+\. (\S+): ", prompt, re.M):
                box = [0, 0, 10, 10]
                for s in segs:
                    here = [e for e in (s["rules"].get(line) or {}).get("evidence") or [] if e.get("page") == page]
                    if here and page in s["pages"]:
                        e = ([x for x in here if x.get("coarse")] or here)[0]; box = [round(1000 * v) for v in e["bbox"]]
                out.append(box)
            return Reply(text=J({"boxes": out}), finish="stop", tokens=10, cap=tokens)
        return Reply(text="", failed="no oracle answer", cap=tokens)
    task = {"pages": [{"page": n, "image": im} for n, im in enumerate(images, 1)], "types": types}
    try:
        answer, ok, errors, trace, used = adapter._run(task, images, call) if a.chaos else adapter.run(task, call, {})
    except Exception as e:
        import traceback; CRASH.append((f["id"], traceback.format_exc().strip().split("\n")[-3:])); answer, ok, errors, trace, used = adapter.run(task, lambda *x: Reply(text="", failed="x"), {})
    r = G.file_result(answer, f["label"], task, settings)
    rows.append((f["id"], r, used, len(md), errors, "+".join(s["type"] for s in segs)))
    print(f"{f['id']} p{len(md):2d} calls {used:3d}/{4*len(md):3d} score {r.score:.3f} valid {int(r.valid)} split {r.split:.2f} type {r.type_accuracy:.2f} value {r.value_f1:.2f} box {r.box_f1:.2f} page {r.page_f1:.2f} unsup {r.unsupported}/{r.predicted} {rows[-1][5][:50]} | {errors[:70]}")
n = len(rows); print(f"files {n}  pass {sum(r.score >= 0.7 for _, r, *_ in rows)}/{n}  mean score {sum(r.score for _, r, *_ in rows)/n:.3f}  value {sum(r.value_f1 for _, r, *_ in rows)/n:.3f}  box {sum(r.box_f1 for _, r, *_ in rows)/n:.3f}  page {sum(r.page_f1 for _, r, *_ in rows)/n:.3f}")
print("ground calls", ASKED["calls"], "boxes asked", ASKED["lines"])
print("crashes", len(CRASH)); [print("  ", c) for c in CRASH[:6]]
print("invalid answers", sum(1 for _, r, *_ in rows if not r.valid))
