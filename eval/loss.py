"""Where do the points go? For every labelled value in a system test run, say why it did or did not earn value, page and box credit."""
import json, sys, collections
sys.path.insert(0, "/workspace/sn129/train")
import official_docparse as G
out = sys.argv[1]; items = {i["id"]: i for i in json.load(open(sys.argv[2] if len(sys.argv) > 2 else "/workspace/sn129/train/sys_items.json"))}
C = collections.Counter(); bytype = collections.defaultdict(collections.Counter); ious = []; exm = collections.defaultdict(list)
WHOLE = [0.0, 0.0, 1.0, 1.0]
for l in open(out):
    r = json.loads(l); lab = items[r["id"]]["label"]
    truth = {tuple(s["pages"]): s for s in lab["segments"]}
    for seg in r["answer"]["segments"]:
        t = truth.get(tuple(seg["pages"]))
        if t is None or t["type"] != seg["type"]: C["segment unmatched"] += 1; continue
        rules = t.get("rules") or {}; exp = t.get("data") or {}
        mine = G.leaves(seg.get("data") or {}, rules, exp); theirs = G.leaves(exp, rules)
        T = bytype[t["type"]]
        for path, want in theirs.items():
            if want is None: continue
            C["true values"] += 1; T["true"] += 1
            have = mine.get(path)
            if have is None: C["value missing"] += 1; T["value missing"] += 1; continue
            rule = rules.get(path) or {}
            if not G.same_value(have, want, rule):
                C["value wrong"] += 1; T["value wrong"] += 1
                if len(exm["wrong"]) < 14: exm["wrong"].append((r["id"], path, repr(have)[:50], repr(want)[:50]))
                continue
            C["value right"] += 1
            cited = [c for c in seg["citations"] if c["field_path"] == path]
            boxed, on_page = G._grounded(rule, cited)
            ev = [e for e in rule.get("evidence") or [] if e.get("page") is not None]
            if not on_page:
                C["page wrong"] += 1; T["page wrong"] += 1
                if len(exm["page"]) < 10: exm["page"].append((r["id"], path, [c["page"] for c in cited], sorted({e["page"] for e in ev}), repr(want)[:40]))
            if boxed: C["box right"] += 1; continue
            T["box miss"] += 1
            if not cited: why = "no citation"
            elif not on_page: why = "box miss: wrong page"
            elif all(c["bbox"] == WHOLE for c in cited): why = "box miss: whole-page fallback (never asked or no answer)"
            else:
                best = max((G._iou(c["bbox"], e["bbox"]) for c in cited for e in ev if e.get("page") == c["page"] and isinstance(e.get("bbox"), list)), default=0)
                ious.append(best); why = "box miss: model box overlaps %s" % ("0.3-0.5" if best >= .3 else "0.01-0.3" if best > 0.01 else "nothing")
                single, groups = G._instances(ev)
                if not single and groups and all(len(g) > 1 for g in groups): why = "box miss: value spans several lines (needs one box per line)"
            C[why] += 1
        for path, have in mine.items():
            if have is not None and theirs.get(path) is None: C["unsupported (extra value)"] += 1; T["unsupported"] += 1
n = C["true values"]
print("values in labels", n)
for k, v in C.most_common(): print(f"  {k:62s} {v:6d}  {v/n:6.3f}")
print("by type:")
for t, T in bytype.items(): print(f"  {t:32s} true {T['true']:5d}  missing {T['value missing']:4d} wrong {T['value wrong']:4d} unsupported {T['unsupported']:4d} page wrong {T['page wrong']:4d} box miss {T['box miss']:4d}")
for k, v in exm.items():
    print("examples:", k)
    for e in v: print("   ", e)
