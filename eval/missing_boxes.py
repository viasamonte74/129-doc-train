import json, sys, collections
sys.path.insert(0, "/workspace/sn129/train")
import official_docparse as G
items = {i["id"]: i for i in json.load(open("/workspace/sn129/train/sys_items.json"))}
C = collections.Counter(); ex = collections.defaultdict(list); perfile = collections.Counter()
for l in open(sys.argv[1]):
    r = json.loads(l); lab = items[r["id"]]["label"]; truth = {tuple(s["pages"]): s for s in lab["segments"]}
    for seg in r["answer"]["segments"]:
        t = truth.get(tuple(seg["pages"]))
        if t is None or t["type"] != seg["type"]: continue
        rules = t["rules"]; mine = G.leaves(seg["data"] or {}, rules, t["data"]); theirs = G.leaves(t["data"], rules)
        for c in seg["citations"]:
            p = c["field_path"]
            if theirs.get(p) is None or mine.get(p) is None or not G.same_value(mine[p], theirs[p], rules.get(p) or {}): continue
            if c["bbox"] != [0.0, 0.0, 1.0, 1.0]: continue
            leaf = p.split(".")[-1]
            why = "quote not found in page text" if not c["quote"] else "quote found, no box (call budget or short reply)"
            C[(why, leaf)] += 1; perfile[(r["id"], why)] += 1
            if len(ex[why]) < 12: ex[why].append((r["id"], p, repr(mine[p])[:60], c["page"]))
for k, v in C.most_common(20): print(v, k)
print(perfile.most_common(12))
for k, v in ex.items():
    print(k); [print("   ", e) for e in v]
