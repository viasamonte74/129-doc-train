#!/bin/bash
# How many different outcomes does the same set of calls have across engine restarts?
cd /workspace/sn129/train; source ../venv/bin/activate; export DOCPARSE_BASE=/workspace/sn129/work/Qwen3.5-4B DOCPARSE_DATA=/workspace/sn129/data
for r in 1 2 3 4 5 6; do
  ../engine.sh /workspace/sn129/work/dl_slm >/dev/null
  rm -f out/det3_$r.jsonl; python sys_eval.py run http://127.0.0.1:8000 out/det3_$r.jsonl --artifact ../work/dl_art --limit 2 2>&1 | grep -c "^file"
done
python - <<'PY'
import json, hashlib, collections
sig = {}
for r in range(1, 7):
    rows = [json.loads(l) for l in open(f"/workspace/sn129/train/out/det3_{r}.jsonl")]
    calls = [c["reply"] for x in rows for c in x["raw"]] + [m for x in rows for m in x["markdown"]]
    sig[r] = [hashlib.sha1(c.encode()).hexdigest()[:6] for c in calls]
n = len(sig[1])
print("calls per run", n)
print("whole-run signatures:", {r: hashlib.sha1("".join(s).encode()).hexdigest()[:6] for r, s in sig.items()})
vary = [i for i in range(n) if len({sig[r][i] for r in sig}) > 1]
print("calls whose reply changed across the 6 sessions:", len(vary), "of", n)
for i in vary: print("  call", i, "outcomes by session:", [sig[r][i] for r in sorted(sig)], "distinct", len({sig[r][i] for r in sig}))
PY
echo DET3_DONE
