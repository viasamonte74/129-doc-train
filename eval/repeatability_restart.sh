#!/bin/bash
# Is the engine repeatable? Same calls within one session, and again after restarting the engine container.
cd /workspace/sn129/train; source ../venv/bin/activate; export DOCPARSE_BASE=/workspace/sn129/work/Qwen3.5-4B DOCPARSE_DATA=/workspace/sn129/data
for round in a b; do rm -f out/det_$round.jsonl; python sys_eval.py run http://127.0.0.1:8000 out/det_$round.jsonl --artifact ../work/dl_art --limit 2 2>&1 | grep -c "^file"; done
../engine.sh /workspace/sn129/work/dl_slm >/dev/null
for round in c d; do rm -f out/det_$round.jsonl; python sys_eval.py run http://127.0.0.1:8000 out/det_$round.jsonl --artifact ../work/dl_art --limit 2 2>&1 | grep -c "^file"; done
python - <<'PY'
import json
L = {r: [json.loads(l) for l in open(f"/workspace/sn129/train/out/det_{r}.jsonl")] for r in "abcd"}
def replies(rows): return [(c["prompt"][-60:], c["reply"]) for r in rows for c in r["raw"]] + [m for r in rows for m in r["markdown"]]
base = replies(L["a"])
for r in "bcd":
    other = replies(L[r]); same = sum(x == y for x, y in zip(base, other))
    print(f"run a vs run {r} ({'same engine session' if r == 'b' else 'after engine restart'}): {same}/{len(base)} model replies identical")
PY
echo DET_DONE
