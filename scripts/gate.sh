#!/bin/bash
# Test gate: one model + the current artifact through the engine.
#   gate.sh MODEL_DIR TAG [SYS_ARGS...]     e.g. gate.sh work/slm_step9998 s3 --limit 105      (SYS_ARGS go to the clean system run)
# Steps: system files clean, the 60 packets again with a fault on every first call, the 478 parsing outputs. Prints a verdict for each.
# A step whose output file is already complete is not repeated, so the script can be restarted.
MODEL=$1; TAG=$2; shift 2
cd /workspace/sn129/train
[ -f ../env.sh ] && source ../env.sh >/dev/null 2>&1
export DOCPARSE_BASE=${DOCPARSE_BASE:-/workspace/sn129/work/Qwen3.5-4B} DOCPARSE_DATA=${DOCPARSE_DATA:-/workspace/sn129/data}
PY=${GATE_PY:-../venv/bin/python}; URL=http://127.0.0.1:8000
../engine.sh $(realpath $MODEL) || exit 1
echo "== parsing ($(date -u +%H:%M))"
[ -n "$GATE_NO_PARSE" ] || $PY engine_infer.py out/gate_${TAG}_parse.jsonl 2>&1 | tail -1
echo "== system, clean ($(date -u +%H:%M))"
$PY sys_eval.py run $URL out/gate_${TAG}_sys.jsonl --items sys_gate.json --artifact ../artifact "$@" 2>&1 | grep -c "^file"
echo "== system, faults on the packets ($(date -u +%H:%M))"
[ -n "$GATE_NO_FAULTS" ] || $PY sys_eval.py run $URL out/gate_${TAG}_fault.jsonl --items sys_gate.json --artifact ../artifact --fault mix --reverse --limit 60 2>&1 | grep -c "^file"
echo "== verdicts ($(date -u +%H:%M))"
$PY sys_eval.py score out/gate_${TAG}_sys.jsonl --items sys_gate.json --show 8 --gate ${GATE_MIN:-100} --json out/gate_${TAG}_sys.json ${GATE_BASE:+--against $GATE_BASE} 2>&1 | grep -v Warning
[ -f out/gate_${TAG}_fault.jsonl ] && $PY sys_eval.py score out/gate_${TAG}_fault.jsonl --items sys_gate.json --show 4 --gate 60 2>&1 | grep -v Warning
[ -f out/gate_${TAG}_parse.jsonl ] && $PY score.py out/gate_${TAG}_parse.jsonl --against out/final.jsonl --fails 8 2>&1 | grep -v Warning
echo GATE_DONE
