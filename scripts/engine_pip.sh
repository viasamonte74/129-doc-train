#!/bin/bash
# The arena's engine version (vLLM 0.32.0) installed with pip, for a machine without Docker. Same arguments as the runner.
pkill -f "vllm.entrypoints.openai.api_serve[r]" 2>/dev/null; sleep 3
source /workspace/sn129/vllm_env/bin/activate
HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 nohup python -m vllm.entrypoints.openai.api_server --model ${1} --served-model-name slm --port 8000 --host 127.0.0.1 \
  --max-model-len 36864 --seed 0 --gpu-memory-utilization 0.45 --max-num-seqs 1 --dtype bfloat16 --max-logprobs 1 --no-enable-prefix-caching \
  --trust-request-chat-template --limit-mm-per-prompt '{"image": 1}' > /workspace/sn129/logs/vllm_engine.log 2>&1 &
PID=$!
until curl -s -o /dev/null --max-time 3 http://127.0.0.1:8000/v1/models || ! kill -0 $PID 2>/dev/null; do sleep 5; done
kill -0 $PID 2>/dev/null && echo "engine up" || { tail -5 /workspace/sn129/logs/vllm_engine.log; exit 1; }
