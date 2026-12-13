#!/bin/bash
# Start the arena's pinned engine image on a model folder, with the runner's arguments (profile P1).
docker rm -f mt-engine >/dev/null 2>&1
docker run -d --name mt-engine --gpus all --shm-size 8g -p 127.0.0.1:8000:8000 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -v ${1:-/workspace/sn129/work/slm_repo}:/model:ro vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9 \
  --model /model --served-model-name slm --port 8000 --host 0.0.0.0 --max-model-len 36864 --seed 0 --gpu-memory-utilization 0.9 \
  --max-num-seqs 1 --dtype bfloat16 --max-logprobs 1 --no-enable-prefix-caching --trust-request-chat-template --limit-mm-per-prompt '{"image": 1}' | cut -c1-12
until curl -s -o /dev/null --max-time 3 http://127.0.0.1:8000/v1/models || ! docker ps -q -f name=mt-engine | grep -q .; do sleep 5; done
docker ps -a -f name=mt-engine --format '{{.Status}}'
