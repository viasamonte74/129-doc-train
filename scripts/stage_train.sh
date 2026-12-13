#!/bin/bash
# Multi-task continuation: system stages + page parsing, from the final parsing adapter. Resumes from its newest checkpoint.
cd /workspace/sn129; source env.sh >/dev/null; cd train
latest=$(ls -d runs/s1/step* 2>/dev/null | sort -V | tail -1)
exec python train.py --out runs/s1 --train train_stages.jsonl ${latest:+--resume $latest} $( [ -z "$latest" ] && echo "--init runs/r1/final" ) \
  --epochs 1 --lr 1e-4 --grad-accum 8 --rank 32 --alpha 64 --eval-every 300 --eval-items 60 --save-every 100 --workers 12 --no-grad-ckpt \
  --eos-weight 5 --vision-lr-mult 0.3 --max-target-tokens 3800 --max-prompt-tokens 14000
