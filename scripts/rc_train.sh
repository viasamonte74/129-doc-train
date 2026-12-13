#!/bin/bash
# Receipt pass: mined receipt pages, with the system tasks sampled to keep them.
cd /workspace/sn129; source env.sh >/dev/null; cd train
latest=$(ls -d runs/s4/step* 2>/dev/null | sort -V | tail -1)
exec python train.py --out runs/s4 --train train_receipt.jsonl ${latest:+--resume $latest} $( [ -z "$latest" ] && echo "--init runs/s3/final" ) \
  --epochs 1 --lr 3e-5 --warmup 0.08 --grad-accum 8 --rank 32 --alpha 64 --eval-every 60 --eval-items 60 --save-every 100 --workers 12 --no-grad-ckpt \
  --eos-weight 5 --vision-lr-mult 0.3 --max-target-tokens 3800 --max-prompt-tokens 14000 --coord-weights --coord-lead 2.0 --coord-last 0.3
