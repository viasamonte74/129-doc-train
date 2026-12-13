#!/bin/bash
# Image-extract pass: short one-page documents are extracted with the page image in view (artifact_next harness).
cd /workspace/sn129; source env.sh >/dev/null; cd train
latest=$(ls -d runs/s5/step* 2>/dev/null | sort -V | tail -1)
exec python train.py --out runs/s5 --train train_image.jsonl ${latest:+--resume $latest} $( [ -z "$latest" ] && echo "--init runs/s4/final" ) \
  --epochs 1 --lr 5e-5 --warmup 0.08 --grad-accum 8 --rank 32 --alpha 64 --eval-every 100 --eval-items 60 --save-every 100 --workers 12 --no-grad-ckpt \
  --eos-weight 5 --vision-lr-mult 0.3 --max-target-tokens 3800 --max-prompt-tokens 14000 --coord-weights --coord-lead 2.0 --coord-last 0.3
