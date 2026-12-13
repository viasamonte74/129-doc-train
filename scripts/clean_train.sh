#!/bin/bash
# One run from the base model with every task from the first step (independent of the r1 -> s4 chain).
cd /workspace/sn129; source env.sh >/dev/null; cd train
latest=$(ls -d runs/c1/step* 2>/dev/null | sort -V | tail -1)
exec python train.py --out runs/c1 --train train_clean.jsonl ${latest:+--resume $latest} \
  --epochs 1 --lr 1e-4 --warmup 0.03 --grad-accum 8 --rank 32 --alpha 64 --eval-every 250 --eval-items 60 --save-every 250 --workers 12 --no-grad-ckpt \
  --eos-weight 5 --vision-lr-mult 0.3 --max-target-tokens 3800 --max-prompt-tokens 14000 --coord-weights --coord-lead 2.0 --coord-last 0.3 --seed 2027
