#!/bin/bash
# Extra pass: every 10-Q page-by-page row with the corrected page attribution, plus a sample of the other tasks.
cd /workspace/sn129; source env.sh >/dev/null; cd train
latest=$(ls -d runs/s2/step* 2>/dev/null | sort -V | tail -1)
exec python train.py --out runs/s2 --train train_fin.jsonl ${latest:+--resume $latest} $( [ -z "$latest" ] && echo "--init runs/s1/step1100" ) \
  --epochs 1 --lr 5e-5 --grad-accum 8 --rank 32 --alpha 64 --eval-every 150 --eval-items 60 --save-every 100 --workers 12 --no-grad-ckpt \
  --eos-weight 5 --vision-lr-mult 0.3 --max-target-tokens 3800 --max-prompt-tokens 14000
