#!/bin/bash
# Training job for pm2. Resumes from the newest checkpoint in runs/$RUN, so a restart loses little.
RUN=${RUN:-r1}
cd /workspace/sn129; source env.sh >/dev/null; cd train
latest=$(ls -d runs/$RUN/step* 2>/dev/null | sort -V | tail -1)
echo "=== starting run $RUN; resume from: ${latest:-nothing (fresh start)}"
exec python train.py --out runs/$RUN ${latest:+--resume $latest} --epochs 3 --lr 1e-4 --grad-accum 8 --rank 32 --alpha 64 \
  --eval-every 300 --eval-items 100 --save-every 50 --workers 12 --no-grad-ckpt --eos-weight 5 --vision-lr-mult 0.3
