#!/usr/bin/env bash
# Full run: 3 layers, d=96, ctx=256, 9.2M characters split by book.
# 40,000 steps at ~0.95 s/step is roughly 10.5 hours and ~53 epochs.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
"$PY" train/train.py --run v2 --steps 40000 --batch 48 --ctx 256 \
  --d-model 96 --n-layer 3 --n-head 6 \
  --eval-every 1000 --eval-batches 40 --warmup 1000 --threads 4 2>&1 | tail -60
