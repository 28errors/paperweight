#!/usr/bin/env bash
# v3: d=128, 4 layers, 8 heads, ctx=256. 831,104 params, 120 pages of weight text.
#
# The box has 16 cores, not the 4 assumed when this was first queued, so v3 gets
# 10 threads and leaves the rest for v2. Restarted early on purpose: it was only
# 575 steps in, so restarting costs minutes rather than hours.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
"$PY" train/train.py --run v3 --steps 30000 --batch 64 --ctx 256 \
  --d-model 128 --n-layer 4 --n-head 8 \
  --eval-every 500 --eval-batches 30 --warmup 600 --threads 14 2>&1 | tail -50
