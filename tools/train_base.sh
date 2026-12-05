#!/usr/bin/env bash
# Full training run. ~15-20 min on CPU (4 threads).
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
$PY train/train.py --run base --steps 8000 --batch 64 --eval-every 500 \
  --eval-batches 30 --warmup 300 --threads 4 2>&1 | tail -60
