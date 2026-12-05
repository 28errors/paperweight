#!/usr/bin/env bash
# Smoke test: 300 steps, 30s, prints val loss. Verifies the whole loop runs.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
$PY train/train.py --run smoke --steps 300 --eval-every 100 --eval-batches 8 --warmup 50 --threads 4 2>&1 | tail -20
