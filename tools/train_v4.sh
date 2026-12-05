#!/usr/bin/env bash
# v4: word level. 4,004 token vocabulary, d=96, 3 layers, ctx=256 words.
#
# Same page budget as v3 (108 pages) but the context window holds ~1,100 characters
# instead of 256, which is the actual fix for "locally fluent nonsense".
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
"$PY" train/train.py --run v4 --steps 20000 --batch 64 --ctx 256 \
  --d-model 96 --n-layer 3 --n-head 6 \
  --data-dir data/tokenized_word --resume --ckpt-every 250 \
  --eval-every 500 --eval-batches 40 --warmup 800 --threads 14 2>&1 | tail -50
