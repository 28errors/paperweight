#!/usr/bin/env bash
# v5: same architecture as v4, on a 3.2x corpus and a 6,004-word vocabulary, with a
# training budget sized from tokens_seen instead of from a step count picked by feel.
#
# Why v4 failed: get_batch draws random offsets with replacement, so
# tokens_seen = steps * batch * ctx regardless of how big the corpus is. v4's
# 20,000 steps were 327.7M tokens against a 2.05M-token corpus, which is 160 epochs.
# No model needs 160 passes over 2M tokens; it memorises and validation rises. That is
# exactly what the eval curve did, from step 2,500 onward.
#
# The first attempt at this script repeated the mistake more subtly: it tripled the
# corpus but kept a large step count, which is still 69 epochs for 23 hours. Tripling
# the corpus only helps if the step count comes down with it.
#
# Budget here: 4 epochs over 6.19M tokens = 1,511 steps, about 1.3 h at the measured
# 3.14 s/step. Deliberately past Chinchilla-optimal (1,142 steps, 18.7M tokens for
# 936K params) because a little repetition is harmless and compute is cheap here.
# Below 3 epochs would leave compute unspent; above 8 buys mostly memorisation.
#
# Deliberately NOT changed: d_model, layer count, heads, context, batch. The point is
# to isolate the data and budget effect against v4, so only those may move.
#
# ckpt/eval every 100 steps: at 1,511 total steps, evaluating every 500 would give
# three points, and you cannot find a minimum with three points.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python

"$PY" train/train.py --run v5 --steps 1511 --batch 64 --ctx 256 \
  --d-model 96 --n-layer 3 --n-head 6 \
  --data-dir data/tokenized_word --ckpt-every 100 \
  --eval-every 100 --eval-batches 40 --warmup 120 --threads 14 2>&1 | tail -60
