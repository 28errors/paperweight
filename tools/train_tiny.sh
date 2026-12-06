#!/usr/bin/env bash
# TinyStories run: the same architecture that produced word-salad on Victorian novels.
#
# This is a controlled comparison, not a new attempt at the same thing. Everything except
# the corpus is held at v5's values:
#
#   architecture  d_model 96, 3 layers, 6 heads, ctx 256   (identical)
#   budget        ~1,600 steps, 16,384 tokens/step = 26M tokens (v5 saw 24.8M)
#   split         by document, val never seen in training
#
# The only changed variable is the data: 190k TinyStories instead of 41 Gutenberg novels.
# So if the prose is coherent here and was not there, the corpus was the ceiling and that is
# a clean result. If it is still word-salad, the ceiling is the model size and I stop
# attributing it to the data.
#
# Vocabulary is 2,004 words rather than 6,004 on purpose. TinyStories is deliberately narrow;
# a wide vocabulary reintroduces the unpredictable long tail. OOV is 7.26% of training tokens,
# which is a real cost and is reported rather than hidden.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

"$PY" train/train.py --run tiny --steps 1600 --batch 64 --ctx 256 \
  --d-model 96 --n-layer 3 --n-head 6 \
  --data-dir data/tinystories --ckpt-every 100 \
  --eval-every 100 --eval-batches 40 --warmup 120 --threads 14 2>&1 | tail -50
