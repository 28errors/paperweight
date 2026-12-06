#!/usr/bin/env bash
# Pick the vocabulary size from measured OOV rate rather than by feel.
#
# Bigger vocab means more embedding rows printed into the PDF, so this is a real
# trade: tokens/param ratio improves until the embedding matrix starts to dominate
# the parameter budget. Print OOV for each candidate and decide from the numbers.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

for v in 4000 6000 8000; do
  echo "=== vocab $v"
  "$PY" train/prepare_word.py --vocab-size "$v" 2>&1 | grep -E '"oov|"vocab_size|"train_tokens|"val_tokens|"total_tokens' 
  echo
done
