#!/usr/bin/env bash
# Re-export both the char weights and the v4 word weights under blob version 2,
# then confirm the kernel still handles both granularities.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "### char weights (v1 checkpoint) -> version 2 blob"
"$PY" train/export.py --ckpt train/runs/v2/model.pt --mode int8 --out out/weights_char.js 2>&1 | tail -2

echo
echo "### v4 word weights"
"$PY" train/export.py --ckpt train/runs/v4/model.pt --mode int8 \
  --out out/weights_v4_scratch.js --vocab data/tokenized_word/vocab.json 2>&1 | tail -2

echo
echo "### char path"
node out/sample_run.js "$(pwd)/out/weights_char.js" "alice was" 40 0.8 2>&1 | tail -2

echo
echo "### word path"
node out/sample_word.js "$(pwd)/out/weights_v4_scratch.js" "she had never" 40 0.8 2>&1 | tail -2

echo
echo "### blob check"
"$PY" pdf/verify_blob.py out/weights_char.js
"$PY" pdf/verify_blob.py out/weights_v4_scratch.js
