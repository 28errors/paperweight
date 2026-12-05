#!/usr/bin/env bash
# Rebuild the word corpus and re-check the two tokenisers agree.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "### prepare word corpus"
"$PY" train/prepare_word.py 2>&1 | head -14

echo
echo "### tokeniser parity"
"$PY" eval/tokenizer_parity.py 2>&1 | tail -22
