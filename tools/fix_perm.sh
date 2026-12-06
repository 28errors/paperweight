#!/usr/bin/env bash
# The tokenised arrays were written during an earlier root-run, so they are owned by
# root and cannot be replaced by the normal user. Fix ownership, then remove the old
# arrays so prepare_word.py regenerates them cleanly rather than tripping over a
# half-written corpus from a different book set.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1

echo "=== ownership before:"
ls -l data/tokenized_word/ 2>/dev/null

rm -rf data/tokenized_word
mkdir -p data/tokenized_word

echo "=== ready:"
ls -ld data/tokenized_word
