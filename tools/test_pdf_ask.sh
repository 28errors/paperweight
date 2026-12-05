#!/usr/bin/env bash
# Drive ppwAsk inside the built PDF for several queries.
# Uses a script file because inline quoting through wsl.exe silently drops
# variables (a loop once ran every query as the empty string and fell back to the
# default, which looked exactly like a retrieval bug).
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "=== should cite ==="
for q in "a white rabbit with pink eyes" \
         "the queen shouted off with her head" \
         "alice fell down the rabbit hole"; do
  printf '\n--- %s\n' "$q"
  PPW_PYTHON="$PY" node out/pdf_ask_run.js pdf/paperweight.pdf "$q" 2>&1 \
    | grep -E '^(answer|source|diag)'
done

echo
echo "=== should abstain ==="
for q in "what is the capital of france" \
         "explain quantum entanglement" \
         "how do i file a tax return"; do
  printf '\n--- %s\n' "$q"
  PPW_PYTHON="$PY" node out/pdf_ask_run.js pdf/paperweight.pdf "$q" 2>&1 \
    | grep -E '^(answer|source|diag)'
done
