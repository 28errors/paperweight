#!/usr/bin/env bash
# Exercise grounded answering: positive queries should cite, negative should abstain.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
W="$(pwd)/out/weights_v4_scratch.js"

echo "=== queries the corpus SHOULD answer ==="
for q in "the queen shouted off with her head" \
         "alice fell down the rabbit hole" \
         "what did the hatter say about time" \
         "the pigeon and the serpent" \
         "a white rabbit with pink eyes"; do
  node out/ask_run.js "$W" "$q" 30 2>&1 | grep -E '^(citation|answer|ABSTAINED)' | sed 's/^/  /'
  echo
done

echo "=== queries the corpus should REFUSE ==="
for q in "what is the capital of france" \
         "how do i file a tax return" \
         "explain quantum entanglement" \
         "who won the 2018 world cup"; do
  node out/ask_run.js "$W" "$q" 30 2>&1 | grep -E '^(citation|ABSTAINED)' | sed 's/^/  /'
  echo
done
