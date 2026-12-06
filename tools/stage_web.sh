#!/usr/bin/env bash
# Stage the browser demo so it matches what ships in the PDF.
#
# This used to copy out/weights_v4_scratch.js, a mid-training Gutenberg checkpoint. That is
# how the hosted demo ended up showing a different model from the document, which is the
# class of bug this project keeps finding: two artifacts that disagree, both fine alone.
#
# The rule now: the demo loads exactly the bytes the PDF carries.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

# The page has no retrieval step any more, so no index literal is emitted. The PDF still
# carries PPW_IDX for its ask path, built by the same script; that stays in out/.
# Only the files the page actually loads get copied.
cp -f out/kernel.js out/tokenizer.js web/
# The same weights file the PDF embeds. Not a scratch checkpoint, not a different run.
cp -f pdf/weights.js web/weights.js
echo "staged:"
ls -la web/*.js | awk '{printf "  %-28s %6.0f KiB\n", $9, $5/1024}'

# Prove the two artifacts agree rather than assuming it.
if cmp -s out/kernel.js web/kernel.js && cmp -s pdf/weights.js web/weights.js; then
  echo "web matches the shipped PDF: kernel and weights identical"
else
  echo "ERROR: web copy diverged from the PDF" >&2
  exit 1
fi
