#!/usr/bin/env bash
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python
echo "== char v2 blob"
"$PY" pdf/verify_blob.py out/weights_char.js
echo "== word v4 blob"
"$PY" pdf/verify_blob.py out/weights_v4_scratch.js
