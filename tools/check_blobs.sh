#!/usr/bin/env bash
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python
echo "== old committed blob"
"$PY" pdf/verify_blob.py out/weights.js
echo "== v2 scratch blob"
"$PY" pdf/verify_blob.py out/weights_v2_scratch.js
