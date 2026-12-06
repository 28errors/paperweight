#!/usr/bin/env bash
# Rebuild the index (now carrying full text) and the PDF (now printing the corpus).
# A script file rather than an inline -lc string, because $PY gets expanded by the Windows
# shell before it reaches bash and the commands run as shell builtins instead of Python.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "=== 1. index with full text"
"$PY" train/build_index.py 2>&1 | tail -8 || { echo "FAIL: build_index"; exit 1; }

echo
echo "=== 2. index size on disk"
ls -l data/index/index.json out/retrieval_index.js 2>/dev/null | awk '{printf "  %-34s %s bytes\n", $9, $5}'

echo
echo "=== 3. build the pdf"
"$PY" pdf/build_pdf.py 2>&1 | tail -10 || { echo "FAIL: build_pdf"; exit 1; }

echo
echo "=== 4. build info"
cat pdf/build_info.json
