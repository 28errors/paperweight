#!/usr/bin/env bash
# Rebuild the PDF and execute its embedded script exactly as Acrobat would.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python

"$PY" pdf/build_pdf.py >/dev/null 2>&1 || { echo "build failed"; exit 1; }
echo "=== built ==="
"$PY" pdf/verify_pdf.py | tail -3

echo
echo "=== executing the PDF's own script (no Acrobat) ==="
PPW_PYTHON="$PY" node out/pdf_script_run.js pdf/paperweight.pdf "${1:-alice was}" "${2:-40}"
