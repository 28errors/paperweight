#!/usr/bin/env bash
# Rebuild everything with the deterministic sampler and re-verify.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "### parity still holds after the reseed change"
"$PY" eval/parity.py --weights out/weights_f32.js --n 3 --out /tmp/p.json 2>&1 | tail -3

echo
echo "### rebuild pdf"
"$PY" pdf/build_pdf.py 2>&1 | tail -8

echo
echo "### pdf script: same query three times must give the same answer"
for i in 1 2 3; do
  PPW_PYTHON="$PY" node out/pdf_ask_run.js pdf/paperweight.pdf "a white rabbit with pink eyes" 2>&1 \
    | grep '^answer'
done

echo
echo "### stage web"
bash tools/stage_web.sh 2>&1 | tail -8
