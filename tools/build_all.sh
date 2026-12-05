#!/usr/bin/env bash
# End-to-end: export weights -> parity test -> eval -> build PDF -> build web.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
CKPT=${1:-train/runs/base/model.pt}

echo "### 1. export"
$PY train/export.py --ckpt "$CKPT" --out out/weights.js || exit 1

echo "### 2. parity (JS kernel vs PyTorch)"
$PY eval/parity.py --ckpt "$CKPT" --weights out/weights.js --n 6
PARITY=$?
echo "parity exit=$PARITY"

echo "### 3. evaluate"
$PY eval/evaluate.py --ckpt "$CKPT"

echo "### 4. build PDF"
$PY pdf/build_pdf.py

echo "### 5. stage web demo"
mkdir -p web
cp -f out/weights.js out/kernel.js web/
echo done
