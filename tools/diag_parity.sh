#!/usr/bin/env bash
# Does the JS port match PyTorch with exact weights, or is int8 the problem?
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "=== f32 export ==="
$PY train/export.py --mode f32 --out out/weights_f32.js 2>&1 | tail -3

echo
echo "=== parity with f32 weights (port correctness) ==="
$PY eval/parity.py --weights out/weights_f32.js --n 4 --tol 1e-4 2>&1 | head -12

echo
echo "=== parity with int8 weights (quantisation cost) ==="
$PY eval/parity.py --weights out/weights.js --n 4 --tol 1e-4 2>&1 | head -12
