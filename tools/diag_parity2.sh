#!/usr/bin/env bash
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
"$PY" train/export.py --mode int8 --out out/weights.js >/dev/null 2>&1
"$PY" train/export.py --mode f32 --out out/weights_f32.js >/dev/null 2>&1
echo "=== f32 parity ==="
"$PY" eval/parity.py --weights out/weights_f32.js --n 4 --out /tmp/p_f32.json 2>&1 | head -8
echo "=== int8 parity ==="
"$PY" eval/parity.py --weights out/weights.js --n 4 --out /tmp/p_i8.json 2>&1 | head -8
