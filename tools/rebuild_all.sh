#!/usr/bin/env bash
# Rebuild every generated artefact from the saved checkpoint and re-run all checks.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "### checkpoint"
"$PY" - <<'PYEOF'
import torch, json
st = torch.load("train/runs/base/model.pt", map_location="cpu", weights_only=False)
print(json.dumps({"step": st["step"], "val_loss": round(st["val_loss"], 4)}))
PYEOF

echo
echo "### export"
"$PY" train/export.py --mode int8 --out out/weights.js 2>&1 | tail -4
"$PY" train/export.py --mode f32 --out out/weights_f32.js 2>&1 | tail -2

echo
echo "### evaluate"
"$PY" eval/evaluate.py 2>&1 | head -6

echo
echo "### parity float32"
"$PY" eval/parity.py --weights out/weights_f32.js --n 6 --out eval/parity_f32.json 2>&1 | tail -5

echo
echo "### generation agreement int8"
"$PY" eval/generate.py --n 8 --n-new 30 2>&1 | tail -6

echo
echo "### build pdf"
"$PY" pdf/build_pdf.py 2>&1 | tail -9

echo
echo "### verify pdf"
"$PY" pdf/verify_pdf.py 2>&1 | tail -4

echo
echo "### run the pdf's own script"
cp -f out/weights.js out/kernel.js web/
PPW_PYTHON="$PY" node out/pdf_script_run.js pdf/paperweight.pdf "the queen" 40
