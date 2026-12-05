#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
V="$HOME/.venvs/pageproof/bin/python"
echo "== existing venv"
"$V" - <<'PY'
import numpy, torch
print("numpy", numpy.__version__, "torch", torch.__version__)
PY
echo "== installing pdf tooling"
uv pip install --python "$V" "reportlab>=4.0" "pypdf>=5.0" "pikepdf>=9.0" 2>&1 | tail -3
"$V" - <<'PY'
import reportlab, pypdf, pikepdf
print("reportlab", reportlab.Version, "pypdf", pypdf.__version__, "pikepdf", pikepdf.__version__)
from reportlab.pdfgen import canvas
from reportlab.lib.colors import black
print("acroform available:", hasattr(canvas.Canvas, "acroForm"))
PY
