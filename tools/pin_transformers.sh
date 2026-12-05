#!/usr/bin/env bash
# Pin transformers to a version that works with torch 2.5.1, so a real pretrained
# teacher can be loaded for distillation.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
V="$HOME/.venvs/pageproof/bin/python"
uv pip install --python "$V" "transformers==4.44.2" "tokenizers<0.21" 2>&1 | tail -4
"$V" - <<'PY'
import torch, transformers
print("torch", torch.__version__)
print("transformers", transformers.__version__)
from transformers import AutoModelForCausalLM, AutoTokenizer
print("AutoModel import ok")
PY
