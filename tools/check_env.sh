#!/usr/bin/env bash
set -uo pipefail
P=/home/onfoe/.venvs/pageproof/bin/python
echo "torch:"
"$P" -c 'import torch; print(torch.__version__)'
echo "transformers:"
"$P" -c 'import transformers; print(transformers.__version__)' 2>&1 | tail -2
echo "safetensors:"
"$P" -c 'import safetensors; print(safetensors.__version__)' 2>&1 | tail -1
echo "numpy:"
"$P" -c 'import numpy; print(numpy.__version__)'
