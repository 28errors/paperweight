#!/usr/bin/env bash
# Export a v4 checkpoint and read what it writes. Usage: tools/peek_word.sh [run]
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python
RUN="${1:-v4}"
CKPT="train/runs/$RUN/model.pt"

echo "### checkpoint"
"$PY" - <<PYEOF
import torch, json
st = torch.load("$CKPT", map_location="cpu", weights_only=False)
print(json.dumps({"step": st["step"], "val_loss": round(st["val_loss"], 4),
                  "vocab": len(st["vocab"]), "cfg": st["cfg"]}))
PYEOF

echo
echo "### export"
"$PY" train/export.py --ckpt "$CKPT" --mode int8 --out "out/weights_${RUN}_scratch.js" \
  --vocab data/tokenized_word/vocab.json 2>&1 | tail -3

echo
echo "### samples"
for p in "alice was" "the queen" "she had never" "in the middle of"; do
  echo "-- $p"
  node out/sample_word.js "$(pwd)/out/weights_${RUN}_scratch.js" "$p" 45 0.8 2>&1 | tail -2
done
