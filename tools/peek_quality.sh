#!/usr/bin/env bash
# Snapshot quality mid-run: export the current checkpoint and read its prose.
# Does not touch out/weights.js, which stays as the published int8 blob until the
# run is finished, so the live demo keeps working while this happens.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python
CKPT=${1:-train/runs/v2/model.pt}

echo "== checkpoint"
"$PY" - <<'PYEOF'
import torch, json
st = torch.load("train/runs/v2/model.pt", map_location="cpu", weights_only=False)
print(json.dumps({"step": st["step"], "val_loss": round(st["val_loss"], 4),
                  "cfg": st["cfg"]}))
PYEOF

echo
echo "== export (int8, scratch)"
"$PY" train/export.py --ckpt "$CKPT" --mode int8 --out out/weights_v2_scratch.js 2>&1 | tail -3

echo
echo "== held-out loss and samples"
"$PY" eval/quality.py --ckpt "$CKPT" --weights out/weights_v2_scratch.js --n-new 200 2>&1 | tail -25
