#!/usr/bin/env bash
# Depth ablation: does adding layers fix the flat-context problem?

# The measurement that prompted this: loss by position inside the 256-token window was
# essentially flat (4.56 early, 4.37 mid, 4.50 late), so the model is not routing information
# across the window. A next-token predictor needs that routing to stay on topic. Depth is the
# cheapest structural change that could produce it, and it is testable in ~90 minutes rather
# than the day a data crawl would cost.

# Two runs, identical in everything except --n-layer, so the comparison isolates depth:
#   depth3 = current shape, the control
#   depth6 = same width, twice the blocks, roughly 1.6M params
#
# 800 steps each. Not 400: at 400 the control is still on the steep part of its curve (val
# 4.80 at step 400 versus 4.53 at 800) and the two runs would not be comparable yet.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

run_one() {
  local name="$1" layers="$2"
  echo "=============================================================="
  echo "=== $name  (n_layer=$layers)"
  echo "=============================================================="
  rm -rf "train/runs/$name"
  "$PY" train/train.py --run "$name" --steps 800 --batch 64 --ctx 256 \
    --d-model 96 --n-layer "$layers" --n-head 6 \
    --data-dir data/tokenized_word --ckpt-every 200 \
    --eval-every 200 --eval-batches 40 --warmup 120 --threads 14 2>&1 | tail -30
  echo
}

run_one depth3 3
run_one depth6 6

echo
echo "=============================================================="
echo "=== comparison"
echo "=============================================================="
"$PY" - <<'PYEOF'
import json
from pathlib import Path

print(f"{'run':<10} {'params':>10} {'steps':>7} {'best val':>10} {'final val':>10}")
print("-" * 52)
for name in ("depth3", "depth6"):
    p = Path(f"train/runs/{name}")
    if not p.exists():
        print(f"{name:<10} MISSING")
        continue
    meta = json.loads((p / "meta.json").read_text())
    rows = [json.loads(l) for l in (p / "metrics.jsonl").read_text().splitlines()
            if '"eval"' in l]
    if not rows:
        print(f"{name:<10} no evals")
        continue
    best = min(r["val_loss"] for r in rows)
    final = rows[-1]["val_loss"]
    print(f"{name:<10} {meta.get('n_params', 0):>10,} {meta.get('steps', 0):>7} "
          f"{best:>10.4f} {final:>10.4f}")
PYEOF
