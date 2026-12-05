"""Estimate time to completion for a run from its own log.

Reading a rate off the log rather than guessing means the ETA updates as the box
gets more or less busy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def eta(run: str) -> str:
    path = ROOT / "train" / "runs" / run / "metrics.jsonl"
    if not path.exists():
        return f"{run}: no log"
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    pts = [(d["step"], d["elapsed_s"]) for d in lines
           if "elapsed_s" in d and d.get("step", 0) > 0]
    if len(pts) < 2:
        return f"{run}: not enough points"
    # Rate over the most recent stretch, which reflects current CPU contention.
    recent = pts[-40:] if len(pts) > 40 else pts
    per_step = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])
    meta = json.loads((path.parent / "meta.json").read_text())
    total = meta["args"]["steps"]
    done = pts[-1][0]
    left_s = (total - done) * per_step
    return (f"{run}: step {done}/{total} ({done/total*100:.1f}%)  "
            f"{per_step:.2f}s/step  eta {left_s/3600:.1f}h  "
            f"params {meta['n_params']:,}")


if __name__ == "__main__":
    runs = sys.argv[1:] or ["v2", "v3"]
    for r in runs:
        print(eta(r))
