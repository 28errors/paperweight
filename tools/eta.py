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
    recent = pts[-40:] if len(pts) > 40 else pts
    # elapsed_s is seconds since THIS process started, so a resumed run resets it
    # to zero mid-log. A negative delta means a restart happened; fall back to a
    # wide window and skip the discontinuity.
    recent = [p for p in recent if p[1] >= 0]
    deltas = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(recent, recent[1:])]
    good = [(ds, dt) for ds, dt in deltas if ds > 0 and dt > 0]
    if not good:
        return f"{run}: cannot estimate rate across a restart"
    per_step = sum(dt for _, dt in good) / sum(ds for ds, _ in good)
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
