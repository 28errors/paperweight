#!/usr/bin/env python3
"""Check train/runs/v5/metrics.jsonl for contamination.

Two runs wrote to this file: the first launch (26,000 steps, warmup 1000) which was
killed at step 75, and the relaunch (1,511 steps, warmup 120). Both start from step 0
and both append, so the file can contain duplicate step numbers and two different
learning-rate schedules interleaved. If it does, every downstream number read from
this file is untrustworthy, so this has to be checked before anything else uses it.

The schedules are distinguishable: warmup 1000 peaks at step 1000, warmup 120 peaks
at step 120, so the same step number carries a different lr in each run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

P = Path("/mnt/c/Users/onfoe/paperweight/train/runs/v5/metrics.jsonl")

rows = []
bad = 0
for line in P.read_text(encoding="utf-8", errors="replace").splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        bad += 1

print(f"total rows      {len(rows)}")
print(f"unparseable     {bad}")

steps = [r["step"] for r in rows if "step" in r]
dupes = {s: n for s, n in Counter(steps).items() if n > 1}
print(f"duplicate steps {len(dupes)}")
if dupes:
    print("  affected steps:", sorted(dupes)[:20])

# A step appearing twice with different lr means two runs, not a rewrite.
by_step = {}
conflicts = []
for r in rows:
    if "step" not in r or "lr" not in r:
        continue
    s = r["step"]
    if s in by_step and abs(by_step[s] - r["lr"]) > 1e-9:
        conflicts.append((s, by_step[s], r["lr"]))
    by_step[s] = r["lr"]
print(f"lr conflicts    {len(conflicts)}")
for c in conflicts[:8]:
    print(f"  step {c[0]}: lr {c[1]:.6g} vs {c[2]:.6g}")

# Monotonic check on the current run only.
if steps:
    print(f"\nstep range      {min(steps)} .. {max(steps)}")
    nonmono = [(a, b) for a, b in zip(steps, steps[1:]) if b < a]
    print(f"non-monotonic   {len(nonmono)}")
    for pair in nonmono[:8]:
        print(f"  {pair[0]} -> {pair[1]}")

print("\nlast 3 rows:")
for r in rows[-3:]:
    print(" ", json.dumps(r))
