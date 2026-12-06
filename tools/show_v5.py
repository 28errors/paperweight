#!/usr/bin/env python3
"""Print every row in v5 metrics, and identify which run wrote each.

Two runs shared this file. If train.py truncates on a fresh start (start_step 0) then
only the relaunch is present and the old rows are gone, which is fine. If it appends,
the old rows survive with the same step numbers but a different lr, and the eval curve
is unusable until they are removed.

The lr is the fingerprint: warmup 120 means lr(25) = 0.003*25/120 = 6.25e-4, while
warmup 1000 means lr(25) = 7.5e-5. So the first row identifies the run unambiguously.
"""
from __future__ import annotations

import json
from pathlib import Path

P = Path("/mnt/c/Users/onfoe/paperweight/train/runs/v5/metrics.jsonl")
rows = [json.loads(l) for l in P.read_text(encoding="utf-8").splitlines() if l.strip()]

print(f"{'step':>6} {'kind':<6} {'lr':>12} {'loss':>9} {'elapsed':>9}  run")
print("-" * 70)
for r in rows:
    lr = r.get("lr")
    lrs = f"{lr:.6g}" if lr is not None else "-"
    kind = r.get("kind", "train")
    loss = r.get("train_loss", r.get("val_loss"))
    # warmup 120 -> lr(25) ~ 6.25e-4 ; warmup 1000 -> lr(25) = 7.5e-5
    run = "?"
    if lr is not None and r["step"] <= 120:
        run = "v5-relaunch(warmup120)" if lr > 2e-4 else "OLD(warmup1000)"
    elif lr is not None:
        run = "v5-relaunch"
    print(f"{r['step']:>6} {kind:<6} {lrs:>12} {loss:>9.4f} {r.get('elapsed_s', 0):>9.1f}  {run}")

print()
final = rows[-1]
secs = final["elapsed_s"]
done = final["step"]
total = 1511
rate = secs / done
print(f"progress   {done}/{total} steps ({done/total:.1%})")
print(f"rate       {rate:.2f} s/step")
print(f"eta        {(total-done)*rate/60:.1f} min remaining")
