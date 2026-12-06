#!/usr/bin/env python3
"""Is more data actually the efficient way to better prose?

The previous recommendation was "crawl ~1,000 books". That is a big spend and it was chosen
because 6.19M tokens is 3x below Chinchilla. But Chinchilla is about COMPUTE-optimal
training, not about making a small model write well. Those are different questions and the
recommendation conflated them.

What is actually on the table, and what each one costs in wall clock:

  1. train from scratch, no change        baseline, already have the number
  2. retrain with dropout / weight decay  regularise instead of adding data
  3. bigger batch, fewer steps            same tokens, less gradient noise
  4. two books held out but 4 books val   closer validation, cheap
  5. more data, same size model           expensive, needs a crawl
  6. sub-512 context                      512 ctx at 4x attention cost, but more signal
  7. ensemble / two smaller models        doubles inference, no
  8. BEAM: teach the model to copy        the actual RAG fix, see notes

This script only measures what can be measured cheaply from what is on disk: how the loss
breaks down over levels of context, and how much of the remaining error is "the model has
never seen this word in this position" versus "this sentence needs more context to predict".

It also checks the cheapest possible question: was v5 actually undertrained? If the val curve
was still falling at 4 epochs, more epochs on the SAME data is free compared to a crawl.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.model import Config, TinyGPT  # noqa: E402
from train.prepare_word import normalise, tokenise  # noqa: E402

BOOKS = ("98", "74")
DATA = ROOT / "data"


def main() -> None:
    # ---- 1. was it still improving? read the recorded eval curve ----
    rows = [
        json.loads(line)
        for line in (ROOT / "train" / "runs" / "v5" / "metrics.jsonl").read_text().splitlines()
        if '"eval"' in line
    ]
    print("=== was v5 undertrained?")
    print(f"{'step':>6} {'val_loss':>9} {'delta':>8}")
    prev = None
    for r in rows:
        v = r["val_loss"]
        d = "" if prev is None else f"{v - prev:+.4f}"
        print(f"{r['step']:>6} {v:>9.4f} {d:>8}")
        prev = v
    last3 = [r["val_loss"] for r in rows[-3:]]
    trend = last3[-1] - last3[0]
    print(f"\nlast three evals changed {trend:+.4f} "
          f"({'still falling - undertrained' if trend < -0.001 else 'flat or rising - converged'})")

    # ---- 2. how much error needs more than the current context? ----
    ckpt = torch.load(ROOT / "train/runs/v5/model.pt", map_location="cpu", weights_only=False)
    raw = ckpt["cfg"]
    cfg = Config(**raw) if isinstance(raw, dict) else raw
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()

    vocab = json.loads((DATA / "tokenized_word" / "vocab.json").read_text(encoding="utf-8"))
    stoi, is_word = vocab["stoi"], vocab["is_word"]
    unk = stoi["<unk>"]

    text = "\n".join(
        normalise((DATA / f"pg{b}.txt").read_text(encoding="utf-8", errors="replace"))
        for b in BOOKS
    )
    ids = np.fromiter((stoi.get(t, unk) for t in tokenise(text)), dtype=np.int64,
                      count=len(tokenise(text)))

    ctx = cfg.ctx
    n_win = (len(ids) - 1) // ctx
    ids = ids[: n_win * ctx + 1]

    # Positional loss: if late positions are much better than early ones, context helps and
    # a longer window would keep helping. If it plateaus, more context buys nothing.
    pos_loss = np.zeros(ctx)
    pos_cnt = np.zeros(ctx)
    with torch.no_grad():
        for w in range(0, n_win, 4):   # every 4th window is enough for a shape
            win = torch.from_numpy(ids[w * ctx:(w + 1) * ctx + 1]).long()[None]
            logits = model(win[:, :-1])
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), win[:, 1:].reshape(-1),
                reduction="none",
            ).numpy()
            pos_loss += losses
            pos_cnt += 1

    per_pos = pos_loss / np.maximum(pos_cnt, 1)
    print("\n=== does more context help? loss by position in the window")
    for start in (0, 32, 64, 128, 192, 224):
        seg = per_pos[start:min(start + 32, ctx)]
        print(f"  tokens {start:>3}-{min(start + 32, ctx) - 1:>3}  mean loss {seg.mean():.4f}")

    early = float(per_pos[:32].mean())
    late = float(per_pos[-32:].mean())
    print(f"\n  first 32 positions {early:.4f} vs last 32 {late:.4f} "
          f"({100 * (early - late) / early:.0f}% better with context)")
    if early - late < 0.05:
        print("  -> context is already close to its useful limit at 256")
    else:
        print("  -> context still helps; a longer window would keep buying accuracy")

    out = ROOT / "eval" / "efficiency_check.json"
    out.write_text(json.dumps({
        "val_trend_last3": round(trend, 4),
        "undertrained": bool(trend < -0.001),
        "loss_first32": round(early, 4),
        "loss_last32": round(late, 4),
        "context_gain": round(early - late, 4),
    }, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
