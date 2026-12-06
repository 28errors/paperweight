#!/usr/bin/env python3
"""Did added depth fix the flat-context problem, or just add parameters?

The depth ablation showed depth6 (1.27M params) beats depth3 (936K) by 0.073 nats on
validation. That is a real gain, but it does not prove the hypothesis. The hypothesis was
specific: the model was not routing information ACROSS the context window, and depth is what
would fix that. If depth only improved the loss without changing the position curve, then it
bought capacity, not context use, and the explanation I wrote down is wrong.

So this measures loss by position for both checkpoints on the same text. The signature of
real context use is that late positions are much cheaper than early ones, and that the gap
is BIGGER for the deeper model. A flat curve at both depths means neither model reads its
context and the improvement came from somewhere else.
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


def load(run: str):
    ck = torch.load(ROOT / "train/runs" / run / "model.pt", map_location="cpu",
                    weights_only=False)
    raw = ck["cfg"]
    cfg = Config(**raw) if isinstance(raw, dict) else raw
    m = TinyGPT(cfg)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, cfg


def position_loss(model, cfg, ids: np.ndarray, stride: int = 4) -> np.ndarray:
    ctx = cfg.ctx
    n_win = (len(ids) - 1) // ctx
    acc = np.zeros(ctx)
    cnt = 0
    with torch.no_grad():
        for w in range(0, n_win, stride):
            win = torch.from_numpy(ids[w * ctx:(w + 1) * ctx + 1]).long()[None]
            logits = model(win[:, :-1])
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), win[:, 1:].reshape(-1),
                reduction="none",
            ).numpy()
            acc += losses
            cnt += 1
    return acc / max(cnt, 1)


def main() -> None:
    vocab = json.loads((DATA / "tokenized_word" / "vocab.json").read_text(encoding="utf-8"))
    stoi = vocab["stoi"]
    unk = stoi["<unk>"]

    text = "\n".join(
        normalise((DATA / f"pg{b}.txt").read_text(encoding="utf-8", errors="replace"))
        for b in BOOKS
    )
    toks = tokenise(text)
    ids = np.fromiter((stoi.get(t, unk) for t in toks), dtype=np.int64, count=len(toks))

    results = {}
    for run in ("depth3", "depth6"):
        model, cfg = load(run)
        per = position_loss(model, cfg, ids)
        early = float(per[:32].mean())
        late = float(per[-32:].mean())
        overall = float(per.mean())
        results[run] = {"params": model.n_params(), "early": early, "late": late,
                        "drop": early - late, "overall": overall,
                        "per_pos": [round(float(v), 4) for v in per]}
        print(f"{run}: {model.n_params():,} params  "
              f"loss {overall:.4f}  early {early:.4f}  late {late:.4f}  "
              f"drop {early - late:+.4f}")

    print("\nsegments of the window:")
    print(f"{'positions':<12} {'depth3':>9} {'depth6':>9}")
    print("-" * 34)
    a, b = results["depth3"]["per_pos"], results["depth6"]["per_pos"]
    for s in (0, 32, 64, 128, 192, 224):
        e = min(s + 32, 256)
        print(f"{s:>3}-{e-1:<8} {np.mean(a[s:e]):>9.4f} {np.mean(b[s:e]):>9.4f}")

    d3 = results["depth3"]["drop"]
    d6 = results["depth6"]["drop"]
    print(f"\ncontext gain (early minus late):")
    print(f"  depth3  {d3:+.4f}")
    print(f"  depth6  {d6:+.4f}")

    print("\nverdict:")
    if d6 <= d3 + 0.02:
        print("  Depth improved overall loss but did NOT increase context use.")
        print("  The flat-context explanation is wrong; depth bought capacity, not routing.")
    else:
        print("  Depth increased context use: the deeper model benefits more from position.")
        print("  The flat-context explanation is supported.")

    (ROOT / "eval" / "depth_ablation.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8")
    print("\nwrote eval/depth_ablation.json")


if __name__ == "__main__":
    main()
