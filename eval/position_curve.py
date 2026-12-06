#!/usr/bin/env python3
"""Position curve for the FULLY TRAINED v5 checkpoint.

The depth ablation models were trained 800 steps, which is barely started (v5 needed 1,400
to reach its best). Both showed a flat position curve, but an undertrained model has not had
the chance to learn context use, so that flatness may be an artifact of the short run rather
than a property of the architecture.

v5 is the finished run: 1,511 steps, 24.8M tokens seen, best val 4.4103. If its position
curve is also flat, then context use is genuinely absent at this size and the honest claim is
n-gram-ish completion. If its curve slopes properly, the earlier flatness was undertraining
and the depth conclusion needs re-reading.

This is the decisive comparison because it holds the architecture fixed at the shipped model
and changes only how long it trained.
"""
from __future__ import annotations

import json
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
    return m, cfg, ck


def position_loss(model, cfg, ids, stride=3):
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

    rows = {}
    for run in ("depth3", "depth6", "v5"):
        try:
            model, cfg, ck = load(run)
        except FileNotFoundError:
            print(f"{run}: no checkpoint, skipped")
            continue
        per = position_loss(model, cfg, ids)
        rows[run] = {
            "params": model.n_params(),
            "step": ck.get("step"),
            "overall": round(float(per.mean()), 4),
            "early": round(float(per[:32].mean()), 4),
            "late": round(float(per[-32:].mean()), 4),
            "drop": round(float(per[:32].mean() - per[-32:].mean()), 4),
            "per_pos": [round(float(v), 4) for v in per],
        }
        r = rows[run]
        print(f"{run:<8} params {r['params']:>9,}  step {str(r['step']):>5}  "
              f"loss {r['overall']:.4f}  early {r['early']:.4f}  "
              f"late {r['late']:.4f}  drop {r['drop']:+.4f}")

    print("\nloss by segment of the 256-token window:")
    keys = [k for k in ("depth3", "depth6", "v5") if k in rows]
    print(f"{'positions':<12}" + "".join(f"{k:>10}" for k in keys))
    print("-" * (12 + 10 * len(keys)))
    for s in (0, 32, 64, 96, 128, 160, 192, 224):
        e = min(s + 32, 256)
        line = f"{s:>3}-{e-1:<8}"
        for k in keys:
            seg = rows[k]["per_pos"][s:e]
            line += f"{np.mean(seg):>10.4f}"
        print(line)

    print("\ninterpretation:")
    if "v5" in rows:
        d = rows["v5"]["drop"]
        if d < 0.05:
            print(f"  v5 trained 1,511 steps and still gains only {d:+.4f} from context.")
            print("  Context use is genuinely absent at this size, not an undertraining")
            print("  artifact. The honest claim is n-gram-ish completion with positional bias.")
        else:
            print(f"  v5 gains {d:+.4f}, so the earlier flat curves were undertraining.")
            print("  Context use does emerge with a full run.")

    (ROOT / "eval" / "position_curve.json").write_text(json.dumps(rows, indent=1),
                                                       encoding="utf-8")
    print("\nwrote eval/position_curve.json")


if __name__ == "__main__":
    main()
