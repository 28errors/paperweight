#!/usr/bin/env python3
"""Where is the loss actually coming from?

Before recommending "train bigger" or "add data", find out what the model is failing at.
The suspicion is the tokeniser: 5.7% of validation tokens are <unk>, and <unk> targets are
impossible to predict well because they collapse thousands of distinct words into one id.
If <unk> carries a large share of the loss, the fix is subword tokenisation, not more
parameters.

Two numbers here:
  * loss split by target type (known word vs <unk> vs punctuation)
  * loss with <unk> targets excluded, which is the score a subword tokeniser would be
    measured against instead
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
    ckpt = torch.load(ROOT / "train/runs/v5/model.pt", map_location="cpu", weights_only=False)
    raw = ckpt["cfg"]
    cfg = Config(**raw) if isinstance(raw, dict) else raw
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()

    vocab = json.loads((DATA / "tokenized_word" / "vocab.json").read_text(encoding="utf-8"))
    stoi, itos, is_word = vocab["stoi"], vocab["itos"], vocab["is_word"]
    unk = stoi["<unk>"]

    text = "\n".join(
        normalise((DATA / f"pg{b}.txt").read_text(encoding="utf-8", errors="replace"))
        for b in BOOKS
    )
    tokens = tokenise(text)
    ids = np.fromiter((stoi.get(t, unk) for t in tokens), dtype=np.int64, count=len(tokens))

    ctx = cfg.ctx
    n_win = (len(ids) - 1) // ctx
    ids = ids[: n_win * ctx + 1]

    # Accumulate per-target loss so it can be split by token class afterwards.
    per_target = []
    with torch.no_grad():
        for w in range(n_win):
            win = torch.from_numpy(ids[w * ctx:(w + 1) * ctx + 1]).long()[None]
            logits = model(win[:, :-1])
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                win[:, 1:].reshape(-1),
                reduction="none",
            )
            per_target.append(losses)

    losses = torch.cat(per_target).numpy()
    targets = ids[1: len(losses) + 1]

    is_unk = targets == unk
    is_punct = np.array([not is_word[t] and t != unk for t in targets])
    is_word_tok = np.array([bool(is_word[t]) for t in targets])

    n = len(losses)
    total = float(losses.mean())

    print(f"validation windows   {n_win}")
    print(f"targets              {n:,}")
    print(f"mean loss            {total:.4f} nats/token  (ppl {math.exp(total):.1f})\n")

    print(f"{'class':<14} {'targets':>9} {'share':>7} {'mean loss':>10} {'loss share':>11}")
    print("-" * 56)
    for name, mask in (("known word", is_word_tok & ~is_unk),
                       ("punctuation", is_punct),
                       ("<unk>", is_unk)):
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean = float(losses[mask].mean())
        loss_share = float(losses[mask].sum() / losses.sum())
        print(f"{name:<14} {cnt:>9,} {cnt / n:>6.1%} {mean:>10.4f} {loss_share:>10.1%}")

    known = ~is_unk
    if known.any():
        excl = float(losses[known].mean())
        print(f"\nexcluding <unk> targets: {excl:.4f} nats/token  (ppl {math.exp(excl):.1f})")
        print(f"  <unk> costs {total - excl:+.4f} nats/token overall "
              f"({100 * (total - excl) / total:.1f}% of the loss)")

    # What a subword tokeniser would face: <unk> targets disappear, and words split into
    # smaller units that are individually easier. This only bounds the gain from the unk
    # effect, not the whole benefit.
    print("\ninterpretation:")
    if is_unk.any():
        unk_loss_share = float(losses[is_unk].sum() / losses.sum())
        if unk_loss_share > 0.15:
            print(f"  <unk> is {unk_loss_share:.0%} of the loss from {is_unk.mean():.1%} of "
                  f"tokens. The tokeniser is a bigger problem than the model.")
        else:
            print(f"  <unk> is only {unk_loss_share:.0%} of the loss. Tokenisation is not the "
                  f"main lever.")

    out = ROOT / "eval" / "loss_breakdown.json"
    out.write_text(json.dumps({
        "targets": int(n),
        "mean_loss": round(total, 4),
        "ppl": round(math.exp(total), 2),
        "unk_share_tokens": round(float(is_unk.mean()), 4),
        "unk_share_loss": round(float(losses[is_unk].sum() / losses.sum()), 4) if is_unk.any() else 0,
        "loss_excluding_unk": round(float(losses[known].mean()), 4) if known.any() else None,
    }, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
