"""Evaluate a trained checkpoint against a bigram baseline.

The point of the baseline is honesty: a char-level model on tiny data can look
"fine" in isolation. If it cannot beat a bigram count model on held-out
perplexity and top-1, it is not a language model, it is a curiosity.

Outputs eval/report.json and prints a table for STATUS.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from model import Config, TinyGPT  # noqa: E402

TOK = ROOT / "data" / "tokenized"


# --------------------------------------------------------------------- baseline
def bigram_scores(train: np.ndarray, val: np.ndarray, vocab_n: int) -> dict:
    """Add-0.5 interpolated bigram, predicting val[i+1] from val[i]."""
    counts = np.zeros((vocab_n, vocab_n), dtype=np.float64)
    for a, b in zip(train[:-1], train[1:]):
        counts[a, b] += 1.0
    uni = counts.sum(axis=1, keepdims=True)
    probs = (counts + 0.5) / (uni + 0.5 * vocab_n + 1e-9)

    x, y = val[:-1], val[1:]
    nll, correct = 0.0, 0
    for a, b in zip(x, y):
        nll += -math.log(probs[a, b] + 1e-12)
        correct += int(probs[a].argmax() == b)
    mean = nll / len(y)
    return {"val_loss": mean, "val_ppl": math.exp(mean), "val_top1": correct / len(y),
            "params": int(vocab_n * vocab_n)}


# ------------------------------------------------------------------------ model
@torch.no_grad()
def model_scores(ckpt: Path, val: np.ndarray, batch: int = 64) -> dict:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**state["cfg"])
    model = TinyGPT(cfg)
    model.load_state_dict(state["state"])
    model.eval()
    ctx = cfg.ctx
    nll, correct, total, conf = 0.0, 0, 0, Counter()
    starts = range(0, len(val) - ctx - 1, ctx)
    for s in starts:
        x = torch.from_numpy(val[s:s + ctx].astype(np.int64))[None]
        y = torch.from_numpy(val[s + 1:s + 1 + ctx].astype(np.int64))[None]
        logits = model(x)
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               reduction="sum").item()
        pred = logits.argmax(-1)
        correct += (pred == y).sum().item()
        total += y.numel()
        for p, t in zip(pred.reshape(-1).tolist(), y.reshape(-1).tolist()):
            conf[(p, t)] += 1
    mean = nll / total
    return {"val_loss": mean, "val_ppl": math.exp(mean), "val_top1": correct / total,
            "params": model.n_params(), "windows": len(list(starts))}


# ------------------------------------------------------------- generation spot
PROMPTS = [
    "alice was", "the queen", "down the rabbit", "she said",
    "i wonder", "the hatter", "off with her", "there was a",
]


@torch.no_grad()
def generations(ckpt: Path, n_new: int = 40) -> list[dict]:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    stoi = {t: i for i, t in enumerate(vocab)}
    cfg = Config(**state["cfg"])
    model = TinyGPT(cfg)
    model.load_state_dict(state["state"])
    model.eval()
    out = []
    for p in PROMPTS:
        ids = [stoi.get(c, stoi.get("<unk>", 2)) for c in p][-cfg.ctx:]
        for _ in range(n_new):
            logits = model(torch.tensor([ids]))[0, -1]
            nxt = int(logits.argmax())
            ids.append(nxt)
            if ids[-1] == stoi.get("<pad>", 0):
                break
            ids = ids[-cfg.ctx:]
        text = "".join(vocab[i] for i in ids[len(p):] if not vocab[i].startswith("<"))
        out.append({"prompt": p, "completion": text})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "train" / "runs" / "base" / "model.pt"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "report.json"))
    ap.add_argument("--no-generate", action="store_true")
    args = ap.parse_args()

    train_ids = np.load(TOK / "train.npy")
    val_ids = np.load(TOK / "val.npy")
    vocab = json.loads((TOK / "vocab.json").read_text())["itos"]

    bi = bigram_scores(train_ids, val_ids, len(vocab))
    md = model_scores(Path(args.ckpt), val_ids)

    report = {
        "vocab_size": len(vocab),
        "val_tokens": int(len(val_ids)),
        "bigram": {k: round(v, 4) if isinstance(v, float) else v for k, v in bi.items()},
        "model": {k: round(v, 4) if isinstance(v, float) else v for k, v in md.items()},
        "improvement": {
            "ppl_ratio": round(md["val_ppl"] / bi["val_ppl"], 3),
            "top1_delta": round(md["val_top1"] - bi["val_top1"], 4),
        },
    }
    if not args.no_generate:
        report["generations"] = generations(Path(args.ckpt))

    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"{'model':10} {'params':>9} {'val_loss':>9} {'val_ppl':>9} {'val_top1':>9}")
    for name in ("bigram", "model"):
        r = report[name]
        print(f"{name:10} {r['params']:>9,} {r['val_loss']:>9.4f} "
              f"{r['val_ppl']:>9.3f} {r['val_top1']:>9.4f}")
    print(f"\ntop-1 improvement: {report['improvement']['top1_delta']:+.4f}")
    print(f"perplexity ratio:  {report['improvement']['ppl_ratio']:.3f}x")
    if "generations" in report:
        print("\ngenerations:")
        for g in report["generations"]:
            print(f"  {g['prompt']!r:18} -> {g['completion']!r}")


if __name__ == "__main__":
    main()
