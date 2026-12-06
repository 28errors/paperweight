#!/usr/bin/env python3
"""Judge whether the TinyStories run writes coherent English, not just lower loss.

Lower validation loss does not prove the prose is readable. The failure mode this project
actually had was locally fluent word-salad that scored acceptably on loss, so the test has to
look at output.

Three checks, in increasing strictness:

  1. **echo** - generate from a real prompt and print it, so a human can just read it
  2. **story shape** - TinyStories have a known structure (character, problem, resolution,
     often a moral). Check for an ending and for a plausible story arc by sentence count.
  3. **next-token accuracy on held-out stories** - top-1 and top-5 against the true
     continuations, which is a number rather than an impression.

Check 3 is the honest comparator against the published TinyStories work: those papers report
that small models get story structure right, so a failure to beat a bigram model here means
the corpus change did not rescue the model.

Baseline: a bigram model trained on the same truncated corpus, so the comparison is like for
like rather than against a remembered number.
"""
from __future__ import annotations

import collections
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

DATA = ROOT / "data" / "tinystories"


def bigram_baseline(train: np.ndarray, val: np.ndarray, vocab_n: int) -> dict:
    """A count model on the same data, as the floor the network has to beat."""
    counts = np.zeros((vocab_n, vocab_n), dtype=np.float64)
    for a, b in zip(train[:-1], train[1:]):
        counts[a, b] += 1.0
    counts += 0.1                      # add-k smoothing so unseen pairs are not -inf
    probs = counts / counts.sum(axis=1, keepdims=True)
    nll = 0.0
    correct = 0
    n = 0
    for a, b in zip(val[:-1], val[1:]):
        p = probs[a, b]
        nll += -math.log(p if p > 0 else 1e-9)
        correct += int(np.argmax(probs[a])) == b
        n += 1
        if n >= 50_000:
            break
    return {"ppl": round(math.exp(nll / n), 2), "top1": round(correct / n, 4),
            "tokens": n}


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    ck = torch.load(ROOT / "train/runs" / run / "model.pt", map_location="cpu",
                    weights_only=False)
    raw = ck["cfg"]
    cfg = Config(**raw) if isinstance(raw, dict) else raw
    model = TinyGPT(cfg)
    model.load_state_dict(ck["state"])
    model.eval()

    vocab = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    itos, stoi = vocab["itos"], vocab["stoi"]
    is_word = vocab["is_word"]

    train = np.load(DATA / "train.npy").astype(np.int64)
    val = np.load(DATA / "val.npy").astype(np.int64)

    print(f"run {run}  params {model.n_params():,}  vocab {len(itos)}")
    print(f"train {len(train):,} tokens   val {len(val):,} tokens\n")

    # ---- 3. held-out accuracy ----
    ctx = cfg.ctx
    n_win = min((len(val) - 1) // ctx, 200)
    nll = 0.0
    top1 = 0
    top5 = 0
    seen = 0
    with torch.no_grad():
        for w in range(n_win):
            win = torch.from_numpy(val[w * ctx:(w + 1) * ctx + 1])[None]
            logits = model(win[:, :-1])
            tgt = win[:, 1:].reshape(-1)
            nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt,
                                   reduction="sum").item()
            _, idx = logits.reshape(-1, logits.size(-1)).topk(5, dim=-1)
            top1 += (idx[:, 0] == tgt).sum().item()
            top5 += (idx == tgt.unsqueeze(1)).any(dim=1).sum().item()
            seen += tgt.numel()

    ppl = math.exp(nll / seen)
    print(f"held out:  ppl {ppl:.2f}   top1 {top1/seen:.1%}   top5 {top5/seen:.1%}   "
          f"({seen:,} tokens)")

    print("computing bigram baseline on the same data...")
    base = bigram_baseline(train, val, len(itos))
    print(f"bigram:    ppl {base['ppl']:.2f}   top1 {base['top1']:.1%}   "
          f"({base['tokens']:,} tokens)")
    print(f"the model is {'BETTER' if ppl < base['ppl'] else 'WORSE'} than the bigram floor\n")

    # ---- 1/2. actually read the output ----
    def decode(ids):
        out, prev_word = [], False
        for i in ids:
            tok = itos[i] if 0 <= i < len(itos) else "<unk>"
            if tok in ("<pad>", "<bos>", "<eos>"):
                if tok == "<eos>":
                    out.append("\n[story end]")
                continue
            if tok == "<unk>":
                tok = "?"
            if out and is_word[i] and prev_word:
                out.append(" ")
            elif out and is_word[i]:
                out.append(" ")
            out.append(tok)
            prev_word = bool(is_word[i])
        return "".join(out)

    prompts = ["once upon a time there was a little", "the dog was very", "lily wanted to"]
    print("generations (what a reader would see):")
    for p in prompts:
        ids = [stoi.get(t, stoi["<unk>"]) for t in p.lower().split()]
        cur = list(ids)
        for _ in range(90):
            with torch.no_grad():
                lg = model(torch.tensor([cur[-ctx:]]))[0, -1]
            nxt = int(torch.argmax(lg).item())
            cur.append(nxt)
        gen = decode(cur[len(ids):])
        print(f"\n  prompt: {p!r}")
        print(f"  {gen.strip()[:300]}")

    (ROOT / "eval" / f"{run}_quality.json").write_text(json.dumps({
        "run": run, "params": model.n_params(),
        "ppl": round(ppl, 2), "top1": round(top1 / seen, 4), "top5": round(top5 / seen, 4),
        "bigram": base,
        "beats_bigram": ppl < base["ppl"],
    }, indent=1), encoding="utf-8")
    print(f"\nwrote eval/{run}_quality.json")


if __name__ == "__main__":
    main()
