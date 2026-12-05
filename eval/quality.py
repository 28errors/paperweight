"""Judge the model on prose it has never seen.

Two things this reports, and only one of them is a number:

  perplexity per held-out book  a model can score well while still writing badly,
                                so this is necessary but not sufficient
  sampled completions           the actual thing a reader judges, printed at the
                                temperature the demo uses, straight from the
                                JavaScript kernel so it is what visitors will see

The per-book split matters. `prepare.py` holds out whole books, so a low average
can hide one book being terrible. Averaging across books is exactly the mistake
that made the first version look better than it was.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from model import Config, TinyGPT  # noqa: E402

TOK = ROOT / "data" / "tokenized"
DATA = ROOT / "data"


def load_books(split: str) -> list[tuple[str, np.ndarray]]:
    """Re-derive per-book token arrays, using the same normalisation as prepare."""
    from prepare import build_vocab, normalise, VAL_BOOKS

    vocab = build_vocab()
    stoi = vocab["stoi"]
    out = []
    for path in sorted(DATA.glob("pg*.txt")):
        book = path.stem.replace("pg", "")
        want = "val" if book in VAL_BOOKS else "train"
        if want != split:
            continue
        text = normalise(path.read_text(encoding="utf-8", errors="replace"))
        if len(text) < 50_000:
            continue
        ids = np.fromiter((stoi[ch] for ch in text), dtype=np.uint16, count=len(text))
        out.append((book, ids))
    return out


@torch.no_grad()
def book_metrics(model: TinyGPT, ids: np.ndarray, ctx: int, max_windows: int = 400) -> dict:
    model.eval()
    nll, correct, total, windows = 0.0, 0, 0, 0
    for s in range(0, len(ids) - ctx - 1, ctx):
        if windows >= max_windows:
            break
        x = torch.from_numpy(ids[s:s + ctx].astype(np.int64))[None]
        y = torch.from_numpy(ids[s + 1:s + 1 + ctx].astype(np.int64))[None]
        logits = model(x)
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.numel()
        windows += 1
    mean = nll / max(total, 1)
    return {"book": None, "windows": windows, "loss": round(mean, 4),
            "ppl": round(math.exp(mean), 3), "top1": round(correct / max(total, 1), 4)}


def js_samples(weights: Path, prompts: list[str], n_new: int, temp: float) -> list[dict]:
    # sample_run.js resolves relative paths against its own directory, so an
    # absolute path is passed rather than a bare filename.
    out = []
    for p in prompts:
        res = subprocess.run(
            ["node", str(ROOT / "out" / "sample_run.js"), str(weights.resolve()), p,
             str(n_new), str(temp)],
            capture_output=True, text=True, timeout=900,
        )
        if res.returncode != 0:
            raise RuntimeError(f"node failed: {res.stderr[:1200]}")
        for line in res.stdout.strip().splitlines():
            m = re.match(r"T=[\d.]+  (.*)$", line)
            if m:
                out.append({"prompt": p, "text": json.loads(m.group(1))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "train" / "runs" / "v2" / "model.pt"))
    ap.add_argument("--weights", default=str(ROOT / "out" / "weights.js"))
    ap.add_argument("--n-new", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--out", default=str(ROOT / "eval" / "quality.json"))
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**state["cfg"])
    model = TinyGPT(cfg)
    model.load_state_dict(state["state"])

    print(f"checkpoint step {state.get('step')}, params {model.n_params():,}, "
          f"d={cfg.d_model} L={cfg.n_layer} ctx={cfg.ctx}\n")

    per_book = []
    for split in ("val", "train"):
        for book, ids in load_books(split):
            m = book_metrics(model, ids, cfg.ctx)
            m["book"] = book
            m["split"] = split
            per_book.append(m)
            print(f"  pg{book:>5} {split:<5} windows={m['windows']:<4} "
                  f"loss={m['loss']:.3f} ppl={m['ppl']:>7.2f} top1={m['top1']:.3f}")

    val = [b for b in per_book if b["split"] == "val"]
    if val:
        print(f"\nheld-out mean ppl {sum(b['ppl'] for b in val)/len(val):.2f} "
              f"over {len(val)} unseen book(s)")

    prompts = ["alice was", "the queen", "she had", "in the", "the white rabbit"]
    samples = js_samples(Path(args.weights), prompts, args.n_new, args.temp)
    print(f"\nsamples from the JS kernel at T={args.temp}:")
    for s in samples:
        print(f"  {s['prompt']!r:16} -> ...{s['text'][:200]}")

    result = {"ckpt": args.ckpt, "step": state.get("step"),
              "params": int(model.n_params()), "per_book": per_book,
              "held_out_mean_ppl": round(sum(b["ppl"] for b in val) / len(val), 3)
              if val else None,
              "samples": samples, "temperature": args.temp}
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
