"""Held-out loss on lineage-clean documents, measured the same way train.py measures it.

tools/eval_clean.py walks documents one at a time and reports both splits, which is thorough but
slow enough that it was still running after half an hour. This does the narrower job: concatenate
only the validation documents that share no revision lineage with training, then run the same
random-window evaluation train.py uses, so the number is directly comparable to the 2.80 the run
reported and is not flattered by revisions.

    python tools/eval_split.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from model import Config, TinyGPT                 # noqa: E402
from prepare_corpus import body                   # noqa: E402
from prepare_tinystories import EOS, tokenise     # noqa: E402
from train import evaluate                        # noqa: E402

CORPUS = ROOT / "data" / "rfc_corpus"
VAL_EVERY = 50
CTX, BATCH, BATCHES = 256, 64, 40


def val_numbers() -> list[int]:
    """Exactly the split prepare_corpus used: sorted files, drop short ones, every 50th."""
    paths = sorted(p for p in CORPUS.glob("rfc*.txt") if p.name != "rfc-index.txt")
    nums = []
    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
        except OSError:
            continue
        if len(body(raw)) > 1500:
            nums.append(int(p.stem[3:]))
    return [n for i, n in enumerate(nums) if i % VAL_EVERY == 0]


def encode(nums: list[int], stoi: dict, unk: int, eos: int) -> np.ndarray:
    parts = []
    for n in nums:
        f = CORPUS / f"rfc{n}.txt"
        if not f.exists():
            continue
        toks = tokenise(body(f.read_text(encoding="utf-8", errors="replace")))
        if len(toks) < 200:
            continue
        ids = np.fromiter((stoi.get(t, unk) for t in toks), dtype=np.uint16, count=len(toks))
        parts.append(np.append(ids, eos))
    return np.concatenate(parts)


def main() -> None:
    ck = torch.load(ROOT / "train/runs/corpus/model.pt", map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items() if k in Config.__dataclass_fields__})
    model = TinyGPT(cfg)
    model.load_state_dict(ck["state"])
    print(f"checkpoint step {ck['step']}, val_loss {ck['val_loss']:.4f}")

    vocab = json.loads((ROOT / "data" / "corpus" / "vocab.json").read_text(encoding="utf-8"))
    stoi, unk, eos = vocab["stoi"], vocab["stoi"]["<unk>"], vocab["stoi"]["<eos>"]

    lin = json.loads((ROOT / "data" / "lineage.json").read_text(encoding="utf-8"))
    clean = set(lin["clean_docs"])
    nums = val_numbers()
    keep = [n for n in nums if n in clean]
    print(f"validation {len(nums)} documents, lineage-clean {len(keep)}")

    gen = np.random.default_rng(1234)
    for label, group in (("all validation", nums), ("lineage-clean only", keep)):
        arr = encode(group, stoi, unk, eos)
        if len(arr) < CTX * 2:
            print(f"{label}: not enough tokens")
            continue
        ev = evaluate(model, arr, CTX, BATCHES, BATCH, np.random.default_rng(1234))
        print(f"{label:<22} loss {ev['val_loss']:.4f}   ppl {ev['val_ppl']:6.2f}   "
              f"top-1 {100 * ev['val_top1']:.1f}%   {len(arr):,} tokens   "
              f"skipped {ev.get('skipped', 0)}")


if __name__ == "__main__":
    main()
