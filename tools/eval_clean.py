"""Evaluate a checkpoint on validation documents that are not revisions of training documents.

The normal validation number is optimistic, and this script exists to say by how much. RFCs
carry Obsoletes: and Updates: headers, so when the split is by filename one document can be a
revision of another and the same sentences end up on both sides. tools/rfc_lineage.py reports
that 41 percent of the validation documents are in a documented revision relationship with a
training document.

So there are two numbers worth reporting, and this prints both:

  all validation documents      what train.py prints, comparable to any other run
  lineage-clean documents only  the one that measures reading rather than remembering

Run: python tools/eval_clean.py --ckpt train/runs/corpus/model.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from prepare_corpus import body                       # noqa: E402
from prepare_tinystories import EOS, tokenise         # noqa: E402

CORPUS = ROOT / "data" / "rfc_corpus"
VAL_EVERY = 50


def val_documents() -> list[int]:
    """The same split prepare_corpus used: sorted files, drop short ones, every 50th."""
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


def encode(num: int, stoi: dict, unk: int, eos: int) -> np.ndarray | None:
    f = CORPUS / f"rfc{num}.txt"
    if not f.exists():
        return None
    text = body(f.read_text(encoding="utf-8", errors="replace"))
    toks = tokenise(text)
    if len(toks) < 200:
        return None
    ids = np.fromiter((stoi.get(t, unk) for t in toks), dtype=np.uint16, count=len(toks))
    return np.append(ids, eos)


def loss_on(model, ids: np.ndarray, ctx: int, batch: int = 32) -> tuple[float, float]:
    """Mean cross entropy and top-1, over windows that start at every ctx stride."""
    n = (len(ids) - 1) // ctx
    if n < 1:
        return float("nan"), float("nan")
    starts = np.arange(n) * ctx
    tot, correct, count = 0.0, 0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, n, batch):
            chunk = starts[i:i + batch]
            x = torch.stack([torch.from_numpy(ids[s:s + ctx].astype(np.int64)) for s in chunk])
            y = torch.stack([torch.from_numpy(ids[s + 1:s + 1 + ctx].astype(np.int64)) for s in chunk])
            logits = model(x)
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                   reduction="sum").item()
            correct += (logits.argmax(-1) == y).sum().item()
            count += y.numel()
    return tot / count, correct / count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="train/runs/corpus/model.pt")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "train"))
    from model import Config, TinyGPT  # noqa: E402

    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items() if k in Config.__dataclass_fields__})
    model = TinyGPT(cfg)
    model.load_state_dict(ck["state"])
    print(f"checkpoint {args.ckpt}: step {ck['step']}, recorded val_loss {ck['val_loss']:.4f}")

    vocab = json.loads((ROOT / "data" / "corpus" / "vocab.json").read_text(encoding="utf-8"))
    stoi, unk, eos = vocab["stoi"], vocab["stoi"]["<unk>"], vocab["stoi"]["<eos>"]

    nums = val_documents()
    if args.limit:
        nums = nums[: args.limit]

    clean = set()
    lin = ROOT / "data" / "lineage.json"
    if lin.exists():
        clean = set(json.loads(lin.read_text(encoding="utf-8")).get("clean_docs", []))

    buckets = {"all": [0.0, 0.0, 0], "clean": [0.0, 0.0, 0]}
    for num in nums:
        ids = encode(num, stoi, unk, eos)
        if ids is None:
            continue
        loss, top1 = loss_on(model, ids, args.ctx)
        if not math.isfinite(loss):
            continue
        for key in ("all",) + (("clean",) if num in clean else ()):
            b = buckets[key]
            b[0] += loss * len(ids)
            b[1] += top1 * len(ids)
            b[2] += len(ids)

    print()
    for key, label in (("all", "all validation documents"),
                       ("clean", "lineage-clean documents only")):
        tot, cor, n = buckets[key]
        if not n:
            print(f"{label:<34} (no data)")
            continue
        l = tot / n
        print(f"{label:<34} loss {l:.4f}   ppl {math.exp(l):7.2f}   top-1 {100 * cor / n:.1f}%"
              f"   {n:,} tokens")


if __name__ == "__main__":
    main()
