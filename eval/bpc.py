"""Bits per character for a trained checkpoint, on the same text the teacher check used.

Why this file exists: cross-entropy over a 6,004-word vocabulary and over a 41-character
alphabet are different units, so v5's perplexity cannot be compared with v2's or with a
pretrained model's. Bits per character is tokeniser-independent, which makes it the only
honest way to say whether this model is good.

Fairness: both sides have to score the same characters. So this reads the two validation
books that `eval/teacher_check.py` reads (98, 74), scores whole context windows only, and
counts the characters those windows actually cover.

v5 held out four books (98, 74, 271, 1250), so the four-book loss that train.py reports is
not interchangeable with the number here. Deliberately using the teacher's two-book text
keeps the comparison like-for-like.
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

TEACHER_VAL_BOOKS = ("98", "74")
DATA = ROOT / "data"


def decode(ids: list[int], itos: list[str], is_word: list[int]) -> str:
    """Join tokens the way out/kernel.js does: a space before word tokens, not before punctuation.

    Reimplemented here because prepare_word.py has no decoder; the only shipped decoder is
    the ES5 one in the kernel. This mirrors that rule so the character count reflects the
    text a reader would actually see.
    """
    out: list[str] = []
    for i, idx in enumerate(ids):
        tok = itos[idx] if 0 <= idx < len(itos) else "<unk>"
        if tok in ("<pad>", "<bos>", "<eos>"):
            continue
        if tok == "<unk>":
            tok = "?"  # one character, so the count stays honest
        if i > 0 and is_word[idx]:
            out.append(" ")
        out.append(tok)
    return "".join(out)


def main() -> None:
    ckpt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "train/runs/v5/model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    vocab = json.loads((DATA / "tokenized_word" / "vocab.json").read_text(encoding="utf-8"))
    stoi, itos, is_word = vocab["stoi"], vocab["itos"], vocab["is_word"]
    unk = stoi["<unk>"]

    raw_cfg = ckpt["cfg"]
    cfg = Config(**raw_cfg) if isinstance(raw_cfg, dict) else raw_cfg
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()

    text = "\n".join(
        normalise((DATA / f"pg{book}.txt").read_text(encoding="utf-8", errors="replace"))
        for book in TEACHER_VAL_BOOKS
    )
    tokens = tokenise(text)
    ids = np.fromiter((stoi.get(t, unk) for t in tokens), dtype=np.int64, count=len(tokens))

    ctx = cfg.ctx
    n_windows = (len(ids) - 1) // ctx
    ids = ids[: n_windows * ctx + 1]

    total_nll = 0.0
    scored = 0
    with torch.no_grad():
        for w in range(n_windows):
            window = torch.from_numpy(ids[w * ctx:(w + 1) * ctx + 1]).long()[None]
            logits = model(window[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), window[:, 1:].reshape(-1)
            )
            total_nll += loss.item() * ctx
            scored += ctx

    covered = decode(ids[:scored].tolist(), itos, is_word)
    chars = max(len(covered), 1)
    bpc = (total_nll / math.log(2)) / chars

    result = {
        "checkpoint": ckpt_path.name,
        "params": model.n_params(),
        "val_books": list(TEACHER_VAL_BOOKS),
        "windows": n_windows,
        "tokens_scored": int(scored),
        "chars_covered": int(chars),
        "loss_per_token": round(total_nll / max(scored, 1), 4),
        "bits_per_char": round(bpc, 4),
    }
    print(json.dumps(result, indent=1))
    (ROOT / "eval" / "v5_bpc.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    teachers = ROOT / "eval" / "teacher_check.json"
    if teachers.exists():
        print("\nsame books, same unit:")
        for row in json.loads(teachers.read_text(encoding="utf-8")):
            print(f"  {row['model']:<22} {row['bits_per_char']:.4f} bpc")
        print(f"  {'v5 (this model)':<22} {bpc:.4f} bpc   {result['params']:,} params")


if __name__ == "__main__":
    main()
