"""Corpus preparation for Paperweight.

Reads Project Gutenberg plain text, normalises it, builds a character vocabulary,
splits train/val by contiguous offset, and writes token id arrays as .npy.

Everything here is reproducible: run `python train/prepare.py --stats` to reprint
the vocabulary and split sizes that get quoted in STATUS.md.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "tokenized"

# Characters we keep. Kept small on purpose: every extra symbol is another row of
# the embedding table, which is the largest single tensor in a tiny model, and it
# costs Ajacency bytes in the PDF (the weight blob is quantised per row).
KEEP = (
    "abcdefghijklmnopqrstuvwxyz"
    " .,;:'\"!?-()"
)
PAD, BOS, UNK = "<pad>", "<bos>", "<unk>"
SPECIALS = [PAD, BOS, UNK]

# Typographic characters in Gutenberg text -> ASCII equivalents.
TRANSLATE = {
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
    "\u2014": "-", "\u2013": "-", "\u00e9": "e", "\u00e8": "e",
    "\u00e6": "ae", "\u00ff": "y", "\u00fc": "u", "\u00e4": "a",
    "\u00f6": "o", "\u00df": "ss", "\u00a0": " ",
}


def strip_gutenberg(raw: str) -> str:
    start = raw.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    end = raw.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if start != -1:
        # skip to end of the marker line
        raw = raw[raw.find("\n", start) + 1:]
    if end != -1:
        cut = raw.find("*** END OF THE PROJECT GUTENBERG EBOOK")
        if cut != -1:
            raw = raw[:cut]
    return raw


def normalise(raw: str) -> str:
    text = strip_gutenberg(raw)
    for src, dst in TRANSLATE.items():
        text = text.replace(src, dst)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Gutenberg body uses blank-line paragraph breaks; collapse runs of newlines
    # to a single "\n" that we keep as plain space-separated prose.
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = text.lower()
    # Drop anything outside the kept alphabet (digits, stray unicode, markup).
    allowed = set(KEEP)
    text = "".join(ch if ch in allowed else " " for ch in text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def build_vocab() -> dict:
    tokens = SPECIALS + list(KEEP)
    return {"itos": tokens, "stoi": {t: i for i, t in enumerate(tokens)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA / "alice_raw.txt"))
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    text = normalise(Path(args.raw).read_text(encoding="utf-8", errors="replace"))
    vocab = build_vocab()
    stoi = vocab["stoi"]
    ids = np.fromiter(
        (stoi[ch] for ch in text),
        dtype=np.uint16,
        count=len(text),
    )

    n_val = int(len(ids) * args.val_frac)
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]
    np.save(OUT / "train.npy", train_ids)
    np.save(OUT / "val.npy", val_ids)
    (OUT / "vocab.json").write_text(json.dumps(vocab, indent=1), encoding="utf-8")

    chars = sorted(set(text))
    summary = {
        "source": "Project Gutenberg #11, Alice's Adventures in Wonderland",
        "normalised_chars": len(text),
        "vocab_size": len(vocab["itos"]),
        "distinct_chars_used": len(chars),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "vocab": vocab["itos"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "vocab"}, indent=1))
    if args.stats:
        print("vocab:", "".join(summary["vocab"]))


if __name__ == "__main__":
    main()
