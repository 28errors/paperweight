"""Corpus preparation for paperweight.

Reads Project Gutenberg plain text, normalises it, builds a character vocabulary,
and splits train/val BY BOOK rather than by contiguous offset.

That distinction matters and the first version got it wrong. An offset split puts
the last 10% of one book into validation: same book, same characters, same style,
often within a chapter of training text. It reports a good number and proves
nothing. Splitting by book means validation is prose the model has never seen, so a
gap there is real overfitting rather than an artefact.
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

# Books held out entirely. Small ones, and different in kind from the rest so the
# holdout is not just another long novel of the same era.
VAL_BOOKS = {"98", "74"}

# Characters we keep. Kept small on purpose: every extra symbol is another row of
# the embedding table, which is the largest single tensor in a tiny model, and it
# costs bytes in the PDF (the weight blob is quantised per row).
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
    if start == -1:
        start = raw.find("*** START OF THE PROJECT GUTEBERG EBOOK")
    if start != -1:
        nl = raw.find("\n", start)
        raw = raw[nl + 1:] if nl != -1 else raw
    for marker in ("*** END OF THE PROJECT GUTENBERG EBOOK",
                   "*** END OF THE PROJECT GUTEBERG EBOOK",
                   "End of the Project Gutenberg"):
        end = raw.find(marker)
        if end != -1:
            raw = raw[:end]
            break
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
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--min-chars", type=int, default=50_000,
                    help="skip books that normalise to less than this")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    vocab = build_vocab()
    stoi = vocab["stoi"]

    books, train_parts, val_parts = [], [], []
    for path in sorted(DATA.glob("pg*.txt")):
        book = path.stem.replace("pg", "")
        text = normalise(path.read_text(encoding="utf-8", errors="replace"))
        if len(text) < args.min_chars:
            books.append({"book": book, "chars": len(text), "used": False})
            continue
        ids = np.fromiter((stoi[ch] for ch in text), dtype=np.uint16, count=len(text))
        is_val = book in VAL_BOOKS
        (val_parts if is_val else train_parts).append(ids)
        books.append({"book": book, "chars": len(text), "used": True,
                      "split": "val" if is_val else "train"})

    if not val_parts:
        raise SystemExit("no validation books found; check VAL_BOOKS against data/pg*.txt")
    if not train_parts:
        raise SystemExit("no training books found")

    train_ids = np.concatenate(train_parts)
    val_ids = np.concatenate(val_parts)
    np.save(OUT / "train.npy", train_ids)
    np.save(OUT / "val.npy", val_ids)
    (OUT / "vocab.json").write_text(json.dumps(vocab, indent=1), encoding="utf-8")

    summary = {
        "source": "Project Gutenberg, public domain",
        "split": "by book, no text from a val book appears in train",
        "val_books": sorted(VAL_BOOKS),
        "books": books,
        "normalised_chars": int(len(train_ids) + len(val_ids)),
        "vocab_size": len(vocab["itos"]),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "val_frac": round(len(val_ids) / (len(train_ids) + len(val_ids)), 4),
        "vocab": vocab["itos"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("vocab", "books")},
                     indent=1))
    for b in books:
        print(f"  pg{b['book']:>5} {b['chars']:>9,} {b.get('split', 'skipped')}")
    if args.stats:
        print("vocab:", "".join(summary["vocab"]))


if __name__ == "__main__":
    main()
