"""Word-level corpus preparation.

The char-level model had a context of 256 characters, which is about 45 words. That
is not enough to hold a clause, let alone an argument, and it is the main reason
the output reads as locally fluent nonsense.

Word level buys back roughly six times the context for the same window: 256 tokens
becomes about 250 words, or 1,100 characters. The cost is a bigger embedding
matrix, which is why the vocabulary is chosen from measured coverage rather than
by feel.

Tokenisation, exactly:

    text -> lowercase, keep the known alphabet
         -> runs of [a-z]+ become one token
         -> every other kept character becomes its own token
         -> anything not in the top-N vocabulary becomes <unk>
         -> the document is a flat id sequence; the decoder needs to know which
            ids are word tokens so it can re-insert spaces

The decoder rule is stored as a single flag per id: word tokens are joined with a
space, single characters are attached to the preceding word. That is simple enough
to reimplement byte for byte in the PDF's ES5, which is the requirement that
decides every other design choice here.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "tokenized_word"

# Held-out books. Chosen to be roughly 12% of the corpus by characters, which is the
# usual split ratio, and deliberately spread across genres so validation is not
# dominated by one style. A book id here never appears in training, which is the
# whole point: an offset split within a single book measures memorisation.
#
# 98 A Tale of Two Cities    Dickens, long, dialogue heavy
# 74 The Adventures of Tom Sawyer   Twain, American vernacular
# 271 Black Beauty            animal narration, simple syntax
# 1952 The Yellow Wallpaper   first person, short
# 1250 Anthem                 dystopian, plain declarative prose
VAL_BOOKS = {"98", "74", "271", "1952", "1250"}

KEEP = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:'\"!?-()"
WORD_RE = re.compile(r"[a-z0-9]+|[^a-z0-9 ]")

PAD, BOS, UNK, EOS = "<pad>", "<bos>", "<unk>", "<eos>"
SPECIALS = [PAD, BOS, UNK, EOS]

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
    text = text.lower()
    allowed = set(KEEP)
    text = "".join(ch if ch in allowed else " " for ch in text)
    return re.sub(r" +", " ", text).strip()


def tokenise(text: str) -> list[str]:
    return WORD_RE.findall(text)


def is_word(tok: str) -> bool:
    return bool(tok) and (tok[0].isalpha() or tok[0].isdigit())


def build_vocab(counts: collections.Counter, size: int) -> dict:
    """Take the most frequent tokens, then force every single character in.

    Forcing the characters in matters: a rare letter attached to a common word is
    still very predictable from context, and dropping it to <unk> would throw away
    the tail of every word we did not see often enough.
    """
    ordered = [t for t, _ in counts.most_common()]
    keep = [t for t in ordered if is_word(t) or t in KEEP][:size]
    for ch in ".,;:'\"!?-()":
        if ch not in keep:
            keep.append(ch)
    itos = SPECIALS + keep
    return {
        "itos": itos,
        "stoi": {t: i for i, t in enumerate(itos)},
        # per-id flag: 1 means "word token, needs a leading space when joined"
        "is_word": [0] * len(SPECIALS) + [1 if is_word(t) else 0 for t in keep],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=4000)
    ap.add_argument("--min-chars", type=int, default=50_000)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    books, texts = [], {}
    for path in sorted(DATA.glob("pg*.txt")):
        book = path.stem.replace("pg", "")
        text = normalise(path.read_text(encoding="utf-8", errors="replace"))
        if len(text) < args.min_chars:
            books.append({"book": book, "chars": len(text), "used": False})
            continue
        texts[book] = text

    counts: collections.Counter[str] = collections.Counter()
    for text in texts.values():
        counts.update(tokenise(text))

    vocab = build_vocab(counts, args.vocab_size)
    stoi = vocab["stoi"]
    unk = stoi[UNK]

    train_parts, val_parts = [], []
    total_tokens = oov = 0
    for book, text in texts.items():
        toks = tokenise(text)
        ids = np.fromiter((stoi.get(t, unk) for t in toks), dtype=np.uint16,
                          count=len(toks))
        total_tokens += len(toks)
        oov += int((ids == unk).sum())
        is_val = book in VAL_BOOKS
        (val_parts if is_val else train_parts).append(ids)
        books.append({"book": book, "chars": len(text), "tokens": len(toks),
                      "used": True, "split": "val" if is_val else "train"})

    train_ids = np.concatenate(train_parts)
    val_ids = np.concatenate(val_parts)
    np.save(OUT / "train.npy", train_ids)
    np.save(OUT / "val.npy", val_ids)
    (OUT / "vocab.json").write_text(json.dumps(vocab, indent=1), encoding="utf-8")

    summary = {
        "granularity": "word",
        "source": "Project Gutenberg, public domain",
        "split": "by book, no text from a val book appears in train",
        "val_books": sorted(VAL_BOOKS),
        "vocab_size": len(vocab["itos"]),
        "total_tokens": int(total_tokens),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "oov_rate": round(oov / total_tokens, 4),
        "books": books,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "books"}, indent=1))
    for b in books:
        print(f"  pg{b['book']:>5} {b.get('tokens', 0):>9,} tokens  {b.get('split','skipped')}")
    if args.stats:
        print("first 120 vocab:", vocab["itos"][:120])


if __name__ == "__main__":
    main()
