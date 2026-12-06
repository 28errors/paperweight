"""Prepare a TinyStories corpus for the same model that failed on Victorian novels.

Why this corpus: the hypothesis under test is that the prose was bad because 41 heterogeneous
novels from Beowulf to Ulysses give a 936K model no single distribution to learn. TinyStories
is the published counter-example. Its paper showed 1M to 10M parameter models writing coherent
English on deliberately simple, uniform stories with a small vocabulary. This model is in that
range, so if the hypothesis is right the same architecture should write coherently here.

Design choices, and why each differs from the Gutenberg pipeline:

  * Vocabulary is deliberately small (2,000 words). TinyStories was built with a narrow
    vocabulary on purpose; a bigger one reintroduces the long tail that makes rare words
    unpredictable.
  * Split by story, not by offset. Same rule as before: an offset split inside one document
    measures memorisation.
  * Stories are short, so the 256-token window covers whole stories rather than fragments.
    That is the structural reason coherence is plausible here and not there.

Output goes to data/tinystories/ so the existing corpus and the shipped PDF are untouched.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "tinystories"

# Same character set the kernel already decodes, so no kernel change is needed.
KEEP = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:'\"!?-()"
WORD_RE = re.compile(r"[a-z0-9]+|[^a-z0-9 ]")

PAD, BOS, UNK, EOS = "<pad>", "<bos>", "<unk>", "<eos>"
SPECIALS = [PAD, BOS, UNK, EOS]


def normalise(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"[^A-Za-z0-9 \n.,;:'\"!?()-]", "", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def tokenise(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def is_word(tok: str) -> bool:
    return tok.isalnum()


def build_vocab(counts: collections.Counter, size: int) -> dict:
    ordered = [t for t, _ in counts.most_common()]
    keep = [t for t in ordered if is_word(t) or t in KEEP][:size]
    itos = SPECIALS + keep
    return {
        "itos": itos,
        "stoi": {t: i for i, t in enumerate(itos)},
        "is_word": [0] * len(SPECIALS) + [1 if is_word(t) else 0 for t in keep],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stories", type=int, default=200_000,
                    help="cap on stories loaded; the full set is ~2M")
    ap.add_argument("--vocab-size", type=int, default=2000)
    ap.add_argument("--val-frac", type=float, default=0.05)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    print(f"loading roneneldan/TinyStories, first {args.max_stories:,} train stories")
    ds = load_dataset("roneneldan/TinyStories", split="train",
                      streaming=True, trust_remote_code=False)

    texts: list[str] = []
    for i, row in enumerate(ds):
        if i >= args.max_stories:
            break
        t = normalise(row["text"])
        if len(t) > 40:
            texts.append(t)
        if (i + 1) % 50_000 == 0:
            print(f"  loaded {i + 1:,}")

    print(f"kept {len(texts):,} stories")

    # Split by story BEFORE building the vocabulary would leak, so the vocabulary is built
    # from the training split only.
    n_val = max(1, int(len(texts) * args.val_frac))
    val_texts, train_texts = texts[:n_val], texts[n_val:]

    counts: collections.Counter[str] = collections.Counter()
    for t in train_texts:
        counts.update(tokenise(t))

    vocab = build_vocab(counts, args.vocab_size)
    stoi, unk = vocab["stoi"], vocab["stoi"][UNK]

    def encode(texts_in):
        ids: list[int] = []
        oov = 0
        total = 0
        for t in texts_in:
            toks = tokenise(t)
            for tok in toks:
                i = stoi.get(tok)
                if i is None:
                    ids.append(unk)
                    oov += 1
                else:
                    ids.append(i)
                total += 1
            ids.append(stoi[EOS])   # explicit story boundary
        arr = np.array(ids, dtype=np.uint16)
        return arr, oov, total

    train_ids, tr_oov, tr_total = encode(train_texts)
    val_ids, va_oov, va_total = encode(val_texts)

    np.save(OUT / "train.npy", train_ids)
    np.save(OUT / "val.npy", val_ids)
    (OUT / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    summary = {
        "source": "roneneldan/TinyStories",
        "stories_train": len(train_texts),
        "stories_val": len(val_texts),
        "vocab_size": len(vocab["itos"]),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "train_oov_rate": round(tr_oov / max(tr_total, 1), 4),
        "val_oov_rate": round(va_oov / max(va_total, 1), 4),
        "avg_chars_per_story": round(
            sum(len(t) for t in texts) / max(len(texts), 1), 1),
        "split": "by story, no story appears in both",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))

    print("\nfirst training story, tokenised head:")
    print(" ", " ".join(train_texts[0].split())[:200])
    print(f"\nwrote {OUT}/train.npy {train_ids.nbytes/1e6:.1f} MB, "
          f"val.npy {val_ids.nbytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
