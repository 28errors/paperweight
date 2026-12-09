"""Turn a directory of RFC text files into one training corpus.

The single-document pipeline (train/prepare_rfc.py) taught the model one spec and it memorised
it. This generalises that to thousands of documents so the model has to learn the shape of
technical prose instead of reciting a file.

Three decisions that matter, all of them things that quietly ruin an experiment if you get them
wrong:

  * The split is by DOCUMENT. Splitting a token stream at a random offset puts halves of the same
    paragraph on both sides, the validation loss flatters the model, and you ship something that
    only looks like it works.
  * The vocabulary is built from the training documents only, for the same reason.
  * Every document is separated by an EOS token so the model learns where one ends. Without it
    the corpus is one endless sentence and it never learns to stop.

Output goes to data/corpus/ in exactly the shape train.py already expects (train.npy, val.npy,
vocab.json), so nothing downstream changes.

    python train/prepare_corpus.py                        # all documents found
    python train/prepare_corpus.py --max-docs 200 --vocab-size 8000
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from build_index_rfc import strip_furniture                      # noqa: E402
from prepare_tinystories import EOS, SPECIALS, UNK, tokenise      # noqa: E402


def build_vocab(counts: collections.Counter, size: int) -> dict:
    """Top tokens by frequency, of any kind.

    The story pipeline used a fixed character allow-list and dropped everything else, which is
    fine for nursery text and ruinous here: RFC 9110 is a tenth ABNF diagrams, so "=", "/", "[",
    "]" and "*" are among its most frequent tokens. Filtering them out turned 9.9 percent of the
    shipped document into <unk> while looking like a corpus problem.

    The JS tokeniser already emits every non-alphanumeric as its own token, so nothing on the
    browser side needs to change for these to round trip.
    """
    keep = [t for t, _n in counts.most_common() if t.strip() and t not in SPECIALS][:size]
    itos = SPECIALS + keep
    return {
        "itos": itos,
        "stoi": {t: i for i, t in enumerate(itos)},
        "is_word": [0] * len(SPECIALS) + [1 if t.isalnum() else 0 for t in keep],
    }

# Old RFCs open with a masthead that is not prose. One line each per document, so this is
# cosmetic, but it keeps the front of every document from teaching the model to write labels.
MASTHEAD = (
    "network working group", "internet engineering task force", "request for comments:",
    "category:", "obsoletes:", "updates:", "status of this memo", "distribution of this memo",
)


def body(raw: str) -> str:
    """Strip page furniture, collapse whitespace, drop the masthead."""
    text = strip_furniture(raw)
    out = []
    for line in text.split("\n"):
        s = line.strip()
        low = s.lower()
        if any(low.startswith(m) for m in MASTHEAD) and len(s) < 120:
            continue
        out.append(s)
    return " ".join(" ".join(out).split())


def load(paths: list[Path]) -> list[tuple[str, str]]:
    docs = []
    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
        except OSError:
            continue
        t = body(raw)
        if len(t) > 1500:                     # skip errata stubs and empty shells
            docs.append((p.stem, t))
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/rfc_corpus")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--val-every", type=int, default=50,
                    help="hold out every Nth document; 50 means 2 percent")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--min-tokens", type=int, default=200)
    args = ap.parse_args()

    src = ROOT / args.dir
    out = ROOT / args.out
    paths = sorted(p for p in src.glob("rfc*.txt") if p.name != "rfc-index.txt")
    if args.max_docs:
        paths = paths[: args.max_docs]
    if not paths:
        print(f"no .txt files in {src}, run tools/fetch_rfcs.py first")
        sys.exit(1)
    print(f"{len(paths):,} files in {src.relative_to(ROOT)}")

    t0 = time.time()
    docs = load(paths)
    print(f"read {len(docs):,} usable documents in {time.time() - t0:,.0f}s")

    # Split by document, before anything is counted.
    train_docs = [d for i, d in enumerate(docs) if i % args.val_every != 0]
    val_docs = [d for i, d in enumerate(docs) if i % args.val_every == 0]
    print(f"split: {len(train_docs):,} train / {len(val_docs):,} val, no document in both")

    # Pass one: count tokens in the training documents to build the vocabulary.
    t0 = time.time()
    counts: collections.Counter[str] = collections.Counter()
    for _name, text in train_docs:
        counts.update(tokenise(text))
    vocab = build_vocab(counts, args.vocab_size)
    print(f"vocabulary {len(vocab['itos']):,} from {len(counts):,} distinct forms "
          f"({time.time() - t0:,.0f}s)")

    stoi, unk = vocab["stoi"], vocab["stoi"][UNK]

    def encode(group: list[tuple[str, str]]) -> tuple[np.ndarray, int, int]:
        parts = []
        oov = total = 0
        skipped = 0
        for _name, text in group:
            toks = tokenise(text)
            if len(toks) < args.min_tokens:
                skipped += 1
                continue
            ids = np.empty(len(toks) + 1, dtype=np.uint16)
            miss = 0
            for i, tok in enumerate(toks):
                j = stoi.get(tok)
                if j is None:
                    ids[i] = unk
                    miss += 1
                else:
                    ids[i] = j
            ids[len(toks)] = stoi[EOS]
            parts.append(ids)
            oov += miss
            total += len(toks)
        print(f"  encoded {len(parts):,} documents, skipped {skipped:,} short ones")
        return np.concatenate(parts), oov, total

    t0 = time.time()
    print("pass two:")
    train_ids, tr_oov, tr_total = encode(train_docs)
    val_ids, va_oov, va_total = encode(val_docs)
    print(f"  {time.time() - t0:,.0f}s")

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.npy", train_ids)
    np.save(out / "val.npy", val_ids)
    (out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    steps = len(train_ids) / (64 * 256)
    summary = {
        "source": f"{len(docs):,} RFC documents",
        "vocab_size": len(vocab["itos"]),
        "documents_train": len(train_docs),
        "documents_val": len(val_docs),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "train_oov_rate": round(tr_oov / max(tr_total, 1), 4),
        "val_oov_rate": round(va_oov / max(va_total, 1), 4),
        "steps_per_pass": round(steps, 0),
        "hours_per_pass_at_25M_tok_h": round(len(train_ids) / 25e6, 1),
        "split": f"by document, every {args.val_every}th held out",
        "disk_mb": round((train_ids.nbytes + val_ids.nbytes) / 1e6, 0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print()
    print(json.dumps(summary, indent=1))

    print("\nsample, first 60 tokens of a training document:")
    print("  ", " ".join(vocab["itos"][i] for i in train_ids[:60]))


if __name__ == "__main__":
    main()
