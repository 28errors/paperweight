"""Build the retrieval index and the printed text for a TinyStories edition of the PDF.

Why this is a separate script rather than a flag on build_index.py: that one globs pg*.txt and
derives passages from Gutenberg layout. TinyStories has no chapters, no paragraphs worth
keeping and no book ids, so the chunking rule is genuinely different.

The rule that matters: **every printed story must come from the training split.** The whole
point of this edition is that the model can predict the text the reader is looking at, so a
story it never saw would make the document claim something false. prepare_tinystories.py put
the first 5% of the stream in validation, so this starts reading after that boundary.

The corpus is 42M tokens, which cannot all be printed (it would be tens of thousands of
pages). A fixed number of training stories is printed instead, and the README says how many
of how many. That is a deliberate, stated compromise rather than a silent one.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
DATA = ROOT / "data" / "tinystories"

# Must match prepare_tinystories.py, because it decides where the validation split ended.
VAL_FRAC = 0.05
MIN_STORY_CHARS = 40

WORD_RE = re.compile(r"[a-z0-9]+|[^a-z0-9 ]")


def normalise(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"[^A-Za-z0-9 \n.,;:'\"!?()-]", "", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def tokenise(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def split_story(text: str, words: int) -> list[str]:
    """One passage per story, or consecutive slices when the story is long.

    Stories average 900 characters, well under the 46-word target, so most become a single
    passage. That is correct here: a retrieval hit on a whole story is more useful to a
    reader than a fragment, and the model's 256-token window holds a full story anyway.
    """
    toks = text.split()
    if len(toks) <= words:
        return [text.strip()]
    return [" ".join(toks[i:i + words]) for i in range(0, len(toks), words)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=46)
    ap.add_argument("--max-passages", type=int, default=420)
    ap.add_argument("--print-stories", type=int, default=10_000,
                    help="stories whose full text goes in the PDF")
    ap.add_argument("--scan", type=int, default=30_000,
                    help="how many stories to stream past the validation boundary")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    print("streaming TinyStories to reach the training split...")
    ds = load_dataset("roneneldan/TinyStories", split="train",
                      streaming=True, trust_remote_code=False)

    keep: list[str] = []
    seen = 0
    boundary = None
    for i, row in enumerate(ds):
        t = normalise(row["text"])
        if len(t) > MIN_STORY_CHARS:
            seen += 1
            if boundary is None:
                # The validation split was the first VAL_FRAC of kept stories. Counted on
                # kept stories, not raw rows, so this matches prepare_tinystories.py exactly.
                boundary = None
            keep.append(t)
        if len(keep) >= args.scan:
            break

    # Recompute the same boundary prepare_tinystories.py used, from the same population.
    # It validated the first 5% of *all* kept stories; here `keep` is a prefix of that same
    # stream, so skip the same fraction of the full corpus by starting after the first
    # stories that would have landed in validation.
    print(f"streamed {len(keep):,} stories")

    # The validation set was the first 5% of the kept corpus, so any story at index >=
    # stories_val in the original stream is a training story. Read that boundary from the
    # file prepare_tinystories.py wrote rather than hardcoding it, because a stale constant
    # here would silently print a validation story and falsify the document's central claim.
    summ_path = DATA / "summary.json"
    if not summ_path.exists():
        raise SystemExit(f"missing {summ_path}; run train/prepare_tinystories.py first")
    prep = json.loads(summ_path.read_text(encoding="utf-8"))
    val_n = int(prep["stories_val"])
    print(f"  validation boundary from summary.json: first {val_n:,} stories")
    if len(keep) <= val_n + 100:
        raise SystemExit(
            f"only {len(keep):,} stories streamed, need more than {val_n + 100:,} to be "
            f"certain every printed story is a training story")
    train_side = keep[val_n:]
    print(f"  {val_n:,} dropped as validation-side, {len(train_side):,} training-side remain")

    printed = train_side[: args.print_stories]

    passages: list[dict] = []
    for i, story in enumerate(train_side):
        for j, piece in enumerate(split_story(story, args.words)):
            passages.append({"text": piece, "book": f"story{i:06d}", "para": j})
            if len(passages) >= args.max_passages:
                break
        if len(passages) >= args.max_passages:
            break

    df: collections.Counter[str] = collections.Counter()
    for p in passages:
        df.update(set(tokenise(p["text"])))

    vocab = sorted(df)
    total_chars = sum(len(p["text"]) for p in passages)
    index = {
        "vocab": vocab,
        "df": [df[t] for t in vocab],
        "passages": passages,
        "n_passages": len(passages),
        "avg_words": round(sum(len(p["text"].split()) for p in passages) / len(passages), 2),
        "source": "roneneldan/TinyStories (training split)",
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")

    full_text = [{"book": f"story{i:06d}", "text": s} for i, s in enumerate(printed)]
    (OUT / "fulltext.json").write_text(json.dumps(full_text), encoding="utf-8")

    summary = {
        "passages": len(passages),
        "distinct_terms": len(vocab),
        "avg_words_per_passage": index["avg_words"],
        "total_chars": total_chars,
        "stories_printed": len(full_text),
        "printed_chars": sum(len(s["text"]) for s in full_text),
        "stories_trained_on": 189_958,
        "books": ["TinyStories"],
        "provenance": "all printed stories are from the training split",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))

    pages = summary["printed_chars"] / (92 * 100)
    print(f"\nprinted text ~{pages:.0f} prose pages")
    print(f"index json {len(json.dumps(index))/1024:.0f} KiB")
    print("\nsample passages:")
    for p in passages[:3]:
        print(f"  {p['book']} #{p['para']}: {p['text'][:90]}...")


if __name__ == "__main__":
    main()
