"""Build a retrieval index over passages, small enough to print in the PDF.

Why this exists: the model wanders because it has no anchor. Retrieval gives it one
and, more usefully for a demo, lets it cite where the anchor came from. That turns
"a model that writes Victorian prose" into "a model that answers from a source and
tells you which page it used".

Design constraints, all driven by the target runtime (ES5 inside a PDF):

  * No embeddings. A cosine search would need a second model, and the PDF cannot
    afford one. Keyword scoring with BM25 is the right tool at this size.
  * No runtime index build. Scoring must be a few thousand integer comparisons, so
    the index is precomputed here and serialised.
  * Passages must be short. The model's context is 256 word-tokens, and the
    retrieved passage gets prepended, so a passage of ~46 words leaves ~200 tokens
    to generate. Longer passages would crowd out the completion.
  * Only books the model was TRAINED on, so conditioning produces fluent
    continuations rather than imitation of a style it has never seen.

The index that ships is:
    df[term] = number of passages containing that term
    passages = list of {text, book, para} in reading order

BM25 is computed at query time from df and the passage text itself. Storing the
term frequencies would double the size for a ranking difference nobody will notice
at 400 passages.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "index"

sys.path.insert(0, str(ROOT / "train"))
from prepare_word import KEEP, VAL_BOOKS, normalise, tokenise  # noqa: E402


def chunk_paragraphs(text: str, words_per_passage: int, max_passages: int) -> list[str]:
    """Split into paragraph-ish units, then pack into fixed-size passages.

    Paragraph boundaries are respected where possible because a passage cut
    mid-sentence makes retrieval scores meaningless and the cited quote useless.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) < 20:
        # normalise() collapses newlines, so fall back to sentence-ish splitting
        paras = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    passages: list[str] = []
    buf: list[str] = []
    for para in paras:
        toks = para.split()
        if len(toks) > words_per_passage * 2:
            # long paragraph: cut on word boundaries
            for i in range(0, len(toks), words_per_passage):
                piece = " ".join(toks[i:i + words_per_passage])
                if len(piece.split()) >= words_per_passage // 2:
                    passages.append(piece)
            continue
        buf.extend(toks)
        if len(buf) >= words_per_passage:
            passages.append(" ".join(buf[:words_per_passage]))
            buf = buf[words_per_passage // 3:]      # small overlap keeps continuity
    if len(buf) >= words_per_passage // 2:
        passages.append(" ".join(buf))

    return passages[:max_passages]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=46,
                    help="target words per passage; 46 leaves ~200 of a 256 ctx")
    ap.add_argument("--max-passages", type=int, default=420)
    ap.add_argument("--per-book", type=int, default=70,
                    help="cap per book so one long novel cannot dominate retrieval")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    passages: list[dict] = []
    for path in sorted(DATA.glob("pg*.txt")):
        book = path.stem.replace("pg", "")
        if book in VAL_BOOKS:
            continue                      # holdout must stay unseen by everything
        text = normalise(path.read_text(encoding="utf-8", errors="replace"))
        if len(text) < 50_000:
            continue
        chunks = chunk_paragraphs(text, args.words, args.per_book)
        for i, ch in enumerate(chunks):
            passages.append({"text": ch, "book": book, "para": i})

    passages = passages[: args.max_passages]

    # The complete, normalised source text of every book the model was trained on, in
    # reading order. This is what gets printed between the covers: the document is meant to
    # BE the corpus, so that the model predicting the next token is predicting text the
    # reader is looking at. Storing it here keeps one source of truth for the PDF.
    full_parts = []
    for path in sorted(DATA.glob("pg*.txt")):
        book = path.stem.replace("pg", "")
        if book in VAL_BOOKS:
            continue
        text = normalise(path.read_text(encoding="utf-8", errors="replace"))
        if len(text) < 50_000:
            continue
        full_parts.append({"book": book, "text": text})
    full_text = full_parts

    # document frequency over the shipped passages only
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
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")

    # The prose the PDF prints, kept in its own file. It is 27 MB of source text, so it must
    # not ride along with the retrieval index: that index is loaded by the browser demo on
    # every page load, and 27 MB of books would make the demo unusable on the web.
    (OUT / "fulltext.json").write_text(json.dumps(full_text), encoding="utf-8")

    summary = {
        "passages": len(passages),
        "distinct_terms": len(vocab),
        "avg_words_per_passage": index["avg_words"],
        "total_chars": total_chars,
        "books": sorted({p["book"] for p in passages}),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

    # A size estimate in printed pages, because that is the real budget here.
    pages = total_chars / (92 * 100)
    print(f"\nindex json  {len(json.dumps(index))/1024:.0f} KiB")
    print(f"passage text {total_chars:,} chars -> ~{pages:.1f} pages of prose")
    print("\nsample passages:")
    for p in passages[:3]:
        print(f"  pg{p['book']} #{p['para']}: {p['text'][:90]}...")


if __name__ == "__main__":
    main()
