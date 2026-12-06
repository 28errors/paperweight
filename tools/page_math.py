#!/usr/bin/env python3
"""Scale the printed corpus so the document is worth reading, not just sampling.

The problem this fixes: the PDF samples about 70 short passages per book, which is roughly
3% of each. The model was trained on all 6.5M tokens, but a reader flipping through the file
sees fragments with no thread, so the model looks worse than it is and the document is not
really a document.

The fix is the design from the other direction: print ONE COMPLETE BOOK, and train the model
on that book. Then next-token prediction inside the PDF is predicting text the reader can
see on the facing page, which is a claim that is both true and checkable by eye.

This script measures the page cost of printing a whole novel so the choice can be made on
numbers rather than optimism.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Measured from pdf/build_pdf.py: monospace 6pt, 4.0mm leading, ~118 chars per line on A4
# with the current margins. That works out at about 82 lines per page and therefore roughly
# 8,900 characters of prose per page.
CHARS_PER_LINE = 118
LEADING_MM = 4.0
A4_H_MM = 297.0
TOP_MM = 20.0
BOTTOM_MM = 16.0
WEIGHT_PAGE_CHARS = CHARS_PER_LINE * int((A4_H_MM - TOP_MM - BOTTOM_MM) / LEADING_MM)


def main() -> None:
    summary = json.loads((DATA / "tokenized_word" / "summary.json").read_text(encoding="utf-8"))
    books = [b for b in summary["books"] if b.get("used")]

    print(f"printing at {CHARS_PER_LINE} chars/line, {WEIGHT_PAGE_CHARS:,} chars/page\n")
    print(f"{'book':>8} {'chars':>10} {'tokens':>10} {'pages':>7}  title")
    print("-" * 78)

    rows = []
    for b in sorted(books, key=lambda x: -x["chars"]):
        pages = b["chars"] / WEIGHT_PAGE_CHARS
        title = ""
        path = DATA / f"pg{b['book']}.txt"
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[:60]:
                if line.lower().startswith("title:"):
                    title = line[6:].strip()[:44]
                    break
        rows.append((b["book"], b["chars"], b["tokens"], pages, title))
        print(f"pg{b['book']:>6} {b['chars']:>10,} {b['tokens']:>10,} {pages:>7.0f}  {title}")

    print()
    all_chars = sum(r[1] for r in rows)
    print(f"all {len(rows)} books: {all_chars:,} chars = {all_chars/WEIGHT_PAGE_CHARS:,.0f} prose pages")
    print()
    print("plus the weights, which are fixed at ~149 pages for this model,")
    print("so the total PDF is prose pages + 149 + a few for the cover and index.")


if __name__ == "__main__":
    main()
