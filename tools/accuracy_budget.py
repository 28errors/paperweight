#!/usr/bin/env python3
"""What accuracy improvements actually fit, given the page budget.

The page budget inverted when the PDF became a book. It used to be 152 pages of weights in
a 171-page file, so weights were 89% of the document and size was the binding constraint.
Now the file is 3,783 pages of which 152 are weights, so weights are 4%. That changes what
is affordable, and this script puts numbers on it instead of guessing.

The other half of the question is data, because a bigger model on the same 6.2M tokens is
just a better memoriser. Chinchilla's ~20 tokens/param is the reference point.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Measured earlier from pdf/build_info.json and the weight pages: one A4 page of base64
# weight text holds about 7,000 int8 parameters.
PARAMS_PER_PAGE = 7_000
CURRENT_PARAMS = 936_480
CURRENT_WEIGHT_PAGES = 152
BOOK_PAGES = 3_783 - CURRENT_WEIGHT_PAGES


def main() -> None:
    summary = json.loads(
        (ROOT / "data" / "tokenized_word" / "summary.json").read_text(encoding="utf-8")
    )
    train_tokens = summary["train_tokens"]
    books = len([b for b in summary["books"] if b.get("used")])

    print(f"current: {CURRENT_PARAMS:,} params, {train_tokens:,} train tokens "
          f"from {books} books")
    print(f"         {train_tokens / CURRENT_PARAMS:.1f} tokens per parameter "
          f"(Chinchilla ~20)")
    print(f"         weights {CURRENT_WEIGHT_PAGES} pages in a {CURRENT_WEIGHT_PAGES + BOOK_PAGES}-page file "
          f"= {100 * CURRENT_WEIGHT_PAGES / (CURRENT_WEIGHT_PAGES + BOOK_PAGES):.1f}%\n")

    print(f"{'params':>12} {'weight pgs':>11} {'file pages':>11} {'weights %':>10} "
          f"{'tokens needed':>15} {'have/p20':>9}")
    print("-" * 78)
    for params in (936_480, 2_000_000, 4_000_000, 8_000_000, 12_000_000, 20_000_000):
        pages = params / PARAMS_PER_PAGE
        total = pages + BOOK_PAGES
        need = params * 20
        have = train_tokens / need
        print(f"{params:>12,} {pages:>11,.0f} {total:>11,.0f} "
              f"{100 * pages / total:>9.1f}% {need / 1e6:>14,.0f}M {have:>8.0%}")

    print()
    print("So the page budget is not the limit any more. Data is.")
    print(f"At 6.19M tokens, the Chinchilla-optimal model is ~{train_tokens / 20:,.0f} params,")
    print("which is smaller than what is already trained.")
    print()
    # What corpus size would be needed
    for params in (4_000_000, 8_000_000):
        need = params * 20
        chars = need * 4.5  # ~4.5 chars per word token in this corpus, measured separately
        print(f"{params:,} params wants {need / 1e6:.0f}M tokens "
              f"= roughly {chars / 1e6:.0f}M chars = ~{chars / 700_000:.0f} more books "
              f"of this average size")


if __name__ == "__main__":
    main()
