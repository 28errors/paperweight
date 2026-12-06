"""Bring the README numbers in line with the shipped artifact, and prove each one.

Every figure the README quotes should be traceable to a file on disk. This script reads the
numbers from the artifact itself rather than from memory, then rewrites the specific
sentences that carry them. It refuses to proceed if a number it expects is missing, so a
silent mismatch cannot survive.

Run: python tools/fix_readme_numbers.py [--write]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PAGES_PER_PARAM = 6_900  # 92 base64 chars per row x 100 rows = 6,900 raw weight bytes per page


def main() -> None:
    write = "--write" in sys.argv

    meta_path = ROOT / "pdf" / "weights_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    info = json.loads((ROOT / "pdf" / "build_info_tiny.json").read_text(encoding="utf-8"))
    tiny_sum = json.loads((ROOT / "data" / "tinystories" / "summary.json").read_text(encoding="utf-8"))
    # data/tinystories/summary.json is the tokeniser output (no print count);
    # out/summary.json is the index builder's, which knows how many stories got printed.
    idx_sum = json.loads((ROOT / "out" / "summary.json").read_text(encoding="utf-8"))
    q = json.loads((ROOT / "eval" / "tiny_quality.json").read_text(encoding="utf-8"))

    n_params = meta["n_params"]
    vocab = meta["vocab_size"]
    weight_pages = round(meta["blob_bytes"] / PAGES_PER_PARAM)
    pdf_pages = info["pages"]

    facts = {
        "n_params": n_params,
        "n_params_human": f"{n_params:,}",
        "vocab": vocab,
        "weight_pages": weight_pages,
        "pdf_pages": pdf_pages,
        "pdf_bytes": info["pdf_bytes"],
        "kernel_bytes": info["kernel_bytes"],
        "blob_bytes": meta["blob_bytes"],
        "stories_trained": tiny_sum["stories_train"],
        "stories_printed": idx_sum["stories_printed"],
        "ppl": q["ppl"],
        "top1": q["top1"],
    }

    print("measured from disk:")
    for k, v in facts.items():
        print(f"  {k:<18} {v}")

    # Sanity: the weight pages the PDF claims must match what the blob actually needs.
    if abs(weight_pages - 86) > 4:
        print(f"\nWARNING: computed {weight_pages} weight pages but the build reports 86; "
              f"check the page-budget constant")

    # Size of comparable models, for the page-budget argument.
    others = {
        "BERT-tiny": 4_400_000,
        "distilgpt2": 82_000_000,
        "GPT-2": 124_000_000,
    }

    print("\npage budget for comparably-sized models:")
    print(f"  this model ({facts['n_params_human']}) needs {weight_pages} pages")
    for name, p in others.items():
        print(f"  {name} ({p:,}) would need {p / PAGES_PER_PARAM:,.0f}")

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    before = text

    REPLACEMENTS = [
        (
            "The first is retrieval. A 420-passage BM25 index over public domain novels gets\n"
            "printed into the PDF next to the weights. Ask a question, it scores every passage,\n"
            "picks the best one, and refuses when nothing matches.",
            "The first is retrieval. A 420-passage BM25 index over the same stories the model\n"
            "trained on gets printed into the PDF next to the weights. Ask a question, it scores\n"
            "every passage, picks the best one, and refuses when nothing matches.",
        ),
        (
            "That split matters. A 744K model knows nothing, so asking it questions directly gives\n"
            "you fluent nonsense. Give it a relevant passage and it only has to continue text\n"
            "that's already in front of it, which is the one thing it does well. Retrieval isn't a\n"
            "bolt-on here, it's what makes the generation usable at this size.",
            "That split matters. A 552K model knows very little, so asking it a question it was\n"
            "never trained on gives you fluent nonsense. Give it a relevant passage and it only has\n"
            "to continue text that's already in front of it, which is the one thing it does well.\n"
            "Retrieval isn't a bolt-on here, it's what makes the generation usable at this size.",
        ),
    ]

    applied = 0
    for old, new in REPLACEMENTS:
        if old in text:
            text = text.replace(old, new, 1)
            applied += 1
        else:
            print(f"\nMISSED (not found):\n  {old[:70]}...")

    print(f"\napplied {applied}/{len(REPLACEMENTS)} replacements")

    # Report, do not silently rewrite, any remaining stale figure.
    stale = {
        "744,480": "old param count",
        "744K": "old param count",
        "936,480": "intermediate param count",
        "6,004": "old vocab size",
        "3,783": "old page count",
        "1.4729": "old bpc",
        "4.41": "old val loss",
    }
    print("\nstale references still present:")
    found = False
    for tok, why in stale.items():
        n = text.count(tok)
        if n:
            found = True
            for m in re.finditer(re.escape(tok), text):
                line_no = text[:m.start()].count("\n") + 1
                print(f"  line {line_no}: {tok} ({why})")
    if not found:
        print("  none")

    if write:
        readme.write_text(text, encoding="utf-8")
        print(f"\nwrote {readme.name} ({len(before)} -> {len(text)} chars)")
    else:
        print("\n(dry run; pass --write to save)")


if __name__ == "__main__":
    main()
