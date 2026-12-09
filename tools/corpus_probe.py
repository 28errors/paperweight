"""Measure what a bigger training corpus actually looks like before committing to it.

The single-document model is data starved: 98k tokens against 744k params is 0.13 tokens per
parameter, and compute optimal is around 20. So the next step is more documents. This script
answers the two questions that decide how, using real RFC text rather than an estimate:

  1. how many tokens does a sample of RFCs give us, and what does that extrapolate to
  2. at what vocabulary size does the word level tokeniser stop throwing away words

Run: python tools/corpus_probe.py [--n 16]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from prepare_tinystories import tokenise  # noqa: E402

CACHE = ROOT / "data" / "rfc_probe"

# A spread on purpose: the HTTP core, its security and format neighbours, and some old and
# unrelated documents so the vocabulary estimate is not flattered by one topic.
SAMPLE = [
    9110, 9111, 9112, 9113, 9114,   # HTTP core
    3986, 3987,                     # URI
    7541, 1952, 1951,               # compression
    6265, 6266,                     # cookies
    8446, 5246,                     # TLS
    5322, 2045, 2046, 2047,         # mail and MIME
    791, 793, 768,                  # IPv4, TCP, UDP
    1035, 2181,                     # DNS
    2119, 8174,                     # requirement words
    7231, 2616,                     # HTTP history
    4880,                           # OpenPGP
    9000 + 0,                       # placeholder removed below
]


def fetch(num: int) -> str | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"rfc{num}.txt"
    if f.exists():
        return f.read_text(encoding="utf-8", errors="replace")
    url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  rfc{num}: {type(exc).__name__}")
        return None
    f.write_text(text, encoding="utf-8")
    return text


def body(text: str) -> str:
    """Drop the page furniture: form feeds, headers, footers, page numbers."""
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("RFC ") and ("]" in s or " " in s):
            continue
        if s.isdigit():
            continue
        if s.startswith("[Page "):
            continue
        if s.startswith("Internet-Draft") or s.startswith("Obsoletes") or s.startswith("Updates:"):
            continue
        keep.append(s)
    return " ".join(keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(SAMPLE))
    args = ap.parse_args()

    nums = [n for n in SAMPLE if n >= 768][: args.n]
    counts: collections.Counter[str] = collections.Counter()
    per_doc = []
    for n in nums:
        t = fetch(n)
        if not t:
            continue
        toks = tokenise(body(t))
        counts.update(toks)
        per_doc.append((n, len(toks), len(set(toks))))
        print(f"  rfc{n:<5} {len(toks):>8,} tokens  {len(set(toks)):>7,} distinct")

    total = sum(d[1] for d in per_doc)
    distinct = len(counts)
    if not per_doc:
        print("nothing downloaded")
        return

    print()
    print(f"documents           {len(per_doc)}")
    print(f"tokens              {total:,}")
    print(f"distinct word forms {distinct:,}")
    print(f"tokens per document {total // len(per_doc):,}")

    ranked = [w for w, _n in counts.most_common()]
    print()
    print(f"{'vocab':>7}{'coverage of all tokens':>24}")
    for v in (2000, 4000, 6000, 8000, 12000, 16000, 24000):
        if v >= len(ranked):
            break
        covered = sum(counts[w] for w in ranked[:v])
        print(f"{v:>7}{100 * covered / total:>22.2f}%")

    # The vocabulary the model would carry, and what it costs in embedding params at d=96.
    print()
    print(f"{'vocab':>7}{'embed params (d=96)':>21}{'pdf cost':>11}")
    for v in (4000, 8000, 16000):
        p = v * 96
        print(f"{v:>7}{p:>21,}{p * 1.04 / 1048576 * 4 / 3:>10.1f}M")

    corpus = len(per_doc) and total / len(per_doc) * 9000
    print()
    print(f"extrapolated to 9,000 RFCs: {corpus / 1e6:,.0f}M tokens")
    print(f"  at 8k vocab, 0.13 tok/param would need a model with {corpus / 20:,.0f} params "
          f"to be compute optimal")
    print(f"  one epoch at current size (39.6M tok/h): {corpus / 1e6 / 39.6:,.1f} h")

    out = ROOT / "data" / "corpus_probe.json"
    out.write_text(json.dumps({
        "documents": len(per_doc), "tokens": total, "distinct": distinct,
        "per_document": per_doc,
        "coverage": {v: sum(counts[w] for w in ranked[:v]) / total
                     for v in (2000, 4000, 8000, 16000, 24000) if v < len(ranked)},
    }, indent=1), encoding="utf-8")
    print(f"\nwritten to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
