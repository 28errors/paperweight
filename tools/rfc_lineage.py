"""Check whether the validation split is genuinely unseen.

Splitting by filename stops paragraphs leaking across the split. It does not stop lineage
leaking: RFCs are revisions of each other. RFC 2616 was obsoleted by 7230 through 7235, and
those were obsoleted by 9110 through 9112, so the same sentences can sit in a training document
and a validation document under different numbers. If that happens, "unseen documents" is not
true and the validation loss is flattering.

This reads the Obsoletes: and Updates: headers the RFCs already carry, groups documents into
lineages, and reports how many validation documents share a lineage with a training document.

    python tools/rfc_lineage.py
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from prepare_corpus import body  # noqa: E402

CORPUS = ROOT / "data" / "rfc_corpus"
VAL_EVERY = 50

EDGE_RE = re.compile(r"^(Obsoletes|Updates)\s*:\s*(.+)$", re.I | re.M)


class Union:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> None:
    paths = sorted(p for p in CORPUS.glob("rfc*.txt") if p.name != "rfc-index.txt")

    # Reproduce the training split exactly: sorted files, drop short ones, every 50th is val.
    docs: list[tuple[int, str]] = []
    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
        except OSError:
            continue
        if len(body(raw)) > 1500:
            docs.append((int(p.stem[3:]), raw))

    val_nums = {num for i, (num, _r) in enumerate(docs) if i % VAL_EVERY == 0}
    train_nums = {num for i, (num, _r) in enumerate(docs) if i % VAL_EVERY != 0}

    union = Union()
    edges = 0
    for num, raw in docs:
        head = raw[:4000]
        for _kind, payload in EDGE_RE.findall(head):
            for other in re.findall(r"\d{3,5}", payload):
                union.join(num, int(other))
                edges += 1

    # Which lineages straddle the split.
    train_roots = {union.find(n) for n in train_nums}
    val_roots = {union.find(n) for n in val_nums}
    shared = train_roots & val_roots
    dirty = sorted(n for n in val_nums if union.find(n) in shared)
    clean = sorted(n for n in val_nums if union.find(n) not in shared)

    print(f"documents           {len(docs):,}")
    print(f"validation          {len(val_nums):,}")
    print(f"obsoletes/updates   {edges:,} edges")
    print(f"lineages            {len({union.find(n) for n in train_nums | val_nums}):,}")
    print()
    print(f"validation docs sharing a lineage with training   {len(dirty):,} "
          f"({100 * len(dirty) / max(len(val_nums), 1):.1f}%)")
    print(f"validation docs on a lineage the model never read {len(clean):,} "
          f"({100 * len(clean) / max(len(val_nums), 1):.1f}%)")

    # Show the biggest offenders, which are the ones a reader would spot.
    size = collections.Counter(union.find(n) for n in train_nums | val_nums)
    worst = collections.defaultdict(list)
    for n in val_nums:
        if union.find(n) in shared:
            worst[union.find(n)].append(n)
    print("\nlargest shared lineages among validation documents:")
    for root, members in sorted(worst.items(), key=lambda kv: -size[kv[0]])[:6]:
        members = sorted(members)
        joined = ",".join(str(m) for m in members[:8])
        print(f"  {size[root]:>3} docs in lineage | val: {joined}"
              + (" ..." if len(members) > 8 else ""))

    out = ROOT / "data" / "lineage.json"
    out.write_text(
        '{"validation": %d, "shared_lineage": %d, "clean": %d, '
        '"clean_docs": %s}' % (len(val_nums), len(dirty), len(clean), clean),
        encoding="utf-8")
    print(f"\nclean validation set written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
