"""Tokenise RFC 9110 for fine-tuning, using an expanded vocabulary.

The expansion matters. The model's vocabulary came from children's stories, and 51% of the
words in the RFC are not in it: "content", "representation", "cache", "status" are all unknown
to it. Fine-tuning on that would teach it nothing, because half of what it reads is <unk> and
half of what it writes would come out as blanks.

So this keeps the existing 2004 rows exactly where they are (the trained embeddings survive),
and appends the RFC's most frequent unseen words up to 4000 total. That covers 99.8% of the
document. New rows start random and get trained in the fine-tune.

Split is by section, not by position, so no sentence is in both halves.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from build_index_rfc import clean_body, split_sections, strip_furniture  # noqa: E402
from prepare_tinystories import EOS, UNK, tokenise  # noqa: E402

RFC = ROOT / "data" / "rfc" / "rfc9110.txt"
OLD_VOCAB = ROOT / "data" / "tinystories" / "vocab.json"
OUT = ROOT / "data" / "tokenized_rfc"

TARGET_VOCAB = 4000
VAL_EVERY = 20


def main() -> None:
    base = json.loads(OLD_VOCAB.read_text(encoding="utf-8"))
    itos = list(base["itos"])
    is_word = list(base["is_word"])
    stoi = dict(base["stoi"])
    base_size = len(itos)

    raw = RFC.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    sections = [s for s in split_sections(strip_furniture(raw))
                if len(clean_body(s["lines"]).split()) >= 8]

    # Collapse every run of whitespace to a single space BEFORE tokenising.
    #
    # The tokeniser treats any non-alphanumeric character as its own token, so a newline in the
    # source became a vocabulary entry of its own. The model then learned to emit it and every
    # answer arrived as eight blank lines with four words in between. Normalising here means the
    # token does not exist, so it cannot be predicted.
    def clean_text(sec: dict) -> str:
        return " ".join(clean_body(sec["lines"]).split())

    counts: collections.Counter[str] = collections.Counter()
    for sec in sections:
        counts.update(tokenise(clean_text(sec)))

    # Belt and braces: never add a whitespace-only token even if one slips through.
    def addable(w: str) -> bool:
        return bool(w.strip()) and w not in stoi

    added = 0
    for word, _n in counts.most_common():
        if len(itos) >= TARGET_VOCAB:
            break
        if not addable(word):
            continue
        stoi[word] = len(itos)
        itos.append(word)
        is_word.append(1 if word.replace("-", "").replace(".", "").isalpha() else 0)
        added += 1

    unk = stoi[UNK]
    train_ids: list[int] = []
    val_ids: list[int] = []
    oov = 0
    total = 0

    for i, sec in enumerate(sections):
        toks = tokenise(clean_text(sec))
        if not toks:
            continue
        ids = []
        for t in toks:
            total += 1
            j = stoi.get(t)
            if j is None:
                oov += 1
                ids.append(unk)
            else:
                ids.append(j)
        ids.append(stoi[EOS])
        (val_ids if i % VAL_EVERY == 0 else train_ids).extend(ids)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "train.npy", np.array(train_ids, dtype=np.uint16))
    np.save(OUT / "val.npy", np.array(val_ids, dtype=np.uint16))
    (OUT / "vocab.json").write_text(
        json.dumps({"itos": itos, "stoi": stoi, "is_word": is_word}), encoding="utf-8")

    summary = {
        "source": "RFC 9110, HTTP Semantics",
        "vocab_size": len(itos),
        "rows_kept_from_stories": base_size,
        "rows_added_from_rfc": added,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "out_of_vocabulary_rate": round(oov / max(total, 1), 4),
        "steps_per_pass": round(len(train_ids) / (64 * 256), 1),
        "split": "by section, every 20th held out",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
