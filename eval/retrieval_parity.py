"""Does the ES5 BM25 rank the same passages as the Python reference?

The citation in the demo is only honest if the passage it names is the one the
model was actually conditioned on. Two implementations of the same scorer must
return the same top-1, or the demo credits the wrong page.

Runs the same queries through both and compares the ordering, not just the score,
because a score comparison across float precision is noise.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "index" / "index.json"

sys.path.insert(0, str(ROOT / "train"))
from prepare_word import tokenise  # noqa: E402

QUERIES = [
    "the queen shouted",
    "alice fell down the rabbit hole",
    "what did the hatter say about time",
    "a white rabbit with pink eyes",
    "the trial of the knave of hearts",
    "mr darcy and elizabeth",
    "whale ship captain ahab",
    "pip and estella",
    "the cat disappeared",
    "the pigeon and the serpent",
    "drinking from a bottle and growing",
    "a croquet ground with flamingos",
]


def reference_search(index: dict, query: str, k: int = 3) -> list[dict]:
    """Python BM25, written to mirror retrieval.js operation for operation."""
    K1, B = 1.4, 0.75
    passages = index["passages"]
    df_of = dict(zip(index["vocab"], index["df"]))
    N = len(passages)
    avg = index["avg_words"]

    terms, seen = [], set()
    for t in tokenise(query.lower()):
        if len(t) < 2 and t not in ".?!":
            continue
        if t in seen:
            continue
        seen.add(t)
        terms.append(t)

    def idf(term):
        d = df_of.get(term)
        if d is None:
            return 0.0
        return math.log(1 + (N - d + 0.5) / (d + 0.5))

    scored = []
    for i, p in enumerate(passages):
        toks = tokenise(p["text"])
        m = {}
        for t in toks:
            m[t] = m.get(t, 0) + 1
        norm = 1 - B + B * (len(toks) / avg)
        s = 0.0
        for term in terms:
            f = m.get(term, 0)
            if not f:
                continue
            s += idf(term) * (f * (K1 + 1)) / (f + K1 * norm)
        if s > 0:
            scored.append((s, i))
    # Ties are common: any query whose terms are mostly out-of-vocabulary leaves
    # many passages at the same score. Break on ascending index, explicitly, so
    # this matches retrieval.js. `sort(reverse=True)` on the tuple would have
    # broken ties by DESCENDING index and disagreed with the JS on exactly the
    # queries where it matters least but looks worst.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [{"i": i, "score": round(s, 6)} for s, i in scored[:k]]


def js_search(query: str, k: int = 3) -> list[dict]:
    script = f"""
const fs = require('fs');
const RET = require({json.dumps(str(ROOT / 'out' / 'retrieval.js'))});
const idx = JSON.parse(fs.readFileSync({json.dumps(str(INDEX))}, 'utf8'));
const r = RET.build(idx);
const out = r.search({json.dumps(query)}, {k}).map(function (h) {{
  return {{ i: h.i, score: h.score }};
}});
process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        sys.exit(f"node failed:\n{res.stderr[:1200]}")
    return json.loads(res.stdout)


def main() -> None:
    index = json.loads(INDEX.read_text())
    print(f"index: {index['n_passages']} passages, {len(index['vocab'])} terms\n")
    failures = 0
    for q in QUERIES:
        ref = reference_search(index, q)
        got = js_search(q)
        ref_order = [r["i"] for r in ref]
        got_order = [g["i"] for g in got]
        ok = ref_order == got_order
        failures += 0 if ok else 1
        top = index["passages"][got_order[0]] if got_order else {"book": "-", "text": ""}
        print(f"{'PASS' if ok else 'FAIL'}  {q!r}")
        print(f"      top: pg{top['book']} {top['text'][:64]!r}...")
        if not ok:
            print(f"      python: {ref_order}")
            print(f"      js    : {got_order}")
    print(f"\n{len(QUERIES) - failures}/{len(QUERIES)} queries rank identically")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
