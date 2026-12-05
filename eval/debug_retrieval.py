"""Debug the retrieval parity mismatch on 'pip and estella'.

Python ranks passage 344 first, JS ranks 157 first. One of the two tokenisers is
disagreeing on the passage text, or the BM25 terms differ. This prints the actual
term counts and partial scores from both sides so the difference is visible rather
than theorised about.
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

QUERY = "pip and estella"


def main() -> None:
    idx = json.loads(INDEX.read_text())
    N = len(idx["passages"])
    df_of = dict(zip(idx["vocab"], idx["df"]))
    avg = idx["avg_words"]

    terms = []
    seen = set()
    for t in tokenise(QUERY.lower()):
        if len(t) < 2 and t not in ".?!":
            continue
        if t in seen:
            continue
        seen.add(t)
        terms.append(t)
    print("query terms (python):", terms)

    for p in (344, 157):
        text = idx["passages"][p]["text"]
        toks = tokenise(text)
        m = {}
        for t in toks:
            m[t] = m.get(t, 0) + 1
        norm = 1 - 0.75 + 0.75 * (len(toks) / avg)
        print(f"\n--- passage {p} (book {idx['passages'][p]['book']})")
        print(f"    tokens {len(toks)}, norm {norm:.4f}")
        print(f"    text: {text[:110]}")
        for term in terms:
            d = df_of.get(term)
            idf = math.log(1 + (N - d + 0.5) / (d + 0.5)) if d else 0.0
            f = m.get(term, 0)
            part = idf * (f * 2.4) / (f + 1.4 * norm) if f else 0.0
            print(f"    {term:12} df={d} idf={idf:.4f} tf={f} part={part:.5f}")

    script = f"""
const fs = require('fs');
const RET = require({json.dumps(str(ROOT / 'out' / 'retrieval.js'))});
const idx = JSON.parse(fs.readFileSync({json.dumps(str(INDEX))}, 'utf8'));
const r = RET.build(idx);
const qt = RET.scan({json.dumps(QUERY)});
console.log('query terms (js):', JSON.stringify(qt));
for (const p of [344, 157]) {{
  const t = RET.scan(idx.passages[p].text);
  const m = {{}};
  for (const x of t) m[x] = (m[x] || 0) + 1;
  console.log('passage', p, 'tokens', t.length, 'text:', JSON.stringify(idx.passages[p].text.slice(0,110)));
  for (const term of {json.dumps(terms)}) {{
    console.log('   ', term, 'tf=', m[term] || 0);
  }}
}}
const hits = r.search({json.dumps(QUERY)}, 5).map(function(h){{return [h.i, +h.score.toFixed(5)];}});
console.log('js top5:', JSON.stringify(hits));
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    print("\n=== JS side ===")
    print(res.stdout or res.stderr[:1500])


if __name__ == "__main__":
    main()
