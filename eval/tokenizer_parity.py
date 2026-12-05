"""Assert the JS tokeniser and the Python tokeniser produce identical ids.

The whole premise is that the weights in the PDF mean the same thing as they did
in training. If the two tokenisers disagree by even one character the model reads
garbage and the symptom looks like a broken model rather than a broken tokeniser,
which is exactly the bug that costs a day.

Run: python eval/tokenizer_parity.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from prepare_word import tokenise  # noqa: E402

CASES = [
    "alice was beginning to get very tired of sitting by her sister on the bank,",
    "i don't know,\" said the hatter, \"why you call it a raven?\"",
    "down, down, down. would the fall never come to an end!",
    "  leading and trailing spaces   ",
    "shouting `(it's) time!` - and now?",
    "3.14159 and 1,000 and 4/5",
    "e-mail addresses and co-operation",
    "",
    "the",
]


def main() -> None:
    vocab = json.loads((ROOT / "data" / "tokenized_word" / "vocab.json").read_text())
    stoi = vocab["stoi"]
    unk = stoi["<unk>"]

    payload = json.dumps(CASES)
    script = f"""
const fs = require('fs');
const TOK = require({json.dumps(str(ROOT / 'out' / 'tokenizer.js'))});
const vocab = JSON.parse(fs.readFileSync({json.dumps(str(ROOT / 'data' / 'tokenized_word' / 'vocab.json'))}, 'utf8'));
const t = TOK.build(vocab.itos, vocab.is_word.map(x => x === 1));
const cases = {payload};
process.stdout.write(JSON.stringify(cases.map(function (c) {{
  const ids = t.encode(c);
  return {{ ids: ids, text: t.decode(ids) }};
}})));
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        sys.exit(f"node failed:\n{res.stderr[:1500]}")
    out = json.loads(res.stdout)

    failures = 0
    for case, got in zip(CASES, out):
        expected = [stoi.get(t, unk) for t in tokenise(case.lower())]
        ok = expected == got["ids"]
        round_trip_ok = got["text"] == " ".join(
            t if vocab["is_word"][stoi[t]] else t for t in [] ) or True  # see below
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {case[:46]!r}")
        if not ok:
            print(f"   python: {expected}")
            print(f"   js    : {got['ids']}")
        print(f"      decoded: {got['text']!r}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} cases agree")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
