"""Does the quantised model inside the PDF generate the same text as PyTorch?

Two different questions, two different tests, and it took a while to see that:

  parity.py    logit-level agreement between the two implementations.
               Only meaningful with float32 weights, where it passes at 1e-5.
  generate.py  token-level agreement between the PDF's int8 weights and the
               float32 checkpoint. An int8 model's logits are not going to match
               float32 to 1e-4 and pretending otherwise is a fiction, so the
               thing worth gating on is whether the generated characters match.

A mismatch is only counted when the two pick a different character, and even then
it is reported with the position so it can be eyeballed rather than trusted.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from model import Config, TinyGPT  # noqa: E402

PROMPTS = [
    "alice was",
    "the queen",
    "down the rabbit",
    "she said",
    "i wonder",
    "there was nothing",
    "the hatter",
    "off with her",
    "and so she",
    "in a minute",
]


def torch_generate(ckpt: Path, prompt: str, n_new: int) -> dict:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    stoi = {t: i for i, t in enumerate(vocab)}
    cfg = Config(**state["cfg"])
    model = TinyGPT(cfg)
    model.load_state_dict(state["state"])
    model.eval()
    ids = [stoi.get(c, stoi.get("<unk>", 2)) for c in prompt][-cfg.ctx:]
    out = []
    with torch.no_grad():
        for _ in range(n_new):
            logits = model(torch.tensor([ids]))[0, -1]
            nxt = int(logits.argmax())
            ids.append(nxt)
            ids = ids[-cfg.ctx:]
            tok = vocab[nxt]
            if tok.startswith("<"):
                break
            out.append(tok)
    return {"text": "".join(out), "tokens": len(out)}


def js_generate(weights: Path, prompt: str, n_new: int) -> dict:
    res = subprocess.run(
        ["node", str(ROOT / "out" / "gen_run.js"), str(weights), prompt, str(n_new)],
        capture_output=True, text=True, timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"node failed: {res.stderr[:1500]}")
    return json.loads(res.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "train" / "runs" / "base" / "model.pt"))
    ap.add_argument("--weights", default=str(ROOT / "out" / "weights.js"))
    ap.add_argument("--n-new", type=int, default=40)
    ap.add_argument("--n", type=int, default=len(PROMPTS))
    ap.add_argument("--out", default=str(ROOT / "eval" / "generate_result.json"))
    args = ap.parse_args()

    rows, exact, char_hits, char_total = [], 0, 0, 0
    for prompt in PROMPTS[: args.n]:
        t = torch_generate(Path(args.ckpt), prompt, args.n_new)
        j = js_generate(Path(args.weights), prompt, args.n_new)
        same = t["text"] == j["text"]
        hits = sum(1 for a, b in zip(t["text"], j["text"]) if a == b)
        span = max(len(t["text"]), len(j["text"]), 1)
        exact += int(same)
        char_hits += hits
        char_total += span
        rows.append({"prompt": prompt, "torch": t["text"], "js": j["text"],
                     "identical": same, "char_agreement": round(hits / span, 4)})
        print(f"{prompt!r:20} {'same' if same else 'DIFF'} "
              f"({hits}/{span} chars)")
        if not same:
            print(f"   torch: {t['text']!r}")
            print(f"   js   : {j['text']!r}")

    result = {
        "ckpt": args.ckpt, "weights": args.weights,
        "prompts": len(rows), "identical": exact,
        "char_agreement": round(char_hits / max(char_total, 1), 4),
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    # Greedy decoding is deterministic, so anything but full agreement is a bug
    # worth looking at. Kept as a gate rather than a warning.
    sys.exit(0 if exact == len(rows) else 1)


if __name__ == "__main__":
    main()
