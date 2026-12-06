#!/usr/bin/env python3
"""Sample from the trained model the way the PDF actually does it.

The first quality run used torch.argmax, which is greedy. Greedy decoding locks into a cycle
the moment it emits the same token twice, so the looping output measured my test harness, not
the model. The shipped kernel samples at temperature 0.8 with top-k 8, so that is what has to
be measured.

Also reports OOV exposure: every '?' in the earlier output was an <unk> token, meaning the
model was writing around vocabulary holes. Measuring how many of the true continuations in the
held-out set are unseen tells us whether a bigger vocabulary is the real fix.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.model import Config, TinyGPT  # noqa: E402

DATA = ROOT / "data" / "tinystories"


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    ck = torch.load(ROOT / "train/runs" / run / "model.pt", map_location="cpu",
                    weights_only=False)
    raw = ck["cfg"]
    cfg = Config(**raw) if isinstance(raw, dict) else raw
    model = TinyGPT(cfg)
    model.load_state_dict(ck["state"])
    model.eval()

    v = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    itos, stoi, is_word = v["itos"], v["stoi"], v["is_word"]
    unk = stoi["<unk>"]
    ctx = cfg.ctx

    def decode(ids):
        out = []
        for i in ids:
            tok = itos[i] if 0 <= i < len(itos) else "<unk>"
            if tok == "<eos>":
                return "".join(out).strip(), True
            if tok in ("<pad>", "<bos>"):
                continue
            if tok == "<unk>":
                tok = "\u2588"          # a visible block, not a question mark
            if out and is_word[i]:
                out.append(" ")
            out.append(tok)
        return "".join(out).strip(), False

    # ---- how much of held-out text is unrepresentable? ----
    val = np.load(DATA / "val.npy").astype(np.int64)
    n_unk = int((val == unk).sum())
    print(f"held-out <unk>: {n_unk:,} of {len(val):,} = {n_unk/len(val):.2%}")
    print("  (every block below is a word outside the 2,004-word vocabulary)\n")

    def sample(prompt: str, n: int = 120, temp: float = 0.8, k: int = 8, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        ids = [stoi.get(t, unk) for t in prompt.lower().split()]
        cur = list(ids)
        stopped = False
        for _ in range(n):
            with torch.no_grad():
                lg = model(torch.tensor([cur[-ctx:]]))[0, -1] / temp
            vals, idx = lg.topk(k)
            probs = F.softmax(vals, dim=-1)
            pick = int(torch.multinomial(probs, 1, generator=g).item())
            nxt = int(idx[pick].item())
            if nxt == stoi["<eos>"]:
                stopped = True
                break
            if nxt in (stoi["<pad>"], stoi["<bos>"]):
                continue
            cur.append(nxt)
        text, _ = decode(cur[len(ids):])
        return text, stopped

    prompts = [
        "once upon a time there was a little",
        "the dog was very",
        "lily wanted to",
        "one day, tom found a",
        "the moral of the story is",
    ]
    print(f"sampled at T=0.8, top-k=8 (what the PDF does):\n")
    outs = {}
    for p in prompts:
        print(f"  {p!r}")
        for seed in (0, 1):
            text, stopped = sample(p, seed=seed)
            print(f"    [{seed}] {text}{'  [end]' if stopped else ''}")
            outs.setdefault(p, []).append(text)
        print()

    (ROOT / "eval" / f"{run}_samples.json").write_text(
        json.dumps({"samples": outs, "unk_rate": n_unk / len(val),
                    "temp": 0.8, "top_k": 8}, indent=1), encoding="utf-8")
    print(f"wrote eval/{run}_samples.json")


if __name__ == "__main__":
    main()
