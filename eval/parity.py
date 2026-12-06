"""Parity test: the JS forward pass must match PyTorch.

This is the load-bearing test of the whole project. If the kernel inside the PDF
disagrees with the trained model by more than a hair, then the weights in the PDF
are decoration and the demo is a lie. Run it after every change to export.py,
model.py or kernel.js.

Usage:
    python eval/parity.py --ckpt train/runs/base/model.pt --n 8
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from model import Config, TinyGPT  # noqa: E402
from prepare_word import tokenise as word_tokenise  # noqa: E402

PROMPTS = [
    "alice was",
    "the queen",
    "down the rabbit",
    "she said",
    "i wonder",
    "there was nothing",
    "the hatter",
    "off with her",
]


def torch_logits(ckpt: Path, prompt: str, vocab: list[str]):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**state["cfg"])
    model = TinyGPT(cfg)
    model.load_state_dict(state["state"])
    model.eval()
    stoi = {t: i for i, t in enumerate(vocab)}
    unk = stoi.get("<unk>", 2)
    # Word-level checkpoints must be tokenised with the same scanner the kernel uses.
    # Char-by-char is only correct for a 41-symbol alphabet; on a 6,004-word vocabulary it
    # produces a sequence of <unk> and the comparison is meaningless. That bug made every
    # word-level parity run fail with a huge max_abs_diff and an <unk> argmax on the torch
    # side, which reads like a kernel fault and is not one.
    if len(vocab) > 100:
        tokens = word_tokenise(prompt)
    else:
        tokens = list(prompt)
    ids = [stoi.get(t, unk) for t in tokens]
    ids = ids[-cfg.ctx:] or [unk]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1]
    return ids, logits.numpy()

def js_logits(js_path: Path, prompt: str) -> list[float]:
    """Run the kernel under Node, which shares enough ES5 with Acrobat.

    The Node driver is a real file (out/parity_run.js) rather than a string built
    here: escaping a JS program inside a Python f-string produced three separate
    false bugs already, and each one looked exactly like a kernel bug.
    """
    res = subprocess.run(
        ["node", str(ROOT / "out" / "parity_run.js"), str(js_path), prompt],
        capture_output=True, text=True, timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"node failed: {res.stderr[:2000]}")
    return json.loads(res.stdout)["logits"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "train" / "runs" / "base" / "model.pt"))
    ap.add_argument("--weights", default=str(ROOT / "out" / "weights.js"))
    ap.add_argument("--n", type=int, default=len(PROMPTS))
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--out", default=str(ROOT / "eval" / "parity_result.json"))
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    rows, failures = [], 0
    for prompt in PROMPTS[: args.n]:
        ids, t_logits = torch_logits(Path(args.ckpt), prompt, vocab)
        j_logits = np.asarray(js_logits(Path(args.weights), prompt), dtype=np.float64)
        delta = np.abs(t_logits.astype(np.float64) - j_logits)
        max_abs = float(delta.max())
        agree = int((t_logits.argmax() == j_logits.argmax()))
        ok = max_abs <= args.tol
        failures += 0 if ok else 1
        rows.append({"prompt": prompt, "tokens": len(ids), "max_abs_diff": max_abs,
                     "argmax_agree": bool(agree),
                     "torch_argmax": vocab[int(t_logits.argmax())],
                     "js_argmax": vocab[int(j_logits.argmax())], "pass": ok})
        print(f"  {prompt!r:22} max|Δ|={max_abs:.2e} "
              f"argmax {'==' if agree else '!='} ({vocab[int(t_logits.argmax())]!r} vs "
              f"{vocab[int(j_logits.argmax())]!r}) {'PASS' if ok else 'FAIL'}")

    result = {"ckpt": args.ckpt, "tolerance": args.tol, "cases": len(rows),
              "failures": failures, "passed": failures == 0, "rows": rows}
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
