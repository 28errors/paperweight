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
    ids = [stoi.get(c, stoi.get("<unk>", 2)) for c in prompt]
    ids = ids[-cfg.ctx:]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1]
    return ids, logits.numpy()


def js_logits(js_path: Path, prompt: str) -> list[float]:
    """Run the kernel under Node, which shares enough ES5 with Acrobat."""
    script = f"""
const fs = require('fs');
const PPW = require({json.dumps(str(ROOT / 'out' / 'kernel.js'))});
const js = fs.readFileSync({json.dumps(str(js_path))}, 'utf8');
const eng = PPW.buildEngine(js);
const out = eng.nextLogits({json.dumps(prompt)});
process.stdout.write(JSON.stringify(out.toFixed ? out : out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                     encoding="utf-8") as f:
        f.write(script)
        tmp = f.name
    res = subprocess.run(["node", tmp], capture_output=True, text=True, timeout=300)
    Path(tmp).unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"node failed: {res.stderr[:2000]}")
    return json.loads(res.stdout)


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
