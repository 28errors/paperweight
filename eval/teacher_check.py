"""Is distilgpt2 actually a useful teacher for this corpus?

Worth checking before spending hours on distillation. If the teacher is not much
better than the student on THIS data, distillation has nothing to transfer and the
whole plan is wasted effort.

Compares held-out loss on the same by-book split for:
  * distilgpt2 (pretrained, 82M)
  * gpt2 (pretrained, 124M) as a ceiling
  * the v4 student checkpoint (744K, word level)

Note: the tokenisers differ (BPE vs my word vocabulary), so the comparison is in
bits per character, which is tokeniser independent and is the honest way to
compare two models that segment differently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "train"))

VAL_BOOKS = {"98", "74"}


def load_val_text() -> str:
    import re
    from prepare_word import normalise

    chunks = []
    for path in sorted(DATA.glob("pg*.txt")):
        book = path.stem.replace("pg", "")
        if book not in VAL_BOOKS:
            continue
        chunks.append(normalise(path.read_text(encoding="utf-8", errors="replace")))
    return "\n".join(chunks)


@torch.no_grad()
def teacher_bpc(model_name: str, text: str, max_tokens: int = 20000) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    ids = tok(text, return_tensors="pt").input_ids[0][:max_tokens]
    n = len(ids)
    nll = 0.0
    window = 512
    for s in range(0, n - window, window):
        chunk = ids[s:s + window][None]
        out = model(chunk, labels=chunk)
        nll += out.loss.item() * window
    # bytes covered: detokenise to count actual characters
    covered = tok.decode(ids[: (n // window) * window])
    bpc = (nll / np.log(2)) / max(len(covered), 1)
    return {"model": model_name, "tokens": int(n), "chars": len(covered),
            "loss_per_token": round(nll / max((n // window) * window, 1), 4),
            "bits_per_char": round(bpc, 4)}


def main() -> None:
    text = load_val_text()
    print(f"validation text: {len(text):,} chars from books {sorted(VAL_BOOKS)}\n")
    results = []
    for name in ("distilgpt2", "gpt2"):
        try:
            r = teacher_bpc(name, text)
            results.append(r)
            print(json.dumps(r))
        except Exception as e:
            print(f"{name}: FAILED {type(e).__name__}: {e}")
    (ROOT / "eval" / "teacher_check.json").write_text(json.dumps(results, indent=1))
    print("\nif the teacher's bits-per-char is not clearly better than the student's,")
    print("distillation has nothing worth transferring and this plan should be dropped.")


if __name__ == "__main__":
    main()
