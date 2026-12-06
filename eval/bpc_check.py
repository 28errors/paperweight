"""Check that the bits-per-char number is not inflated by how <unk> is counted.

The first version of eval/bpc.py decoded every <unk> as a single "?" character. But 6.53% of
the validation tokens are <unk>, and the words they replace average several characters, so
the decoded text was much shorter than the real text and the per-character cost looked
better than it is.

This script measures the size of that error, and computes a corrected number using the
character count of the ORIGINAL text rather than the decoded text. The corrected figure is
the one to quote.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.model import Config, TinyGPT  # noqa: E402
from train.prepare_word import normalise, tokenise  # noqa: E402

BOOKS = ("98", "74")
DATA = ROOT / "data"


def main() -> None:
    ckpt = torch.load(ROOT / "train/runs/v5/model.pt", map_location="cpu",
                      weights_only=False)
    cfg_raw = ckpt["cfg"]
    cfg = Config(**cfg_raw) if isinstance(cfg_raw, dict) else cfg_raw
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()

    vocab = json.loads((DATA / "tokenized_word" / "vocab.json").read_text(encoding="utf-8"))
    stoi, itos = vocab["stoi"], vocab["itos"]
    unk = stoi["<unk>"]

    # Keep the token->source span so the original characters can be attributed.
    text = "\n".join(
        normalise((DATA / f"pg{b}.txt").read_text(encoding="utf-8", errors="replace"))
        for b in BOOKS
    )
    tokens = tokenise(text)
    ids = np.fromiter((stoi.get(t, unk) for t in tokens), dtype=np.int64, count=len(tokens))

    ctx = cfg.ctx
    n_windows = (len(ids) - 1) // ctx
    scored = n_windows * ctx
    ids = ids[: scored + 1]

    total_nll = 0.0
    with torch.no_grad():
        for w in range(n_windows):
            window = torch.from_numpy(ids[w * ctx:(w + 1) * ctx + 1]).long()[None]
            logits = model(window[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), window[:, 1:].reshape(-1)
            )
            total_nll += loss.item() * ctx

    # --- how many characters do those tokens actually represent? ---
    # The join rule puts a space before each word token, so the rendered length is
    # sum(len(token)) + (number of word tokens after the first). For <unk> the real word is
    # unknown, so its original length is taken from the source token list instead of "?".
    source_tokens = tokens[:scored]
    real_chars = sum(len(t) for t in source_tokens)
    n_word = sum(1 for t in source_tokens if t.isalnum())
    rendered_chars = real_chars + max(n_word - 1, 0)

    unk_count = sum(1 for i in ids[:scored] if i == unk)
    unk_share = unk_count / max(scored, 1)

    # The naive decoder replaced each <unk> with one character.
    naively_rendered = rendered_chars - sum(
        len(t) for t, i in zip(source_tokens, ids[:scored]) if i == unk
    ) + unk_count

    nats_per_token = total_nll / max(scored, 1)
    bpc_correct = (nats_per_token / math.log(2)) * scored / max(rendered_chars, 1)
    bpc_naive = (nats_per_token / math.log(2)) * scored / max(naively_rendered, 1)

    print(json.dumps({
        "tokens_scored": int(scored),
        "unk_tokens": int(unk_count),
        "unk_share": round(unk_share, 4),
        "chars_rendered_true": int(rendered_chars),
        "chars_rendered_naive": int(naively_rendered),
        "nats_per_token": round(nats_per_token, 4),
        "bits_per_char_CORRECT": round(bpc_correct, 4),
        "bits_per_char_naive": round(bpc_naive, 4),
        "inflation_if_naive": round(bpc_naive - bpc_correct, 4),
    }, indent=1))

    out = ROOT / "eval" / "v5_bpc.json"
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    prev.update({
        "bits_per_char": round(bpc_correct, 4),
        "bits_per_char_naive_unk": round(bpc_naive, 4),
        "unk_share": round(unk_share, 4),
        "chars_covered": int(rendered_chars),
        "note": "bits_per_char uses true source characters, not one char per <unk>",
    })
    out.write_text(json.dumps(prev, indent=1), encoding="utf-8")
    print(f"\nwrote corrected figure to {out}")


if __name__ == "__main__":
    main()
