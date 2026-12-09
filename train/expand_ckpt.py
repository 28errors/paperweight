"""Grow the trained model's embedding table to fit the expanded vocabulary.

The checkpoint has 2004 rows and the new vocabulary has 4000. The first 2004 rows mean the same
words in both, because prepare_rfc.py kept the old ids at the front, so they are copied across
and keep everything the model learned. The new rows start at the usual 0.02 init and get trained
during the fine-tune.

This is why the model does not have to be retrained from scratch: the words it already knows
keep their embeddings, and only the HTTP-specific additions are new.

Writes train/runs/<run>/last.pt with step 0, so `train.py --resume` continues from here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from model import Config, TinyGPT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", default="tiny")
    ap.add_argument("--to-run", default="rfc")
    ap.add_argument("--vocab", default="data/tokenized_rfc/vocab.json")
    args = ap.parse_args()

    src = torch.load(ROOT / "train" / "runs" / args.from_run / "model.pt",
                     map_location="cpu", weights_only=False)
    old_cfg = src["cfg"]
    old = TinyGPT(Config(**old_cfg))
    old.load_state_dict(src["state"])
    old_rows = old_cfg["vocab_size"]

    import json
    vocab = json.loads((ROOT / args.vocab).read_text(encoding="utf-8"))
    new_rows = len(vocab["itos"])
    if new_rows < old_rows:
        raise SystemExit(f"vocabulary shrank: {old_rows} -> {new_rows}")

    cfg = Config(**{**old_cfg, "vocab_size": new_rows})
    new = TinyGPT(cfg)
    state = new.state_dict()

    state["tok_emb"][:old_rows] = old.state_dict()["tok_emb"]
    for name, tensor in old.state_dict().items():
        if name != "tok_emb":
            state[name] = tensor.clone()
    new.load_state_dict(state)

    out_dir = ROOT / "train" / "runs" / args.to_run
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": new.state_dict(), "step": 0, "val_loss": float("inf"),
                "cfg": cfg.__dict__}, out_dir / "last.pt")

    print(json.dumps({
        "from": f"train/runs/{args.from_run}/model.pt",
        "to": f"train/runs/{args.to_run}/last.pt",
        "vocab": f"{old_rows} -> {new_rows}",
        "n_params": new.n_params(),
        "note": "first rows copied, new rows random at 0.02",
    }, indent=1))


if __name__ == "__main__":
    main()
