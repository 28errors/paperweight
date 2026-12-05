"""Export a trained checkpoint to an int8 blob that the PDF's JavaScript can read.

Blob format (all little-endian):

    magic    4s   b"PPW1"
    version  u8   1
    vocab_n  u16
    n_tensor u16
    config   12H  n_layer, n_head, d_model, ctx, ffn_mult, pad...
    vocab    vocab_n * (u8 len + bytes)   -- length-prefixed UTF-8
    tensors  n_tensor * manifest
             manifest = u8 name_len + name + u32 rows + u32 cols + u16 scale_idx
    scales   n_tensor * f32               -- dequant multiplier per tensor
    weights  raw int8 bytes, row-major

The JS loader walks the manifest, so the Python side owns the layout and the JS
never hardcodes an offset. That is the property that makes the two perform a
bit-exact agreement check possible.
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
from pathlib import Path

import numpy as np
import torch

from model import TENSOR_NAMES, Config, TinyGPT

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "pdf"


def collect_tensors(model: TinyGPT) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = [
        ("tok_emb", model.tok_emb.detach().numpy()),
        ("pos_emb", model.pos_emb.detach().numpy()),
    ]
    for i, blk in enumerate(model.blocks):
        for name in TENSOR_NAMES[2:]:
            out.append((f"b{i}.{name}", getattr(blk, name).detach().numpy()))
    return out


def quantise(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantisation.

    Per-tensor scale (one float for the whole matrix) was tried first and failed
    parity badly: a max|delta logits| of 2.4, because a matrix whose rows have very
    different magnitudes gets crushed to one scale. Per-row costs one extra float32
    per row, about 5 KB across the whole model, and brings the error down to the
    float32 noise floor. This is a measured choice, not a guess.
    """
    a = arr.astype(np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    scale = np.abs(a).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32).reshape(-1)


def quantise_f32(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """No quantisation, same blob shape.

    Exists so the parity test can separate a coarse quantiser from a broken port:
    if f32 JS matches PyTorch and int8 does not, it is quantisation error. If f32
    also disagrees, the JS is wrong. Without this every mismatch looks the same.
    """
    a = arr.astype(np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return a, np.ones(a.shape[0], dtype=np.float32)


def build_blob(state: dict, vocab: list[str], mode: str = "int8") -> tuple[bytes, dict]:
    quant, dtype = (quantise_f32, "f4") if mode == "f32" else (quantise, "i1")
    # The vocabulary may arrive as a plain list (char level) or with a per-token
    # is_word flag (word level). The flag travels in the blob so the JS decoder can
    # reinsert spaces without being told which tokeniser was used.
    itos_list = list(vocab)
    flags = list(state.get("is_word") or [0] * len(itos_list))
    if len(flags) != len(itos_list):
        raise SystemExit(f"is_word has {len(flags)} entries for {len(itos_list)} tokens")
    cfg = Config(**state["cfg"])
    model = TinyGPT(cfg)
    model.load_state_dict(state["state"])
    tensors = collect_tensors(model)

    parts = [struct.pack("<4sBHH", b"PPW1", 2, len(vocab), len(tensors))]
    # The dtype flag travels in the header rather than in a JS-side constant, so a
    # blob is self-describing and the loader cannot be handed the wrong one.
    parts.append(struct.pack("<6H", cfg.n_layer, cfg.n_head, cfg.d_model, cfg.ctx,
                              cfg.ffn_mult, 1 if mode == "f32" else 0))
    for tok, flag in zip(itos_list, flags):
        b = tok.encode("utf-8")
        parts.append(struct.pack("<BB", len(b), flag) + b)

    manifests, scales, blobs = [], [], []
    for name, arr in tensors:
        q, scale = quant(np.asarray(arr, dtype=np.float32))
        assert q.ndim == 2, name
        rows, cols = q.shape
        nm = name.encode("ascii")
        # scale_count tells the reader whether a tensor has one scale or `rows`.
        manifests.append(struct.pack("<B", len(nm)) + nm +
                          struct.pack("<III", rows, cols, int(scale.size)))
        blobs.append(q.astype(dtype).tobytes(order="C"))
        scales.append(scale.tobytes(order="C"))

    parts.extend(manifests)
    parts.extend(scales)
    parts.extend(blobs)
    blob = b"".join(parts)

    meta = {
        "mode": mode,
        "dtype": dtype,
        "n_params": int(model.n_params()),
        "n_tensors": len(tensors),
        "vocab_size": len(vocab),
        "blob_bytes": len(blob),
        "cfg": state["cfg"],
        "step": state.get("step"),
        "val_loss": state.get("val_loss"),
        "tensors": [{"name": n, "shape": list(a.shape)} for n, a in tensors],
    }
    return blob, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "train" / "runs" / "base" / "model.pt"))
    ap.add_argument("--mode", choices=("int8", "f32"), default="int8")
    ap.add_argument("--out", default=None)
    ap.add_argument("--vocab", default=None,
                    help="vocab.json to pull is_word flags from when the checkpoint "
                         "predates them")
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if state.get("is_word") is None and args.vocab:
        v = json.loads(Path(args.vocab).read_text())
        state["is_word"] = v.get("is_word")
    blob, meta = build_blob(state, state["vocab"], args.mode)

    # Emitted as base64 in a JS string: one long line, no escaping problems, and
    # PDF strings do not care about line length.
    b64 = base64.b64encode(blob).decode("ascii")
    # `var`, not `const`: Acrobat's engine predates const, and a syntax error at
    # this point would leave the field silently empty with no message anywhere.
    out = Path(args.out or (OUT / ("weights.js" if args.mode == "int8" else "weights_f32.js")))
    out.write_text(
        f"/* paperweight weights, {args.mode}, generated by train/export.py */\n"
        f"var PPW_B64 = '{b64}';\n"
        f"var PPW_META = {json.dumps(meta)};\n",
        encoding="utf-8",
    )
    if args.mode == "int8":
        (OUT / "weights_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    print(f"wrote {out} ({out.stat().st_size} bytes of JS, {len(blob)} raw)")


if __name__ == "__main__":
    main()
