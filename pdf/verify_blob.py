"""Round-trip a weights.js file: decode the base64, walk the manifest, check limits.

Runs without torch, so CI can do it in seconds. This is the cheap check that the
committed blob is not corrupt and that its own header agrees with its own contents.
"""
from __future__ import annotations

import base64
import re
import struct
import sys
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "out/weights.js")
    src = path.read_text(encoding="utf-8")
    master = re.search(r"PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'", src)
    if not master:
        sys.exit(f"FAIL: no PPW_B64 literal in {path}")
    blob = base64.b64decode(master.group(1))

    magic, version, vocab_n, n_tensor = struct.unpack_from("<4sBHH", blob, 0)
    if magic != b"PPW1":
        sys.exit(f"FAIL: bad magic {magic!r}")
    # 4 magic + 1 version + 2 vocab_n + 2 n_tensor = 9 bytes, then 6 u16 config.
    off = struct.calcsize("<4sBHH")
    n_layer, n_head, d_model, ctx, ffn, dtype_flag = struct.unpack_from("<6H", blob, off)
    off += 12

    # version 2 added a per-token is_word flag byte before the token bytes.
    vocab, flags = [], []
    for _ in range(vocab_n):
        (n,) = struct.unpack_from("<B", blob, off)
        off += 1
        if version >= 2:
            (flag,) = struct.unpack_from("<B", blob, off)
            off += 1
            flags.append(flag)
        else:
            flags.append(0)
        vocab.append(blob[off:off + n].decode("utf-8"))
        off += n

    manifest = []
    for _ in range(n_tensor):
        (n,) = struct.unpack_from("<B", blob, off)
        off += 1
        name = blob[off:off + n].decode("ascii")
        off += n
        rows, cols, n_scale = struct.unpack_from("<III", blob, off)
        off += 12
        manifest.append((name, rows, cols, n_scale))

    total_scales = sum(t[3] for t in manifest)
    scales = struct.unpack_from(f"<{total_scales}f", blob, off)
    off += 4 * total_scales

    dtype = "f4" if dtype_flag == 1 else "i1"
    itemsize = 4 if dtype == "f4" else 1
    expected = sum(t[1] * t[2] * itemsize for t in manifest)
    actual = len(blob) - off
    if expected != actual:
        sys.exit(f"FAIL: manifest says {expected} weight bytes, blob has {actual}")

    # Every scale must be finite and positive, or the dequantised weights are NaN.
    bad = [s for s in scales if not (s > 0 and s < 1e6)]
    if bad:
        sys.exit(f"FAIL: {len(bad)} unusable scale factors, first {bad[0]}")

    print(f"PASS {path.name}: {len(blob):,} bytes, v{version}, {n_tensor} tensors, "
          f"vocab {vocab_n} ({sum(flags)} words), d_model {d_model}, "
          f"layers {n_layer}, ctx {ctx}, dtype {dtype}, {total_scales} scales")


if __name__ == "__main__":
    main()
