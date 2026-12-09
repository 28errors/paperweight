"""Download the RFC corpus.

Why RFCs: they are a large, uniform, freely redistributable body of technical English. Every
document is numbered, immutable, and written to the same house style, which is exactly what a
small model needs: one distribution to learn instead of a shelf of unrelated books.

The index at rfc-index.txt gives the issued numbers, so we do not walk 1..9999 and 404 on the
gaps. Downloads are cached on disk and skipped if present, so this is safe to interrupt.

    python tools/fetch_rfcs.py --limit 200        # try the pipeline
    python tools/fetch_rfcs.py                    # all of them

Politeness: four workers and a small delay. It is a static mirror run by the RFC Editor and
there is no reason to hammer it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "rfc_corpus"
INDEX_URL = "https://www.rfc-editor.org/rfc-index.txt"
UA = "paperweight-corpus/1.0 (student research project)"

_lock = threading.Lock()
_done = 0
_bytes = 0
_failed: list[int] = []


def index_numbers() -> list[int]:
    """Issued RFC numbers, from the published index."""
    cache = DEST / "rfc-index.txt"
    if not cache.exists():
        DEST.mkdir(parents=True, exist_ok=True)
        print("fetching index")
        req = urllib.request.Request(INDEX_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            cache.write_bytes(r.read())
    text = cache.read_text(encoding="utf-8", errors="replace")
    nums = sorted({int(m) for m in re.findall(r"^(\d{4,5})\s", text, re.M)})
    return nums


def one(num: int, delay: float) -> tuple[int, int]:
    f = DEST / f"rfc{num}.txt"
    if f.exists() and f.stat().st_size > 500:
        return num, f.stat().st_size
    url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read()
            f.write_bytes(data)
            time.sleep(delay)
            return num, len(data)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return num, 0
            time.sleep(1.5 * (attempt + 1))
        except Exception:                                      # noqa: BLE001
            time.sleep(1.5 * (attempt + 1))
    return num, -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="stop after this many documents")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--delay", type=float, default=0.08)
    args = ap.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    nums = index_numbers()
    print(f"index lists {len(nums):,} RFCs, newest {nums[-1]}")
    if args.limit:
        # Take from the whole range rather than the oldest 200, so the sample is representative.
        step = max(1, len(nums) // args.limit)
        nums = nums[::step][: args.limit]
        print(f"sampling {len(nums):,} across the range for a pipeline test")

    t0 = time.time()
    global _done, _bytes
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one, n, args.delay): n for n in nums}
        for fut in cf.as_completed(futs):
            num, size = fut.result()
            with _lock:
                _done += 1
                if size > 0:
                    _bytes += size
                elif size < 0:
                    _failed.append(num)
                if _done % 250 == 0 or _done == len(nums):
                    el = time.time() - t0
                    print(f"  {_done:,}/{len(nums):,}  {_bytes / 1e6:,.0f} MB  "
                          f"{_done / el:,.1f}/s  eta {(len(nums) - _done) / max(_done / el, 1) / 60:,.0f} min")

    files = list(DEST.glob("rfc*.txt"))
    total = sum(f.stat().st_size for f in files)
    print(f"\ndone: {len(files):,} files, {total / 1e6:,.1f} MB on disk")
    if _failed:
        print(f"failed: {len(_failed)} ({sorted(_failed)[:10]})")
        sys.exit(1)


if __name__ == "__main__":
    main()
