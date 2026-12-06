#!/usr/bin/env python3
"""How much of the corpus did each run actually see?

get_batch samples random offsets with replacement, so a "step" is a fresh random
window rather than a walk through the data. tokens_seen counts every window drawn,
including repeats, which means epochs = tokens_seen / corpus_size is an UPPER bound
on coverage. When epochs is well above 1 the model is memorising offsets it has
already seen, which is what v4 did.

This exists because the earlier plan of "same steps, more data" does not silently
fix the ratio: steps and tokens_seen are the same number regardless of corpus size.
"""
from __future__ import annotations

BATCH, CTX = 64, 256
TOK_PER_STEP = BATCH * CTX

RUNS = {
    "v4 (2.05M corpus)": dict(corpus=2_052_807, steps=20_000, params=744_480,
                              sec_per_step=2.41),
    "v5 (6.19M corpus)": dict(corpus=6_191_034, steps=26_000, params=936_000,
                              sec_per_step=3.14),
}


def main() -> None:
    print(f"tokens per step = {BATCH} x {CTX} = {TOK_PER_STEP:,}\n")

    for name, r in RUNS.items():
        seen = r["steps"] * TOK_PER_STEP
        epochs = seen / r["corpus"]
        ratio = seen / r["params"]
        hours = r["steps"] * r["sec_per_step"] / 3600
        print(f"{name}")
        print(f"  tokens seen    {seen:>12,}")
        print(f"  corpus         {r['corpus']:>12,} tokens")
        print(f"  epochs         {epochs:>12.1f}   (>1 = repeats, memorisation risk)")
        print(f"  tokens/param   {ratio:>12.0f}   (Chinchilla ~20)")
        print(f"  wall clock     {hours:>12.1f} h")
        print()

    params = RUNS["v5 (6.19M corpus)"]["params"]
    optimal = params * 20
    print(f"Chinchilla-optimal spend for {params:,} params: "
          f"{optimal/1e6:.1f}M tokens = {int(optimal/TOK_PER_STEP):,} steps")
    print()
    print("v5 corpus 6.19M tokens. Steps for a given number of epochs:")
    corpus = 6_191_034
    sec = RUNS["v5 (6.19M corpus)"]["sec_per_step"]
    for ep in (2, 3, 4, 5, 6, 8):
        steps = int(corpus * ep / TOK_PER_STEP)
        print(f"  {ep:>2} epochs  {steps:>6,} steps  ~{steps*sec/3600:>5.1f} h")


if __name__ == "__main__":
    main()
