"""Sizing exercise: what fits in a printable PDF, and what it costs in pages.

The constraint is not VRAM, it is how many A4 pages of base64 we are willing to
print. This prints the tradeoff so a model size can be chosen from evidence.
"""


def count(d: int, ctx: int, n_layer: int, ffn: int = 4, vocab: int = 41) -> int:
    return (vocab * d                                           # tok_emb, tied head
            + ctx * d                                           # pos_emb
            + n_layer * (2 * d                                  # ln1 w+b
                         + 3 * d * d + 3 * d                    # fused qkv
                         + d * d + d                            # proj
                         + 2 * d                                # ln2
                         + ffn * d * d + ffn * d                # ff1
                         + d * ffn * d + d))                    # ff2


CHARS_PER_LINE = 92
LINES_PER_PAGE = 100


def report():
    tokens_seen = 40000 * 48 * 256
    print(f"{'d':>4} {'L':>2} {'ctx':>4} {'params':>10} {'b64 KiB':>8} "
          f"{'pages':>6} {'tok/param':>10} {'h @40k':>7}")
    for d, n_layer, ctx in [(96, 3, 256), (128, 4, 256), (160, 4, 256),
                             (128, 6, 256), (192, 4, 256)]:
        p = count(d, ctx, n_layer)
        b64 = p * 4 / 3
        pages = b64 / (CHARS_PER_LINE * LINES_PER_PAGE)
        sec_per_step = 0.95 * (d / 96) ** 2 * (n_layer / 3)
        print(f"{d:>4} {n_layer:>2} {ctx:>4} {p:>10,} {b64/1024:>8.0f} "
              f"{pages:>6.0f} {tokens_seen/p:>10.0f} {sec_per_step*40000/3600:>7.1f}")

    print("\nchinchilla-ish optimum is about 20 tokens per parameter, so every row")
    print("above is far on the parameter-starved side. More parameters is the")
    print("cheapest win available until the page count becomes silly.")


if __name__ == "__main__":
    report()
