# What works, what does not, and the numbers behind each

Rewritten because the first version of this file was too kind to itself.

## The failure that started this

The first model was trained on one book, 144,000 characters, and held out the last
10 percent of that same book. It reported perplexity 4.50 and looked fine. It was
not fine. Generation produced `" in the door two a the three was now the"`, and the
model had memorised the book rather than learned English: training loss fell to
0.66 while validation loss climbed from 1.51 to 2.12.

Three things were wrong, and all three were mine:

1. **Too little data.** 144 K characters is about 25,000 words. Nothing serious
   learns a language from that.
2. **A leaking split.** An offset split is not a holdout. The last tenth of a
   novel shares characters, style and often scenes with the first nine tenths.
   Reporting perplexity on it measures memorisation with extra steps.
3. **Greedy-only decoding.** `argmax` at every step locks into a cycle. Even a
   decent model writes `the three was now the three was now` when generated
   greedily.

## The fix

- 10 public domain books from Project Gutenberg, 9.24 M characters after
  normalisation, 64 times more data.
- **Split by book.** `pg98` and `pg74` are never in the training set at all. Every
  validation number below is prose the model has not seen.
- Model grown to 3 layers, `d=96`, 6 heads, 256 character context, 364,032
  parameters. Still small, but 3.3 times bigger.
- Temperature sampling with top-k, so the demo does not loop.

## Numbers

Baseline, so there is something to beat. A bigram count model and the v1 model both
scored on the v1 holdout, which is the leaking split, so they are not comparable
with what follows. Both are kept in `train/runs/` for exactly that reason.

| run | data | split | params | val ppl | val top1 |
|---|---|---|---|---|---|
| bigram | 144 K chars | offset (leaky) | 1,681 | 10.35 | 0.308 |
| v1 | 144 K chars | offset (leaky) | 110,784 | 4.50 | 0.562 |
| v2 | 9.24 M chars | **by book** | 364,032 | see below | see below |

v2 is still training. Progress on the held-out books, as it comes in:

| step | train loss | val loss | val ppl | val top1 |
|---|---|---|---|---|
| 1,000 | 1.930 | 1.898 | 6.674 | 0.428 |
| 2,000 | 1.516 | 1.562 | 4.770 | 0.523 |
| 3,000 | 1.400 | 1.483 | 4.405 | 0.546 |

Read those two loss columns together. They are within 0.1 of each other and moving
together, which is what the by-book split was for. The v1 gap at the same point was
already reversing.

## Where it actually landed (current)

Everything above is the history of how it went wrong. This is what ships now.

- **552,480 parameters**, trained on **190,000 TinyStories** (42.5 M tokens), split by story with
  9,997 held out. Story split, not book split, because TinyStories has no books.
- **18.09 held-out perplexity** against a bigram count model at **38.51** on the same 2.1 M-token
  slice. Top-1 **38.5%**.
- The corpus was the real problem, not the architecture. The 936,480-parameter Gutenberg model
  reached 86.3 perplexity and wrote word salad. Same architecture, different data, fewer parameters:
  86.3 to 18.09.
- The shipped PDF is **8,090 pages, 9,229,016 bytes**, with 86 pages of int8 weights and 8,000 of the
  training stories printed after them.
- Parity against PyTorch: **6.34e-06** max absolute logit difference across 8 prompts, 0 failures.
- Retrieval: 420 passages, BM25, citations carry a real PDF page number from `page_map.json`.

## Still true, and still bad

- A 552,480-parameter model writes short children's prose. It does not reason, and it cannot read a
  question. The continuation under each citation is the weak half of the demo and is labelled as such.
- **7.38%** of held-out tokens fall outside the 2,004-word vocabulary and render as blank blocks.
- Context is 256 tokens, about 250 words. Extending it is not a prompt trick, it needs far more data.
- Evaluation scripts `eval/generate.py` and `eval/quality.py` still char-tokenise their prompts, so on
  a word-level model they measure `<unk>` ids and report numbers that mean nothing. They are marked
  broken in `RESULTS.md` rather than left to produce plausible output.
- Acrobat has no typed arrays, so inference is slow by native standards.
- The PDF's JavaScript interpreter is slower than Chrome's, so speed measured in a browser is a lower
  bound on how slow the PDF feels, not an upper one. That sentence used to say the opposite.
