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

## Still true, and still bad

- Even at 364 K parameters this is small. It will write plausible nineteenth
  century prose and nothing else, and it will lose the thread inside a sentence.
- 40,000 steps is about 10 hours on four CPU threads. That is the wall, not the
  plan.
- The PDF's JavaScript interpreter is slower than Chrome's. Speed reported from
  the browser is an upper bound on what the PDF will feel like.
