# Sizing: what actually fits in a printable PDF

The constraint on this project is not VRAM or wall clock. It is how many A4 pages
of base64 we are willing to print, because the weights *are* the document.

Measured with `tools/size_report.py`, at 92 characters per line and 100 lines per
page:

| d_model | layers | ctx | params | base64 | pages | tokens/param at 40k steps |
|---|---|---|---|---|---|---|
| 96 | 3 | 256 | 364,032 | 474 KiB | 53 | 1,350 |
| 128 | 4 | 256 | 831,104 | 1,082 KiB | 120 | 591 |
| 128 | 6 | 256 | 1,227,648 | 1,598 KiB | 178 | 400 |
| 160 | 4 | 256 | 1,284,640 | 1,673 KiB | 186 | 383 |
| 192 | 4 | 256 | 1,836,480 | 2,391 KiB | 266 | 268 |

## The finding that changed the plan

Chinchilla's rule of thumb is about 20 training tokens per parameter. At 40,000
steps of batch 48 and context 256, this run sees 492 M tokens. Against a 364 K
parameter model that is **1,350 tokens per parameter**, roughly 67 times past the
point where extra steps stop paying.

So v2 is not data starved. It is parameter starved, by two orders of magnitude.
Adding steps at that size buys almost nothing; adding parameters is the only
lever left that is cheap.

## The choice

`d=128, 4 layers, 8 heads, ctx=256`, 831,104 parameters, about 120 pages of
weight text. That is 2.3 times the capacity for 2.3 times the pages, and 120
pages is a more interesting artefact than 53 anyway. It trains in about 25 hours
on four CPU threads.

Going further is possible and probably better for text quality, but 266 pages of
base64 printed in a PDF stops being a document and becomes a stunt. 120 is the
point where both readings still hold.

## What this does not fix

Parameter count is not the only thing wrong at this size. The vocabulary is
characters, so a 256 character context is about 45 words, which is not enough to
hold an argument. A word-level tokeniser would buy roughly four times the context
for the same parameter count, at the cost of a real tokeniser in the PDF's
JavaScript. That is the next thing worth doing if this continues.
