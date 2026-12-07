# paperweight

A 552,480-parameter language model printed inside a single PDF file.

The weights are on the pages as base64 text. The code that reads them is JavaScript in the
same file, so the document runs the model itself. Wifi off, nothing installed, no server.

**[Try it in your browser](https://28errors.github.io/paperweight/)** runs the same kernel
against the same weights on a normal page, if you would rather not fight a PDF reader.
**[Download paperweight.pdf](pdf/paperweight.pdf)** is the artifact itself, 488 pages, 1.6 MB.

## Using it

Open the PDF, type in the Prompt box, press Enter.

Typing rather than clicking is not laziness. A PDF reader runs no JavaScript on a click. I
tested it, and in Chromium a button's action never fires while a text field's does. So there
is no button, and page one says so instead of offering a control that does nothing.

The document searches 420 passages it printed for itself. If one matches closely enough it
quotes that passage and cites the story and page, so you can turn to that page and check. If
nothing matches it refuses and cites nothing.

Opening the file already shows the matched passage, because retrieval costs a millisecond.
Generating costs about five seconds, so it waits for your Enter.

The line under the quote is the model continuing that passage. Short, sometimes
ungrammatical, and I would not defend it. The quote is the part that cannot be wrong, because
it is copied off the page named beside it.

## What comes back

Real runs, copied from the tool that produces them:

```
"little girl named lily"         story000021 #0  page 111  bm25  5.86  cited
"the little bird could not fly"  story000049 #0  page 139  bm25 11.21  cited
"a boy found a magic box"        story000056 #0  page 146  bm25  8.94  cited
"she was very sad and lonely"    story000104 #1  page 194  bm25 11.04  cited, 28 tokens
"the cat sat on the mat"         3 candidates, none past the gate    refused
"quantum chromodynamics"         0 candidates at all                 refused
```

A cited result gives you the passage, the story and the page, the bm25 score, and the model's
continuation. A refusal gives you the reason and no citation. Ten of these are on the hosted
page with the full quote under each, and every card re-runs its own query, so you can check
that the recorded numbers are what the build still does.

Regenerate them all with `node tools/examples.js out/examples.json`.

## The numbers

Trained from random weights on a laptop CPU. No fine-tune, no distillation, no checkpoint
anyone else made.

- 552,480 parameters, int8, one scale per row
- 2,004 word vocabulary, 256 token context, 3 layers, 6 heads, d_model 96
- 1,600 steps, 26.2M tokens, about 84 minutes on 14 threads
- 18.09 held-out perplexity, 38.5% top-1, against 38.51 for a bigram on the same text
- 574 KiB of base64 across 86 pages, 19,461 bytes of ES5 for the whole kernel

Every number has a command behind it in [RESULTS.md](RESULTS.md). If it is not in that file I
did not measure it and you should not believe it.

## How it is built

Training is PyTorch 2.5.1 on CPU, 14 threads. Inference ships no ML framework at all: the
kernel is 19,461 bytes of hand written ES5, because a PDF reader has no typed arrays to lean
on. Weights are int8 with one scale per row, and that quantisation is the only reason the
whole thing fits in 574 KiB of page text.

Answering is retrieval-augmented generation, small enough to live in a document. BM25 scoring
over an inverted index of 420 passages picks the text and the model only turns that passage
into a sentence. The performance claim is measured rather than assumed, and the numbers above
are the whole of it.

The diagnostics field is the whole observability story on purpose. Every run prints tokens,
candidates, matched score and elapsed milliseconds, so a slow or empty answer explains itself
on the page instead of in a log nobody has.

There is no cloud and nothing distributed here, and that is the argument, not an omission.
Retrieval and generation are function calls in the same process as the reader, so the file is
the deployment.

## What it cannot do

It does not read questions. It continues text it is handed, which is why retrieval answers and
the model only supplies grammar. 7.38% of held-out words fall outside the vocabulary and come
out as blank blocks, which is what being narrow enough to fit costs. Context is 256 tokens,
about 250 words, and extending it needs more data, not a prompt trick.

## Rebuilding it

```
python train/prepare_tinystories.py --max-stories 200000
python train/train.py --run tiny --steps 1600 --batch 64 --ctx 256
python train/export.py --ckpt train/runs/tiny/model.pt
python pdf/build_pdf.py --weights out/weights.js --index out/index.json \
    --fulltext out/fulltext.json
python pdf/verify_pdf.py
```

The build will not emit a PDF that crashes a reader. `verify_pdf.py` runs 16 checks on the
saved file: no open action, no static appearance stream on a writable field, kernel present,
weights decode to the right size and magic number.

To check the shipped bytes run, without opening a viewer:

```
node tools/exec_shipped.js pdf/paperweight.pdf "little girl named lily" 42 ask twice "the dog wanted to play"
```

That pulls the real script out of the PDF, evaluates it against a fake field API, and calls
the entry point the Format handler calls, twice: once as the open event, once as an Enter. It
prints both, so you can see open costs a millisecond and only the keypress generates. I trust
that more than a screenshot, because headless PDF rendering blanks at random and has fooled me.

## Data and licence

TinyStories, by Eldan and Li, MIT licensed. Code is MIT.
