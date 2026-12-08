# paperweight

A 552,480 parameter language model printed inside a single PDF file.

The weights are on the pages as base64 text. The code that reads them is JavaScript in the
same file, so the document runs the model itself. Wifi off, nothing installed, no server.

**[Try it in your browser](https://28errors.github.io/paperweight/)** runs the same kernel
against the same weights on a normal page, if you would rather not use a PDF reader.
**[Download paperweight.pdf](pdf/paperweight.pdf)** is the pdf the model lives in itself, 488 pages, 1.6 MB.

Training was on my Laptop , PyTorch 2.5.1 on my CPU, 14 threads. Inference ships no ML framework at all: the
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

It does not read questions. It continues text it is living on, which is why retrieval answers and
the model only brings back grammar :/ 7.38% of words fall outside the vocabulary and come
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


## Data and licence

TinyStories, by Eldan and Li, MIT licensed. Code is MIT.
