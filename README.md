# paperweight

A language model that lives inside a PDF file.

You open the PDF, type a few words into a text field, and the document finishes
the sentence for you. Nothing calls home. There is no server, no API key, no
model download. The weights are printed on the pages as base64 text and the
inference code is JavaScript embedded in the same file, so the PDF reader does
all the work.

It is small. About 110,000 parameters, trained from scratch on one book.

## What it actually is

A character level transformer. Two layers, four attention heads, 64 dimensional
embeddings, 128 token context window. It reads one character at a time and
predicts the next one.

The interesting part is not the model. The interesting part is where it runs.
PDF readers from Adobe will execute JavaScript that is embedded in a document.
That JavaScript can read the base64 text sitting in the document body, decode it
into numbers, and run a full transformer forward pass on it. So the PDF is not a
container for a model, it is the model.

## How the weights are stored

The trained checkpoint is 443 KB of float32. That is too much to print. Each
tensor is quantised to signed 8 bit integers with one scale factor per tensor,
which brings the whole model to 111 KB. That gets base64 encoded and printed as
text at the back of the document. It works out to about 42 pages of characters,
which is a nice thing to flip through.

The blob starts with a manifest. Every tensor name, its row count and its column
count is written before the weights, and the JavaScript reads that manifest
instead of hardcoding offsets. That means the Python exporter can change the
layout without touching the JavaScript loader.

## Why the JavaScript is written like 2009

Adobe's engine is old. It has no `let`, no arrow functions, no template literals,
no `atob`, and in some builds no `console`. So the kernel file is ES5, and the
base64 decoder is hand written, about thirty lines of shift and mask.

I also wrote it that way for a second reason. The same file runs in a browser
unchanged, which means I can test it under Node against the PyTorch model without
opening Acrobat. There is a parity script that feeds the same prompt through both
implementations and compares the output logits.

## Files

```
train/prepare.py    turn the source text into id arrays and a vocabulary
train/model.py      the transformer, written to be easy to reimplement in JS
train/train.py      training loop, cosine schedule, checkpoints, json logs
train/export.py     int8 quantisation and the binary blob format
out/kernel.js       the inference engine, ES5, no dependencies
out/weights.js      the quantised weights as a base64 string literal
pdf/build_pdf.py    assemble the pdf: pages of weights plus a form plus the script
web/index.html      the same kernel in a browser, for when you do not have Acrobat
eval/parity.py      run one prompt through pytorch and through node, diff the logits
eval/evaluate.py    held out perplexity and top 1 accuracy against a bigram baseline
```

`out/` is generated. If you want to rebuild it, run the train script, then the
export script, then the pdf builder.

## Running it

The browser version needs nothing:

```
python -m http.server -d web 8000
```

then open `localhost:8000`. It loads `weights.js` and `kernel.js` as normal
scripts and talks to no one.

The PDF version needs Adobe Acrobat Reader or Acrobat Pro. Chrome, Firefox and
pdf.js do not run JavaScript inside PDFs at all, so the form will just sit there
being a form. That is a limitation of the format, not a bug I can fix.

## What it does not do

- It does not understand sentences. It predicts characters.
- The context window is 128 characters. It forgets things quickly.
- It was trained on one book, *Alice's Adventures in Wonderland* from Project
  Gutenberg, which is public domain. So it writes like a Victorian children's
  novel and nothing else.
- No OCR, no multi language, no chat. One text field, one completion.
- Inference is slow compared to anything native because it is JavaScript in a PDF
  reader. There are no typed arrays in Acrobat, so the matmuls are plain arrays
  of doubles.

## Honest status

Training and the browser build work. The PDF builds. The parity test currently
fails: logits from the JavaScript kernel disagree with PyTorch by up to 0.9 in
absolute terms, and the two implementations pick a different character at the
argmax for some prompts. Something in the port is wrong and I have not found it
yet. Until that number is under 1e-4 the PDF's output should be treated as
broken, not as a demo.

I would rather write that down than pretend otherwise.
