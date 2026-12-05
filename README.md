# paperweight

A language model that lives inside a PDF file.

You open the PDF, type a few words into a text field, and the document finishes
the sentence for you. Nothing calls home. There is no server, no API key, no
model download. The weights are printed on the pages as base64 text and the
inference code is JavaScript embedded in the same file, so the PDF reader does
all the work.

It is small. 110,784 parameters, trained from scratch on one book.

## What it actually is

A character level transformer. Two layers, four attention heads, 64 dimensional
embeddings, 128 token context window. It reads one character at a time and
predicts the next one.

The interesting part is not the model. The interesting part is where it runs.
PDF readers from Adobe will execute JavaScript that is embedded in a document.
That JavaScript can read the base64 text sitting in the document body, decode it
into numbers, and run a full transformer forward pass on it. So the PDF is not a
container for a model, it is the model.

## Measured, not claimed

Trained for 8,000 steps at batch 64 on CPU, held out on the last 10% of the book.

| | params | val loss | val ppl | top 1 |
|---|---|---|---|---|
| bigram count model | 1,681 | 2.337 | 10.35 | 30.8% |
| this model | 110,784 | 1.505 | 4.50 | 56.2% |

Perplexity is 0.435 times the bigram baseline and top 1 accuracy improves by
about 25 points. The bigram model is there on purpose. Without it a small
language model looks fine in isolation, and the point of keeping a baseline is
that you have to beat something.

Two things worth saying about that number. The checkpoint used is from step 2,000,
not from the end of the run. By step 8,000 the validation loss had climbed to 2.12
while training loss kept falling to 0.66, so the model was memorising the book. The
training script saves the best validation checkpoint and keeps the rest in
`metrics.jsonl`, which is why the reported figure is 1.505 and not the final one.
The fix, rather than cherry picking the checkpoint, is more data: 144,000
characters is far too little for even a model this small.

Speed, measured in Chrome on the int8 weights: 60 characters in 507 ms, 8.5 ms
per character. Inside the PDF it is the same code path on an older interpreter,
so expect it to be slower there.

## How the weights are stored

The float32 checkpoint is 443 KB. That is too much text to print. Each tensor is
quantised to signed 8 bit integers and packed with one scale per row, which brings
the model to 111 KB, about 155 KB once base64 encoded. Printed at 92 characters
per line that is 1,693 lines, or 18 A4 pages with the cover and the form.

One scale per tensor was tried first and it failed. The largest row in a matrix
crushed the small ones toward zero and the logits drifted by up to 2.4. One scale
per row costs about 5 KB across the whole model and brought that error down to
0.15. That is still far above float32 noise, so the honest gate is not logit
equality, it is whether the generated characters still match.

The blob starts with a manifest. Every tensor name, its row and column counts, and
how many scales it carries are written before the weights, and the JavaScript
reads that manifest instead of hardcoding offsets. That means the Python exporter
can change the layout without touching the JavaScript loader.

## Why the JavaScript is written like 2009

Adobe's engine is old. It has no `let`, no arrow functions, no template literals,
no `atob`, and in some builds no `console`. So the kernel file is ES5, and the
base64 decoder is hand written, about thirty lines of shift and mask.

I wrote it that way for a second reason too. The same file runs in a browser
unchanged, which means it can be tested under Node against PyTorch without opening
Acrobat.

## Does the port actually match the model

Three separate checks, because "it builds" proves nothing.

`out/weights_f32.js` is an unquantised export in the same blob format. Feeding
that through the JavaScript gives a max absolute logit difference of 1.35e-05
against PyTorch. So the forward pass, the causal mask, the fused QKV split and the
tied output head are all correct.

`eval/generate.py` compares greedy generation from the int8 weights against the
float32 checkpoint. 4 of 6 prompts come out character for character identical and
overall agreement is 92.8%. The two that diverge do so partway through, which is
what quantisation noise accumulating one token at a time looks like.

`out/pdf_script_run.js` extracts the /AA/Open stream from the built PDF and runs it
under Node against a stub of Acrobat's field API. That is the shipped byte stream,
not a copy. It prints:

```
diag            : tokens=40  ctx=128  d_model=64  layers=2  ms=288
completion      : " the white rabbit was a little birds an "
```

So the document on disk decoded its own weights and generated from them.

## Files

```
train/prepare.py       turn the source text into id arrays and a vocabulary
train/model.py         the transformer, written to be easy to reimplement in js
train/train.py         training loop, cosine schedule, checkpoints, json logs
train/export.py        int8 and float32 quantisation, the blob format
out/kernel.js          the inference engine, es5, no dependencies
out/weights.js         the int8 weights as a base64 string literal
out/weights_f32.js     the same thing unquantised, for the parity test
out/parity_run.js      node driver that prints logits for one prompt
out/gen_run.js         node driver that prints one greedy completion
out/pdf_script_run.js  executes the script extracted from the built pdf
pdf/build_pdf.py       weight pages, form fields, embedded script
pdf/verify_pdf.py      structural checks plus a byte for byte blob round trip
web/index.html         the same kernel in a browser
eval/parity.py         logit comparison, float32 weights, passes at 1e-5
eval/generate.py       character comparison with int8 weights
eval/evaluate.py       perplexity and top 1 against the bigram baseline
```

`out/` and the built PDF are generated. Rebuild with the export script, then the
pdf builder.

## Running it

The browser version needs nothing:

```
python -m http.server -d web 8000
```

then open `localhost:8000`. It loads `weights.js` and `kernel.js` as ordinary
scripts and talks to no one.

There is a hosted copy at **https://28errors.github.io/paperweight/** which is the
same three files served by GitHub Pages. Nothing runs on the server: the weights
are downloaded once and the forward pass happens in the visitor's browser, so
hosting it costs nothing and cannot leak what anyone types.

The PDF version needs Adobe Acrobat Reader or Acrobat Pro. Chrome, Firefox and
pdf.js do not run JavaScript inside PDFs at all, so the form will just sit there
being a form. That is a limitation of the format, not a bug I can fix.

## What it does not do

- It does not understand sentences. It predicts characters, and 128 characters of
  context is not enough to hold a paragraph.
- It was trained on one book, *Alice's Adventures in Wonderland* from Project
  Gutenberg, which is public domain. So it writes like a Victorian children's
  novel and nothing else. Ask it about the weather and it will write about
  rabbits.
- No OCR, no multi language, no chat, no multiple documents. One text field, one
  completion.
- Inference is slow by native standards because it is JavaScript inside a PDF
  reader. Acrobat has no typed arrays, so every matmul is a plain array of
  doubles.
- There is no sampling, only greedy decoding. The kernel takes a temperature
  argument but I have not tested anything except the default.
