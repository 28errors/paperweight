# paperweight

I put RFC 9110 inside a PDF and made the file answer questions about itself.

You type a question. It finds the right part of the spec, quotes the sentence that answers you,
and tells you the section and page so you can go and check it yourself. If the spec doesn't
cover what you asked, it says so and cites nothing.

There's also a language model in the file. Not trained on nursery stories this time: I pulled
8,946 RFCs off the RFC Editor (524 MB, 101 million tokens), rebuilt the vocabulary from them,
grew the embedding table, and trained a 1,850,368 parameter transformer from scratch on my CPU
for six hours. Press Enter a second time and it carries the cited section on in its own words.

It writes this:

    in addition, this document defines an additional error codes for http requests with
    "version number" as defined in section 3 of rfc 3261[ rfc2616] and section 5 describes
    a mechanism for use with http header

That is recognisably RFC prose and it means nothing at all. It has the register, the hedging,
the cross references to sections that may not exist, and no idea what it is talking about. Which
is why the quoted passage sits underneath it. The model is the interesting part of the artifact,
the quote is the part you can trust.

Try it in the browser: https://28errors.github.io/paperweight/

Download it: pdf/paperweight.pdf, 372 pages, 4.6 MB. Works in the reader with no internet.

Press Enter in the Prompt box to get the quote, which comes back in about five milliseconds.
Press Enter a second time on the same question if you want to see what the model writes instead,
which takes about eleven seconds and is fluent sounding and uninformative. There are no buttons,
because a PDF reader doesn't run javascript on a click. I tested that already :(

## Does it actually work

I wrote 31 questions by hand and 11 that the spec can't answer, then ran all 42.

    questions the spec answers       31
      right section                  26  (84%)
      quote actually answers it      26  (84%)
      both at once                   23  (74%)

    questions it can't answer        11
      correctly refused              11  (100%)
      said no idea to a real one      1  (of the 31)

The refusal number is the one I care about. A tool that guesses is worse than one that admits it
doesn't know, especially when it's supposed to be quoting a standard.


Run it: node eval/docqa_eval.js --verbose
Second set: node eval/docqa_eval.js --holdout

## How it works

The spec gets cut into 585 passages, one per chunk of a section, and each one remembers where it
came from. Search is the BM25 algorithm over an inverted index instead of embeddings, because a
second model won't fit in the file and I wanted the whole thing in one artifact.

Two things made search much better on this document specifically:

- section headings get extra weight, because a question usually names the heading
- words next to each other score as a phrase, so "not found" beats "not" and "found" seperated


The answer is a sentence copied out of the passage, picked by how many of your question's rarer
words it contains. Nothing is generated, so nothing can be invented.

The model is 4 layers, 128 wide, 8 heads, a vocabulary of 8,004 words, trained on 101 million
tokens of RFC text with PyTorch on CPU. Then int8 quantisation, one scale per row, and the bytes
go into the page text as base64 across 286 of the pages. At runtime there's no ML framework at
all, just 22 KB of ES5, because a PDF reader has no typed arrays and I had to write
the matrix maths myself.


## Performance

Finding and quoting takes about five milliseconds. Building the network out of the base64 text
takes 289 ms. Asking the model to write 36 tokens takes about eleven seconds, which is the honest
cost of running 1.85 million parameters in a scripting language with no typed arrays.

No cloud, nothing distributed, no API key and no install. Everything is a function call in the
same process as the reader, so the file IS the deployment.


## Rebuilding

    python tools/fetch_rfcs.py                 # 524 MB of RFC text, cached
    python train/prepare_corpus.py             # vocabulary 8,004, 101M tokens
    python train/train.py --run corpus --steps 7000 --lr 9e-4 --batch 64 --ctx 256 \
        --d-model 128 --n-layer 4 --n-head 8 --data-dir data/corpus
    python train/export.py --ckpt train/runs/corpus/model.pt --out out/weights.js \
        --mode int8 --vocab data/corpus/vocab.json
    python train/build_index_rfc.py
    python pdf/build_pdf.py --weights out/weights.js --index out/index.json \
        --fulltext out/fulltext.json --max-new 36
    python pdf/verify_pdf.py
    bash tools/stage_web.sh
    node eval/docqa_eval.js

verify_pdf.py runs 16 checks on the saved file, and the build refuses to produce a PDF that
would crash a reader, which I added after shipping one that did.

## Licence

The RFC corpus belongs to the IETF and is free to redistribute, which is part of why I used it.
My code is MIT.
