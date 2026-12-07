# paperweight

A 552,480-parameter language model printed inside a single PDF file.

The weights are on the pages, as base64 text. The thing that reads them is JavaScript
inside the same file. Your PDF reader runs it, so a language model works with the wifi off,
nothing installed, and no server anywhere.

### [Download paperweight.pdf](pdf/paperweight.pdf)

488 pages, 1.6 MB. Type a question in the Prompt box, then press Enter.

Enter, not a click, and not because I was lazy. A PDF reader will not run JavaScript on a
click. I tested it: in Chromium a button's action never fires and neither does its mouse-up
handler, while a text field's does. So there is no button to click, and page one says that
instead of offering a control that looks pressable and is not.

## What happens when you press Enter

The document searches 420 passages it printed for itself. If one matches your question well
enough, it quotes that passage and cites the story and page number, so you can turn to it and
check. If nothing matches, it refuses and cites nothing.

The sentence underneath is the model trying to continue the quoted passage. That part is
short and sometimes ungrammatical, and I would not defend it. The quote is the part that
cannot be wrong, because it is copied out of the page named beside it.

## The numbers

I trained it myself, from random weights, on a laptop CPU. No fine-tune, no distillation, no
borrowed checkpoint. 1,600 steps, 26.2M tokens, about 84 minutes on 14 threads.

- 552,480 parameters, int8 quantised with one scale per row
- 2,004 word vocabulary, 256 token context
- 3 layers, 6 heads, d_model 96
- 18.09 held-out perplexity, 38.5% top-1
- a bigram model scores 38.51 on the same text, so it beats counting word pairs
- 86 pages of weight text, 574 KiB of base64
- 19,461 bytes of ES5 for the whole kernel

Every number here has a command behind it in [RESULTS.md](RESULTS.md). If it is not in that
file, I have not measured it and you should not believe it.

## What went wrong on the way

My first version trained on 41 Project Gutenberg novels and wrote word salad. I spent a while
blaming the wrong things: I added layers, which barely helped, and I read a loss-by-position
chart as "it cannot use context" when it was really just an undertrained checkpoint.

The corpus was the problem. Forty-one books written between 700 and 1922 give a model this
size no single distribution to learn. TinyStories was built for models this small. Swapping
corpora and cutting the vocabulary to 2,004 words took held-out perplexity from 86.3 to 18.09
with fewer parameters.

I also reported 4.50 perplexity early on, which was fake. I had trained on one book and held
out the last tenth of that same book, so I was measuring memorisation. Splitting by book made
the number worse, which is what a real measurement does to a fake one.

## Two bugs that took me too long

The document used to crash the reader. Two causes, both mine. I had put a 943 KB script in
`/OpenAction`, which a reader must parse and run before it paints anything. And pikepdf had
silently dropped the `/BBox` from two appearance streams when I set it as an attribute, which
makes them malformed. Removing the open action and asserting the boxes at build time fixed
both. The build now refuses to emit a PDF that would crash a reader.

The other one: I kept drawing buttons. A button widget renders beautifully in Chrome and then
does nothing when clicked, because the click action never fires. Three rebuilds went into
flag combinations before I stopped guessing and wrote a probe that logged which events fire.
That answer is in my notes for good now.

## What it does not do

It cannot read a question. It continues text it is handed, which is why retrieval does the
answering and the model only supplies the grammar.

7.38% of held-out words are outside the 2,004 word vocabulary, so they come out as blank
blocks. That is the price of being narrow enough to fit.

The context is 256 tokens, about 250 words. Extending it is not a prompt trick. It needs far
more data than 190,000 stories.

## Running it

```
python train/prepare_tinystories.py --max-stories 200000
python train/train.py --run tiny --steps 1600 --batch 64 --ctx 256
python train/export.py --ckpt train/runs/tiny/model.pt
python pdf/build_pdf.py --weights out/weights.js --index out/index.json \
    --fulltext out/fulltext.json
python pdf/verify_pdf.py
```

`pdf/verify_pdf.py` is 13 checks against the saved file: no open action, every appearance
stream has a bounding box, the kernel is present, the weight blob decodes to the right size
and starts with the right magic number.

To check the shipped bytes actually run, without opening a viewer:

```
node tools/exec_shipped.js pdf/paperweight.pdf "once upon a time there was a little" 60 go
```

That pulls the real script out of the PDF, evals it with a fake field API, and calls the same
entry point the Format handler calls. If it prints text, the document decoded its own weights
and generated. I trust that more than a screenshot, because headless PDF rendering blanks out
at random and I have been fooled by it.

## Data and licence

TinyStories, by Eldan and Li, MIT licensed. Code is MIT. The passport text printed in the PDF
is public domain and arrived with the model's training data, so the pages are regenerable
from the repo plus that corpus.
