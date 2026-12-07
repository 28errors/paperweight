# paperweight

A 552,480-parameter language model stuffed inside a single PDF file.

Open the PDF and the weights are printed on the pages as text. The thing that reads those
weights is JavaScript inside the same file. Your PDF reader runs it, which means a language
model works with the wifi switched off, with nothing installed, and with no server anywhere.

### [Download paperweight.pdf](pdf/paperweight.pdf)

488 pages. 1.6 MB. Type a question in the Prompt box and press Enter.

That is the whole interaction, and the Enter key is not a convenience: **a PDF reader
cannot run JavaScript on a click**, so a button is impossible. I tested it. In Chromium,
a button's `/A` action never fires and neither does its `/AA /U`, while a text field's
`/AA /F` does. So the document is triggered by committing the Prompt field, and page 1
says so in plain words rather than offering a control that looks pressable and is not.

They also run in the browser: Chromium's PDF engine (PDFium) and Firefox's (pdf.js) both
execute the script inside the file, and the trigger is a text field action, which is the one
kind PDFium honours.

Every number in this file is produced by a command in [RESULTS.md](RESULTS.md), including
the ones that make the project look worse. If a claim is not in there, it is not measured.

The model is 552,480 parameters, trained from scratch on 190,000 TinyStories, and 400 of
those stories are printed across the pages of the same document. That matters more than it
sounds: the text you can read is text the model was trained on, so any sentence it writes
can be held against the page in front of you.

```
"once upon a time there was a little"

girl named lucy. she was so excited to explore her garden. every day her mum would
take a walk in the park. she wanted to help her mommy, but she couldn't wait to play
with her toys. but suddenly, she heard a loud noise and said, "what's wrong?"
```

That is a real completion from the shipped file. The prompt itself is a common opening and
appears in the printed stories 226 times, so on its own it proves nothing. What I actually
checked is the longest verbatim run of the continuation that appears anywhere in those 400
stories: seven words, "girl named lucy. she was so excited". The rest is composed. Seven
words is a plausible collision in a corpus this repetitive, which is exactly why I measured
it instead of claiming it.

## What went wrong before it worked

My first version trained on 41 Project Gutenberg novels, from Beowulf in translation to
Ulysses, and it wrote word salad. I spent a while blaming the wrong things. I added depth,
which improved the loss slightly and did nothing for the prose. I measured loss by position
in the context window, found the model was sharpest after 32 to 64 tokens, and read that as
"it cannot use context" when it was really just an undertrained checkpoint.

The corpus was the problem the whole time. Forty-one books written between 700 and 1922, in
completely different registers, give a model this size no single distribution to learn.
Switching to TinyStories, which was built for models this small, and cutting the vocabulary
to 2,004 words, moved held-out perplexity from 86.3 to 18.09 with fewer parameters and the
same compute.

That is the finding I would defend in an interview. It was not an architecture problem, and
the two things I tried before testing the data were both wrong.

---

## Why I built it

I wanted a constraint that was impossible rather than convenient. Anyone can call an API.
"Make a language model run with no server, no package manager and no network" forces you to
deal with quantisation, a hand-rolled binary format, and a numerical comparison across two
languages. None of that can be faked.

What surprised me is how much of the work was about the file rather than the model. I spent
more time on the page budget and on decoding floats by hand than on attention. The part I am
actually proud of is that the PDF's own script prints its own output from its own weights
when you pull it out and run it.

## What it does

Two pieces, and they come apart cleanly.

The first is retrieval. A 420-passage search index over the same stories the model trained
on gets printed into the PDF next to the weights. Ask a question, it scores every passage,
picks the best one, and names the page. When nothing matches it says so instead of guessing.

The second is generation. The transformer continues whatever passage it was handed. The
passage carries the content. The model only supplies the grammar.

That split is the whole design. A 552K model knows very little, so asking it a question
directly gives you fluent nonsense. Hand it a relevant passage and it only has to continue
text that is already in front of it, which is the one thing it is good at. Retrieval is not
a bolt-on here, it is what makes the generation usable at this size.

People call this RAG. The version that ships in industry assumes a vector database and an
embedding model you can call over the network, and inside a PDF I have neither. So it is
BM25 over 420 passages, scored in a few thousand integer comparisons by the reader itself,
which means the whole retrieval-augmented pipeline fits in a file you can email.

```
your question --> BM25 over 420 passages --> best passage --> transformer --> answer
                        |                          |
                        +-- nothing matches? ------+--> "I could not find this"
                                                        and no citation
```

The refusal is the part I care about. If nothing clears the score floor, or the top passage
does not contain at least two of the words you actually asked about, the page gives you a
red refusal and no citation. The model never gets a chance to invent anything, because it is
never asked to produce the answer. The answer is a quotation.

---

## Why the weights fit on the pages

One A4 page of printed weight text holds about 6,900 bytes of weights, so the budget here is
not VRAM, it is pages. At 552,480 parameters this model needs 86 pages of weight text.
BERT-tiny would need 638 pages. distilgpt2 would need 11,884. GPT-2 would need 17,971, and
eighteen thousand pages is a filing cabinet rather than a document.

That is the reason pretrained weights were never an option, and the plain reason the model is
trained from scratch.

Getting the float32 checkpoint down to something printable took three attempts. One scale per
tensor compressed beautifully and produced garbage, with logits drifting by 2.4, because the
large rows crushed the small ones toward zero. One scale per row brought the drift down to
0.15 for about 5 KB of scale table, and that is what ships.

The cost is real: int8 is not free. At greedy decoding 5 of 8 test prompts match
the float32 export exactly, diverging around word 12. At temperature 0.9 only 2 of 8 match.
The validation loss is unchanged, which is precisely why I check the text and not the loss.

The blob describes itself: a magic number, a version, a manifest of tensor names and shapes,
then the scale table and the weights. The JavaScript reads the manifest rather than hardcoded
offsets, which is why adding a word-level tokeniser later needed no change to the kernel.

---

## Why the JavaScript looks like 2009

The PDF JavaScript interpreter has no `let` or `const`, no arrow functions, no classes, no
template literals and no `atob`. Some builds do not even have `console`. So the base64 decoder is
hand-written shift-and-mask, the IEEE-754 float reader is built out of bit operations, and
attention is recomputed per query to keep memory linear instead of quadratic.

Writing it that way accidentally solved my testing problem. Because the file has to be plain
ES5, it runs unchanged under Node too, which means I can test the kernel against PyTorch
without opening any reader at all. The constraint became the test strategy.

---

## The model, and the mistake behind it

I trained it myself, from random weights, on a laptop CPU. No fine-tune, no distillation from
a bigger model, no borrowed checkpoint. 1,600 steps at batch 64 over a 256-token window,
which came to 26.2M tokens in about 84 minutes of wall clock on 14 threads. The whole run is
small enough to reproduce in an afternoon, which was the point: if it needed a GPU cluster the
demonstration would be about my budget rather than the idea.

The shipped PDF carries a 552,480-parameter word-level model at 18.09 held-out perplexity
and 38.5% top-1 accuracy, against a bigram model scoring 38.51 and 25.7% on the same slice
of text. Earlier builds live in git history rather than being quoted here, because each one
measured something different and mixing them is how numbers stop meaning anything.

One caveat stays in this README on purpose: 7.38% of held-out tokens fall outside the
2,004-word vocabulary, so they come out as blank blocks. That is the visible price of the
model being narrow enough to fit.

My first version reported 4.50 and looked fine. It was not fine. I had trained on one book
and held out the last 10% of that same book, so training loss fell to 0.66 while validation
climbed from 1.51 to 2.12, and generation produced `" in the door two a the three was now
the"`. An offset split is not a holdout. The last tenth of a novel shares characters, style
and often whole scenes with the first nine tenths, so perplexity on it measures memorisation
with extra steps.

Splitting by book fixed it. The held-out number got worse, 4.22 instead of 4.50, which is
what a real measurement should do to a fake one.

The same habit found three more bugs. Per-tensor quantisation was silently producing garbage
until I compared the float32 and int8 exports separately. Greedy decoding loops forever
because argmax always returns to the same attractor, so even a decent model repeats itself.
And sampling was not deterministic: the same prompt returned 1, 7 and 34 tokens on three
consecutive clicks because the generator walked one global random stream, which I fixed by
reseeding per generation.

---

## Getting it to say "I don't know"

Refusing well was harder than generating, and I got it wrong three times.

A raw BM25 score floor fails because "what is the capital of france" scores 4.61 on stopwords
alone. Taking the strongest IDF among the matched terms fails because "explain quantum
entanglement" contains `explain` at 4.54, which looks like evidence and names nothing that is
there. An IDF coverage ratio fails because bad queries score a perfect 1.00, since their one
known word is the one that matched.

Counting rare terms works. A term is rare below IDF 1.6. Real questions contain two to five
of them and they turn up in the winning passage. Questions about France, taxes, physics or
football contain zero or one. It refuses 6 of 6 on my labelled set.

The case it still gets wrong is "who won the 2018 world cup", which scores 2 on "won" and
"world" and gets answered. Rare-word counting cannot tell a question about a year from a
question about a character in a children's story. Fixing that needs real entailment and a
552K model cannot do it, so the limitation is written into a code comment rather than hidden.

---

## The rest of the checks

The model runs twice, once in PyTorch for training and once in ES5 inside the PDF. If those
two disagree then the weights in the file are decoration. I check it three ways.

With float32 weights the maximum absolute logit difference against PyTorch is 6.34e-06 across
8 prompts, which rules out forward-pass, causal-mask and tied-head errors. With int8 weights
I compare generated text rather than logits, because that is what a reader sees. And I pull
the script out of the built PDF's `/OpenAction` stream and run it under Node against a stub of
the field API, so the thing under test is the shipped bytes and not a copy of the source.

That last check earned its keep. A bare stream at `/AA /Open` instead of a typed
`/S /JavaScript` action opens perfectly and runs nothing, and every earlier test passed on
it because the extractor read raw bytes and never validated the structure. The audit now
asserts `/S == /JavaScript` explicitly.

The ES5 BM25 ranks 12 of 12 test queries in the same order as the Python reference, with
ties broken the same way in both. That matters more than it looks, because a citation is
only meaningful if the passage named is the passage the model was conditioned on.

All of it runs offline. `docs/VERIFYING.md` has the commands.

---

## The service

The PDF and the browser demo are entirely client side, which is the point, but "it runs in a
PDF" demonstrates no API and no observability. So the retrieval half also exists as a FastAPI
service with `POST /ask`, `/healthz`, `/readyz` and `/metrics`, instrumented with Prometheus
counters and per-stage latency histograms. Pydantic rejects an empty question with a 422.

```bash
uvicorn api.service:app --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"a white rabbit with pink eyes"}'
```

The service serves retrieval, not generation. Reimplementing the forward pass in Python would
be a third copy of the same code and a third thing to keep in sync.

---

## Running it

The browser demo needs no install and no network:

```bash
python -m http.server -d web 8000
```

Training the shipped model takes about 85 minutes on 14 CPU threads:

```bash
python train/prepare_tinystories.py --max-stories 200000
python train/train.py --run tiny --steps 1600 --batch 64 --ctx 256 \
    --d-model 96 --n-layer 3 --n-head 6 --data-dir data/tinystories
```

The `.npy` token arrays are not committed because they are 85 MB and rebuild in about four
minutes from the first command.

`train/` holds the corpus prep, the transformer and the exporter. `out/` holds the ES5 kernel
and the retrieval code that actually ship. `pdf/` holds the assembler and its verifiers. The
build order is prepare, train, export, index, build_pdf, verify_pdf.

---

## What it does not do

It does not answer from knowledge. It retrieves and then continues, so ask it something
outside the 420 passages and it refuses. That is correct behaviour and also a real limit.

The prose is honest rather than good. A 552K model on children's stories writes short
grammatical sentences with a real story arc, and it still reaches for "she was very happy"
when it runs out of ideas. The retrieval is the interesting half, not the writing.

The context window is 256 tokens, about 250 words. That is fine for one story and useless for
reasoning across documents, and extending it is not a prompt trick. It needs training on far
more data than 190,000 stories.

Word-level tokenisation means 7.38% of tokens are unknown, so rare words and proper names
degrade. PDF JavaScript has no typed arrays, so every matmul is a plain array of doubles and
inference is slow by native standards.

There is no OCR, no table extraction and no multi-language support. Text PDFs only.

And there is no cloud deployment, no job queue and no distributed execution. It is a single
process on one machine. Adding a queue for ingestion and putting the API somewhere with a
free tier would close that, and I have not done either yet.

---

## Licence and data

Training text is [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by
Ronen Eldan and Yuanzhi Li, released under CDLA-Sharing-1.0. 190,000 stories were used for
training and 400 of them are printed in the PDF. The earlier Gutenberg corpus is still in
the repo and still builds, but it is not what ships.

No private or employer documents were used anywhere.
