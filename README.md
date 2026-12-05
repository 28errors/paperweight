# paperweight

> ## ⚠️ Demo offline, model retraining
>
> The 744K word-level model is at step 4,050 of 20,000, about 11 hours of CPU left.
> The hosted demo and the committed PDF still point at the old 110K checkpoint, so
> I've taken the demo down rather than have it show the wrong thing. Everything in
> `docs/VERIFYING.md` works now if you want to check the code before then.

A language model and a search index, both printed inside a single PDF file.

You open the PDF, type a question, and the document finds the passage that answers
it, finishes the thought, and tells you which page it used. No server, no API key, no
download. The weights are base64 text on the pages and the inference code is
JavaScript inside the same file, so your PDF reader does all the work.

Open `pdf/paperweight.pdf` in Acrobat Reader to try it. Chrome and Firefox don't run
JavaScript in PDFs at all, so the form just sits there being a form.

---

## Why I built it

I wanted a project where the constraint was impossible rather than convenient. Anyone
can call an API. "Make a language model run with no server, no package manager and no
network" forces you to deal with quantisation, a binary file format, and a numerical
comparison across two languages, and none of those can be faked.

What surprised me was how much of the work turned out to be about the *file* rather
than the model. I spent more time on the page budget and the float decoding than on
attention, and the part I'm actually proud of is that the PDF's own script prints its
own output from its own weights when you extract it and run it.

## What it does

There are two pieces, and they're separable.

The first is retrieval. A 420-passage BM25 index over public domain novels gets
printed into the PDF next to the weights. Ask a question, it scores every passage,
picks the best one, and refuses when nothing matches.

The second is generation. A transformer continues whatever passage it was handed. The
passage carries the content; the model only supplies the grammar.

That split matters. A 744K model knows nothing, so asking it questions directly gives
you fluent nonsense. Give it a relevant passage and it only has to continue text
that's already in front of it, which is the one thing it does well. Retrieval isn't a
bolt-on here, it's what makes the generation usable at this size.

People call this pattern RAG. The interesting difference is that the usual version
assumes a vector database and an embedding model you can call over the network, and I
have neither available. It's BM25 over 420 passages, scored in a few thousand integer
comparisons inside the PDF reader, so the whole retrieval-augmented pipeline fits in a
file you can email.

```
your question --> BM25 over 420 passages --> best passage --> transformer --> answer
                        |                          |
                        +-- nothing matches? ------+--> "I could not find this"
                                                        and no citation
```

---

## Why the weights fit

Here's the number everything else follows from. One A4 page of weight text holds
roughly 7,000 parameters, so the design budget isn't VRAM, it's pages. This model at
744,480 parameters needs 108 pages of weight text. BERT-tiny would need 638 and
distilgpt2 would need 11,884. GPT-2 would need 17,971, and eighteen thousand pages is
a filing cabinet rather than a document.

So pretrained weights were never an option, which is the plain reason the model is
trained from scratch. There's a second reason and it's the more interesting one. I
checked, and on this corpus at 12% training the 744K model sits at 1.480 bits per
character against distilgpt2's 1.524 and GPT-2's 1.391. A model this small is
competitive here because GPT-2 was trained on web text and this is nineteenth century
prose. The corpus matters more than the parameter count.

Getting 443 KB of float32 down to something printable took three tries. One scale per
tensor compressed fine and produced garbage, with logits drifting by 2.4, because the
large rows crushed the small ones toward zero. Going to one scale per row brought the
drift down to 0.15 for about 5 KB of scale table, and that's what ships: 155,732
base64 bytes across 1,693 rows.

The blob is self-describing, with a magic number, a version, a manifest of tensor
names and shapes, then the scale table and the raw weights. The JavaScript reads the
manifest instead of hardcoded offsets, which is why adding word-level tokenisation
later needed no changes to the kernel at all.

---

## Why the JavaScript looks like 2009

Acrobat's interpreter has no `let` or `const`, no arrow functions, no classes, no
template literals, and no `atob`. Some builds don't even have `console`. So the
base64 decoder is hand-written shift-and-mask, the IEEE-754 float reader is built out
of bit operations, and attention gets recomputed per query to keep memory linear
instead of quadratic.

Writing it that way accidentally solved my testing problem. Because the file has to be
plain ES5, it also runs unchanged in a browser, which means I can test the kernel under
Node against PyTorch without ever opening Acrobat. The constraint became the test
strategy.

---

## The model, and the mistake I made

The shipped PDF carries a 110,784-parameter character model at 4.50 perplexity against
a bigram baseline's 10.35. The current char model is 364,032 parameters trained on
9.24M characters across 10 books, and it gets 4.22 on held-out books. The word-level
run in flight is 744,480 parameters over a 4,004-word vocabulary, where 7.71% of
tokens are unknown, which is the measured price of fitting six times more text into
the same 256-token window.

My first version reported 4.50 and looked fine. It wasn't. I'd trained on one book and
held out the last 10% of that same book, so training loss fell to 0.66 while
validation climbed from 1.51 to 2.12, and generation produced
`" in the door two a the three was now the"`. An offset split is not a holdout. The
last tenth of a novel shares characters, style and often scenes with the first nine
tenths, so reporting perplexity on it measures memorisation with extra steps.

Splitting by book fixed it. `pg74` and `pg98` never appear in training now, and the
held-out number got *worse*, 4.22 instead of 4.50, which is what a real measurement
should do to a fake one.

The same habit found three more bugs. Per-tensor quantisation was silently producing
garbage until I compared the float32 and int8 exports separately. Greedy decoding loops
forever because argmax always returns to the same attractor, so even a decent model
repeats itself. And sampling wasn't deterministic: the same prompt returned 1, 7 and
34 tokens on three consecutive clicks because the generator walked one global RNG
stream, which I fixed by reseeding per generation.

---

## Getting it to say "I don't know"

Refusing well was harder than generating, and I got it wrong three times before it
worked.

A raw BM25 score floor fails because "what is the capital of france" scores 4.61 on
stopwords alone. Taking the maximum IDF of any matched term fails because "explain
quantum entanglement" contains `explain` at 4.54, which looks strong and names nothing
that's actually there. An IDF coverage ratio fails because bad queries score a perfect
1.00, since their single known term is the one that matched.

What works is counting how many rare terms a query has, meaning IDF of at least 1.6,
and finding those words in the winning passage, then requiring at least two. Real
questions score 2 to 5. Questions about France, taxes, physics or football score 0 or
1. It refuses 6 of 6 on my labelled set.

The case it still gets wrong is "who won the 2018 world cup", which scores 2 on "won"
and "world" and gets answered. Rare-word counting can't tell a question about a year
from a question about a novel. Fixing that needs real entailment and a 744K model
can't do it, so I wrote the limitation into the code comment rather than pretend the
number was perfect.

---

## The rest of the checks

The model runs twice, once in PyTorch for training and once in ES5 inside the PDF. If
those disagree then the weights in the file are decoration. I check three ways. With
float32 weights the maximum absolute logit difference against PyTorch is 1.35e-05,
which rules out forward-pass, causal-mask and tied-head errors. With int8 weights, 5 of
8 prompts come out character-identical for 90.0% agreement overall, which is what
quantisation actually costs. And I extract the script from the built PDF's `/AA/Open`
stream and run it under Node against a stub of Acrobat's field API, so the thing being
tested is the shipped bytes rather than a source copy.

The ES5 BM25 ranks 12 of 12 test queries in the same order as the Python reference,
with ties broken on `(-score, index)` in both. That one matters more than it looks,
because the citation in the demo is only meaningful if the passage named is the passage
the model was conditioned on.

All of it runs offline. `docs/VERIFYING.md` has the commands.

---

## The service

The PDF and the browser demo are entirely client side, which is the point, but "it runs
in a PDF" demonstrates no API and no observability. So the retrieval half is also a
FastAPI service with `POST /ask`, `/healthz`, `/readyz` and `/metrics`, instrumented
with Prometheus counters and per-stage latency histograms. Pydantic rejects an empty
question with a 422.

```bash
uvicorn api.service:app --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"a white rabbit with pink eyes"}'
```

The service serves retrieval, not generation. Reimplementing the forward pass in
Python would be a third copy of the same code and a third thing to keep in sync.

---

## Running it

The browser demo needs no install and no network. The hosted copy is down while the
model retrains, so run it locally:

```bash
python -m http.server -d web 8000
```

Training runs on CPU, about 10 hours for the word-level pass:

```bash
python train/prepare_word.py
python train/train.py --run v4 --data-dir data/tokenized_word --resume --ckpt-every 250
```

`train/` holds the corpus prep, the transformer and the exporter. `out/` holds the ES5
kernel and the retrieval code that actually ship. `pdf/` holds the assembler and its
verifiers. `out/` and the PDF are generated, in the order prepare, train, export,
index, build_pdf, verify_pdf.

---

## What it doesn't do

It doesn't answer from knowledge. It retrieves and then continues, so ask it something
outside the 420 passages and it refuses. That's correct behaviour and also a real
limitation.

The prose is mediocre. A 744K model on 2M tokens writes grammatical Victorian sentences
that stop making sense, and the retrieval is the interesting part, not the writing.

A 256-token context is about 250 words, which is fine for one passage and useless for
reasoning across documents. Word-level tokenisation means 7.71% of tokens are unknown,
so rare words and proper names degrade. Acrobat has no typed arrays, so every matmul is
a plain array of doubles and inference is slow by native standards.

There's no OCR, no tables and no multi-language support. Text PDFs only.

And there's no cloud deployment, no job queue and no distributed execution. It's a
single process on one machine. Adding a queue for ingestion and putting the API
somewhere with a free tier would close that, and I haven't done either yet.

---

## Licence and data

All training text is public domain from [Project Gutenberg](https://www.gutenberg.org/):
ten novels including *Alice's Adventures in Wonderland*, *Pride and Prejudice*, *Moby
Dick*, *Great Expectations* and *War and Peace*. Book IDs are in
`data/tokenized/summary.json`. No private or employer documents were used anywhere.
