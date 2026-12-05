# paperweight

> ## ⚠️ Live demo temporarily offline
>
> **Currently retraining the model on my machine.** The hosted demo and the
> committed `paperweight.pdf` both point at the old 110K-parameter checkpoint, so
> showing them right now would misrepresent the project.
>
> **The 744K word-level model is at step 4,050 of 20,000, roughly 11 hours of CPU
> left.** When it finishes I rebuild the weights, re-run parity and rebuild the PDF
> in one pass, then bring the demo back up.
>
> Everything else works and is verifiable now: `docs/VERIFYING.md` has the commands
> to check the port, the retrieval parity and the shipped bytes without the demo.

A language model and a search index, both printed inside a single PDF file.

Open the PDF, type a question, and the document finds the passage that answers it,
finishes the thought, and tells you which page it used. There is no server, no API
key, no model download. The weights are base64 text on the pages, and the inference
code is JavaScript embedded in the same file, so your PDF reader does the work.

**Browser demo:** offline while the model retrains, see the notice above.
Or open `pdf/paperweight.pdf` in Acrobat Reader.

---

## Why this exists

The constraint is the project. "Run a language model with no server, no package
manager and no network" forces every decision a serving team makes into one artifact
a stranger can open and inspect:

- **Quantisation**, because the weights have to physically fit in printed text
- **A file format**, because weights and metadata have to live in one blob
- **Numerical parity**, because the model runs twice, in two languages
- **Retrieval**, because a small model cannot answer from its own knowledge
- **Abstention**, because a retrieval system that always answers is lying

It is a systems project wearing an ML hat.

---

## What it actually does

Two things, and they are separable.

**1. Retrieval.** A 420-passage BM25 index over public domain novels is printed in
the PDF alongside the weights. Type a question, it scores every passage, picks the
best one, and refuses when nothing matches.

**2. Generation.** A transformer continues the retrieved passage. The passage
supplies the content; the model supplies the grammar.

That split is deliberate. A 744K-parameter model knows nothing, so asking it
questions directly produces fluent nonsense. Handed a relevant passage, it only has
to continue the text in front of it, which is the one thing it does well.

```
your question --> BM25 over 420 passages --> best passage --> transformer --> answer
                        |                          |
                        +-- nothing matches? ------+--> "I could not find this"
                                                        and no citation
```

---

## Measured, not claimed

Every number below comes from a script in `eval/` that you can re-run.

### The model

| | params | level | data | held-out ppl | top-1 |
|---|---|---|---|---|---|
| bigram baseline | 1,681 | character | same corpus | 10.35 | 30.8% |
| v1 (shipped in the PDF) | 110,784 | character | 1 book, 144K chars | 4.50\* | 56.2%\* |
| v2 | 364,032 | character | 10 books, 9.24M chars | **4.22** | 55.4% |
| v4 | 744,480 | **word** (4,004 vocab) | 10 books, 2.05M tokens | training | -- |

\* v1's figures come from a **leaky** holdout and should never be quoted without
that caveat. See "the mistake that made everything else honest".

Perplexity over a 4,004-word vocabulary and a 41-character alphabet are not
comparable, so the tokeniser-independent metric is **bits per character**:

| model | params | bits/char on held-out books |
|---|---|---|
| distilgpt2 (pretrained) | 82 M | 1.524 |
| gpt2 (pretrained) | 124 M | 1.391 |
| **this model at 12% training** | **744 K** | **1.480** |

That is also the answer to "why not just use pretrained weights": on this corpus a
744K model a tenth of the way through training already beats an 82M pretrained
model, because distilgpt2 was trained on web text and this is nineteenth century
prose. Pretrained models are also physically unprintable, see the page budget.

### Retrieval

| check | result |
|---|---|
| ES5 BM25 vs Python reference, top-3 ordering | **12 / 12 queries identical** |
| Out-of-domain questions refused | **6 / 6** |
| Tie-breaking deterministic in both implementations | yes, on `(-score, index)` |
| Index size | 420 passages, 2,322 terms, 46 words each |

### The port

The model runs twice: PyTorch for training, ES5 inside the PDF. If those disagree,
the weights in the file are decoration. Three checks, each excluding a different
class of bug.

**1. Logit parity, float32 weights** gives `1.35e-05` max absolute difference against
PyTorch. This excludes forward-pass, causal-mask, fused-QKV and tied-head errors.

**2. Generation agreement, int8 weights** gives 5 of 8 prompts character-identical,
90.0% overall agreement. This measures what quantisation actually costs.

**3. Execute the shipped bytes.** The script is extracted from the built PDF's
`/AA/Open` stream and run under Node against a stub of Acrobat's field API. Not a
source copy. It prints its own output from its own weights.

---

## How the weights fit in a page budget

One A4 page of weight text holds about **7,000 parameters**. That is the real design
constraint, not VRAM.

| model | params | pages to print it |
|---|---|---|
| this model | 744,480 | **108** |
| bert-tiny | 4.4 M | 638 |
| distilgpt2 | 82 M | 11,884 |
| gpt2 | 124 M | 17,971 |

So pretrained weights cannot go in a PDF. Eighteen thousand pages is a filing
cabinet, not a document. The model was trained from scratch because the format
demands it.

Within that budget, quantisation does the rest:

- float32 checkpoint: **443 KB**, too much to print
- int8 with one scale per tensor: failed, logits drifted by **2.4** because large
  rows crushed small ones toward zero
- int8 with **one scale per row**: drift down to **0.15**, costs about 5 KB of scale
  table
- shipped: **155,732 base64 bytes in 1,693 rows**, an 18-page weight section

The blob is self-describing: magic, version, a tensor manifest with names and shapes,
a per-row scale table, then raw weights. The JavaScript walks the manifest and
hardcodes no offsets, so the Python exporter can change the layout without touching
the loader. That is why adding word-level tokenisation needed no kernel rewrite.

---

## Why the JavaScript looks like 2009

Acrobat's interpreter has no `let` or `const`, no arrow functions, no classes, no
template literals, no `atob`, and in some builds no `console`. So:

- the base64 decoder is hand-written shift-and-mask, about 30 lines
- the IEEE-754 float reader is hand-written from bit operations
- attention is recomputed per query to keep memory at O(T) rather than O(T squared)

Writing it that way had a second benefit: **the same file runs unchanged in a
browser**, so the kernel can be tested under Node against PyTorch without opening
Acrobat. The runtime constraint became the testability strategy.

---

## The mistake that made everything else honest

My first version trained on one book and held out the last 10% of that same book. It
reported perplexity 4.50 and looked fine. It was not fine:

- training loss fell to **0.66** while validation loss climbed **1.51 to 2.12**
- generation produced `" in the door two a the three was now the"`

An offset split is not a holdout. The last tenth of a novel shares characters, style
and often scenes with the first nine tenths. **Reporting perplexity on it measures
memorisation with extra steps.**

The fix was to split by book, so `pg74` and `pg98` never appear in training at all,
and retrain on 9.24M characters across 10 books. The held-out result got *worse*, 4.22
instead of 4.50, and the project got honest.

The same discipline caught three more bugs:

- **One scale per tensor** quantisation silently produced garbage. Found by comparing
  the float32 and int8 exports against PyTorch separately.
- **Greedy decoding loops.** `argmax` at every step returns to the same attractor, so
  even a decent model writes `the three was now the three was now`.
- **Non-deterministic sampling.** The same prompt returned 1, 7 and 34 tokens on three
  consecutive clicks, because the generator walked one global RNG stream. Fixed by
  reseeding per generation.

---

## Abstention took four attempts

Refusing well was the hardest part, and three rules failed measurably.

| rule | why it failed |
|---|---|
| raw BM25 score floor | "what is the capital of france" scores **4.61** on stopwords alone |
| max IDF of a matched term | "explain quantum entanglement" has `explain: 4.54`, looks strong, names nothing present |
| IDF coverage ratio | bad queries score **1.00**, because their single known term is the one that matched |
| **count of rare terms the passage contains, require at least 2** | **works**: real questions 2 to 5, out-of-domain 0 to 1 |

**The limitation, stated rather than hidden:** *"who won the 2018 world cup"* scores 2
("won", "world") and is wrongly answered. Rare-word counting cannot tell a question
about a year from a question about a novel. Fixing that needs real entailment, which
a 744K model cannot do.

---

## The service

The PDF and the browser demo are entirely client side, which is the point. But "it
runs in a PDF" demonstrates no API and no observability, so the retrieval pipeline is
also exposed as a FastAPI service.

```bash
uvicorn api.service:app --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"a white rabbit with pink eyes"}'
```

| endpoint | behaviour |
|---|---|
| `POST /ask` | retrieve, verify, cite, or refuse. Returns `trace_id` and per-stage timings |
| `GET /healthz` | liveness, cheap |
| `GET /readyz` | readiness, fails if the index is unloadable |
| `GET /metrics` | Prometheus counters and histograms |

Instrumented with `ppw_requests_total`, `ppw_answered_total`,
`ppw_abstentions_total`, and the histograms `ppw_ask_seconds`,
`ppw_stage_seconds{stage=retrieve|verify}` and `ppw_bm25_score`. Pydantic rejects an
empty question with 422.

**Honest scope:** the service serves retrieval, not generation. Reimplementing the
forward pass in Python would be a third copy of the same code and a third thing to
keep in sync, for no benefit.

---

## Layout

```
train/    corpus prep, the transformer, training loop, int8 exporter, index builder
out/      ES5 kernel, BM25 retrieval, grounded answering, tokeniser   <- ships
pdf/      PDF assembler and verifiers
eval/     parity, generation agreement, retrieval parity, held-out scoring
api/      FastAPI service with Prometheus instrumentation
web/      browser demo, no build step
deploy/   Prometheus scrape config
```

`out/` and the PDF are generated. Rebuild order is prepare, train, export, index,
build_pdf, verify_pdf.

---

## Running it

**Browser demo**, no install and no network. The hosted copy is down while the model
retrains, so run it locally:

```bash
python -m http.server -d web 8000
```

**The PDF** needs Adobe Acrobat Reader or Acrobat Pro. Chrome, Firefox and pdf.js do
not execute JavaScript inside PDFs at all, so the form will sit there being a form.
That is a limitation of the format, not something the file can fix. To verify the PDF
works without Acrobat, run the script check described in `docs/VERIFYING.md`.

**Training** on CPU, about 10 hours for the word-level run:

```bash
python train/prepare_word.py
python train/train.py --run v4 --data-dir data/tokenized_word --resume --ckpt-every 250
```

---

## Skills this touched

For anyone reading this as a work sample, the practice areas are:

**Machine learning.** Training a transformer from scratch in PyTorch, a cosine
learning-rate schedule, checkpoint selection, int8 symmetric quantisation with per-row
scales, distillation baselines, and bits-per-character as a tokeniser-independent
comparison against pretrained reference models.

**Retrieval and ranking.** BM25 scoring, inverse document frequency, top-k selection,
deterministic tie-breaking, and an abstention threshold calibrated against labelled
in-domain and out-of-domain questions.

**Evaluation.** Held-out splits by book rather than by offset, a count-model baseline,
three independent correctness checks for a ported implementation, and honest reporting
of the cases that still fail.

**Systems and runtime.** A hand-written binary format, a manifest-driven loader, base64
and IEEE-754 decoding without library support, and ES5 written for a 2009-era
interpreter with no typed arrays.

**Services.** FastAPI with Pydantic validation, Prometheus counters and histograms,
structured logging with trace IDs, and per-stage latency measurement.

**What this does not cover.** No cloud deployment, no distributed execution and no
job queue. It is a single-process service on one machine, and the training loop is
CPU bound rather than parallel across workers. Adding a queue for ingestion and
deploying the API to a free tier would close those gaps.

---

## Licence and data

All training text is public domain from [Project Gutenberg](https://www.gutenberg.org/):
ten novels including *Alice's Adventures in Wonderland*, *Pride and Prejudice*,
*Moby Dick*, *Great Expectations* and *War and Peace*. Book IDs are listed in
`data/tokenized/summary.json`. No private or employer documents were used.
