# Paperweight: architecture

**One line.** A 552,480-parameter word-level transformer whose quantised weights are printed into a
PDF as base64 text and whose entire inference engine (tokeniser, attention, softmax, sampling, BM25
retrieval) is written in the PDF's own embedded JavaScript, so that typing into a text field makes
the document continue itself. No network, no host process, no external reader.

This is not a wrapper around an API. The model is the file.

Every figure below is reproduced by a command in `RESULTS.md`.

---

## 1. The physical pipeline

```
   OFFLINE (Python, PyTorch, CPU)
   TinyStories -> prepare_tinystories.py -> train.npy / val.npy (uint16 ids)
                       |
                       v
                  train.py -> model.pt (float32, 552,480 params)
                       |
                       v
                  export.py -> weights.js (int8 blob, 587,463 B, base64)
                       |
             build_index_tiny.py -> index.json (420 passages) + fulltext
                       |
                       v
                  build_pdf.py -> paperweight.pdf (8,090 pages)
                                       + page_map.json (story -> page)

   ONLINE (the PDF opens)
   Acrobat runs /AA/Open -> decodes base64 -> builds engine -> builds BM25 -> waits
```

The PDF contains, in order: the weight pages (86), the printed stories (8,000), and one script
stream holding the kernel, the retrieval code and the index literal.

---

## 2. Seven layers, each with an explicit contract

| # | Layer | Language | Contract it must satisfy |
|---|---|---|---|
| 1 | **Corpus** `data/tinystories/` | Python | Normalised text, deterministic split by story, no story in both halves. Licensed (CDLA-Sharing-1.0). |
| 2 | **Tokenizer** `train/prepare_tinystories.py` + `out/tokenizer.js` | Python + JS | A word maps to exactly one id in both implementations; unknown words map to `<unk>` = 2 and never throw. |
| 3 | **Model** `train/model.py` | PyTorch | Uses only ops the JS kernel can mirror: matmul, softmax, layer-norm, GELU(tanh), embedding lookup, causal mask. |
| 4 | **Quantiser + packer** `train/export.py` | Python | int8 symmetric, **one scale per row**, deterministic blob layout, manifest-driven offsets (JS hardcodes nothing). |
| 5 | **Inference kernel** `out/kernel.js` | ES5 JS | Bit-comparable with PyTorch to <= 1e-4 max abs diff on logits; measured at 6.34e-06. |
| 6 | **PDF assembler** `pdf/build_pdf.py` | Python (reportlab + pikepdf) | Emits AcroForm fields and a **typed** `/S /JavaScript` open action; weights, stories and page map all in one document. |
| 7 | **Evaluation** `eval/` | Python + Node | Held-out perplexity against a bigram floor, int8-vs-float32 text agreement, and two artifact audits. Numbers land in `RESULTS.md`. |

**The reason layer 5 exists in both languages:** a second implementation of the same forward pass is
the only way to prove the blob is faithful. If the JS kernel diverges from PyTorch, either the
quantiser or the kernel is wrong, and the parity test names which.

---

## 3. Parameter budget (the real design constraint)

The weights are printed as text, so the budget is page count, not VRAM. One A4 page holds 92 base64
characters per row across 100 rows, which is **6,900 bytes of weights per page**.

| Tensor | Shape | Count |
|---|---|---|
| `tok_emb` (tied head) | 2,004 x 96 | 192,384 |
| `pos_emb` | 256 x 96 | 24,576 |
| per block: `ln1`, fused `attn` (3d x d), `proj`, `ln2`, `ff1` (4d x d), `ff2` (d x 4d) | | 111,840 |
| x 3 blocks | | 335,520 |
| **total** | | **552,480** |

| Stage | Size |
|---|---|
| float32 checkpoint | 2,253,648 bytes |
| int8 blob | 587,463 bytes |
| base64 in PDF | 783,284 characters, 8,514 rows |
| A4 pages of weight text | **86** |

Weight tying (the output projection is `tok_emb`) saves 192,384 params and removes one matrix from
the JS kernel, which is a correctness win as well as a size win.

**Why not bigger:** a float32 model this size would need 341 pages of weight text, which stops being
a document. int8 is what makes the artifact possible at all, and it is not free: 5 of 8 prompts match
the float32 export at greedy decoding, 2 of 8 at temperature 0.9, diverging around word 12.

**Why 2,004 words and not 6,004:** the wider vocabulary cuts out-of-vocabulary tokens from 7.38% to
5.7% but costs 20 more pages of weights. The narrow vocabulary is what fits, and the OOV rate is
reported rather than hidden.

---

## 4. Tokenisation, stated exactly

1. **Encode**: each word maps to an integer id via the 2,004-word table, produced by frequency count
   on the training split only. `<pad>=0, <bos>=1, <unk>=2, <eos>=3`, then words by frequency.
2. **Forward**: `logits = TinyGPT(ids)[-1]` of shape `(2004,)`.
3. **Sample**: divide logits by temperature, keep top-k, draw from the softmax. Greedy (`argmax`)
   loops forever because it returns to the same attractor, so the demo samples at 0.9 / top-8 and
   grounded answers at 0.5 / top-8.
4. **Decode**: `itos[id]` back to words, joined by the same rules `tokenizer.js` uses for encoding.

Step 3 is where a word-level model differs from a character model: the output projection is a
`(96,) x (96 x 2004)` matmul followed by a 2,004-way selection, and `<unk>` must be **skipped rather
than treated as end-of-text**. Treating it as a stop token truncated every sample to one token until
that was found.

---

## 5. Retrieval, and why the answer is not generated

The PDF carries a 420-passage BM25 index over passages from the printed training stories.

```
question -> BM25 over 420 passages -> best passage
                                            |
                     score floor AND at least 2 distinctive terms?
                                    |                  |
                                   yes                 no
                                    |                  |
                         quote it, name the page   refuse, no citation
```

**The answer is the quotation.** It carries the story id, the paragraph index and the real PDF page
number from `page_map.json`, so a reader can turn to that page and read the sentence. The model is
never asked to produce a fact.

The model's contribution is the continuation printed underneath, which is labelled as the part to
trust least. Measured with `eval/tune_grounded.js`: at temperature 0.5 the continuation shares 17.1%
of its content terms with the cited passage, against 12.8% at 0.9, with no verbatim echo at any
setting tested.

**Three refusal rules were tried and measured to fail** before the current one: a raw BM25 score
floor (fails on stopwords), maximum matched IDF (fails on a single common-ish verb), and an IDF
coverage ratio (bad queries score a perfect 1.00). Counting rare terms and requiring two works.

---

## 6. Runtime constraints (stated, not hidden)

Acrobat's ES5 interpreter has no `let`, no `const`, no arrow functions, no classes, no template
literals and no `atob`. Some builds have no `console`. There are no typed arrays, so every matmul is
a plain array of doubles.

Consequences that shaped the code:

- the base64 decoder is hand-written shift-and-mask
- the IEEE-754 float reader is built out of bit operations
- attention is recomputed per query, keeping memory linear rather than quadratic
- every timer in the browser demo has a hard deadline, because a stalled timer in a PDF is
  indistinguishable from a hang

The same constraint became the test strategy: because the kernel is plain ES5, it also runs
unchanged under Node, which is how it can be compared against PyTorch without opening Acrobat.

---

## 7. Failure modes and how each is handled

| Failure | Handling |
|---|---|
| Word not in the vocabulary | `<unk>` id 2, **skipped rather than treated as end-of-text**. Treating it as a stop truncated every sample to one token until it was found. |
| Prompt longer than `ctx` | Truncate from the left, keeping the most recent 256 tokens. |
| NaN or Inf in a layer | Layer-norm `eps=1e-5`; dequantised weights clamped to the int8 range; a NaN guard aborts the pass and writes an error rather than printing garbage. |
| Model emits only `<unk>` | Counted as a failure in evaluation, not silently returned. |
| Reader has no PDF JavaScript | Degrades to a readable document: the weight text is legible and the form does nothing. Chrome, Firefox and pdf.js never run PDF JavaScript, so this is the common case outside Acrobat. |
| Open action malformed | A bare stream at `/AA /Open` opens perfectly and runs nothing. The audit asserts `/S == /JavaScript` explicitly. |
| Retrieval finds nothing | Named refusal with the term count that caused it, and no citation issued. |
| Script too slow | `max_new` capped; completion is O(max_new x T x d^2). Measured and reported. |
| Stale artifact | `pdf/verify_pdf.py` and `eval/pdf_offline_audit.py` read the built PDF's own bytes, not a source copy. |
