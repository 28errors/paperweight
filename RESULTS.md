# Results

Every number on the demo page, the README or a résumé should appear here with the command
that produces it. If a claim is not in this file, it is not measured, and it should not be
quoted.

Run everything from the repository root. Python is the project venv
(`/home/onfoe/.venvs/pageproof/bin/python` in WSL, or `.venv` on Windows); Node is needed
for the JavaScript checks.

---

## The model

| Claim | Value | Command |
|---|---|---|
| Parameters | 552,480 | `jq .n_params pdf/weights_meta.json` |
| Vocabulary | 2,004 words | `jq .vocab_size pdf/weights_meta.json` |
| Architecture | 3 layers, 6 heads, d_model 96, ctx 256 | `jq .cfg pdf/weights_meta.json` |
| Trained on | 190,000 TinyStories, 42.5M tokens | `jq .stories_train data/tinystories/summary.json` |
| Training steps | 1,600 (final step) | `jq .step pdf/weights_meta.json` |
| Validation loss | 2.7155 | `jq .val_loss pdf/weights_meta.json` |
| Held-out perplexity | 18.09 | `python eval/tiny_quality.py tiny` |
| Top-1 next word | 38.5% | `python eval/tiny_quality.py tiny` |
| Bigram baseline | 38.51 perplexity, 25.7% top-1 | `python eval/tiny_quality.py tiny` |
| Out-of-vocabulary rate | 7.38% of held-out tokens | `python eval/tiny_sample.py tiny` |

The bigram baseline is a count model trained on the same data, so "better than 38.51" means
better than counting word pairs, not better than a language model.

---

## The JavaScript port is faithful

The kernel reimplements the forward pass in ES5. `eval/parity.py` runs the same prompts
through PyTorch and through the exported float32 weights, and compares raw logits.

| Claim | Value | Command |
|---|---|---|
| Max absolute logit difference | 6.34e-06 | `python eval/parity.py --ckpt train/runs/tiny/model.pt --weights out/weights_f32_tiny.js --n 8` |
| Prompts within 1e-4 tolerance | 8 of 8 | same |
| Argmax agreement | 8 of 8 | same |

Regenerate the float32 export first if it is missing:

```
python train/export.py --ckpt train/runs/tiny/model.pt \
    --vocab data/tinystories/vocab.json --mode f32 --out out/weights_f32_tiny.js
```

---

## Quantisation costs

int8 is one scale per row. The question that matters is not whether the logits move but
whether the text changes.

| Claim | Value | Command |
|---|---|---|
| Greedy int8 vs float32, exact match | 5 of 8 prompts, diverging at word 12.7 | `node eval/int8_vs_f32.js` |
| Same at temperature 0.9 | 2 of 8 prompts, diverging at word 11.0 | same |
| Blob size, int8 | 587,463 bytes | `jq .blob_bytes pdf/weights_meta.json` |
| Blob size at float32 | 2,349,852 bytes | same, times 4 |
| Validation loss difference | below the 1e-3 the run reports | `jq .val_loss pdf/weights_meta.json` |

So the 4x size saving is not free: individual samples diverge around word 12 at greedy
decoding, and at temperature 0.9 most samples differ. The loss is unchanged, which is
exactly why the generation check exists. Quoting only the loss would have hidden this.

---

## The shipped file

| Claim | Value | Command |
|---|---|---|
| PDF size | 9,229,016 bytes | `ls -l pdf/paperweight.pdf` |
| PDF pages | 8,090 | `python pdf/verify_pdf.py` |
| Weight pages, base64 | 86 | `jq .b64_rows pdf/build_info.json` gives rows; 8,514 / 100 per page |
| Stories printed | 8,000 | `jq .stories_printed out/summary.json` |
| Kernel, as embedded | 19,461 bytes | `jq .kernel_bytes pdf/build_info.json` |
| Page budget | 92 chars per row, 100 rows per page, 6,900 bytes of weights per page | `pdf/build_pdf.py` lines 93 to 209 |

The page budget is why the model is this size. At 6,900 bytes per page, a float32 552K
model needs 341 pages of weight text and would not fit as a readable document; int8 brings
it to 86.

---

## Verification the artifact runs

These read the built PDF, not a copy of the source.

| Claim | Value | Command |
|---|---|---|
| Structural checks | 12 of 12 pass | `python pdf/verify_pdf.py` |
| Offline checks | 8 of 8 pass | `python eval/pdf_offline_audit.py` |
| Network calls in the embedded script | 0 | same |
| Filesystem or launch calls | 0 | same |
| Script executed from the shipped bytes | generates, retrieves, cites | `node out/pdf_script_run.js pdf/paperweight.pdf "once upon a time" 90` |

The offline audit exists because a bare `/AA` stream instead of a typed
`/S /JavaScript` action opens perfectly and runs nothing. Every earlier test passed on that
bug. The audit now asserts `/S == /JavaScript` explicitly.

---

## Retrieval and refusal

| Claim | Value | Command |
|---|---|---|
| Passages indexed | 420 | `jq .n_passages out/index.json` |
| Passages printed in the PDF | 420 | same |
| Grounded temperature | 0.5 | `node eval/tune_grounded.js` |
| Overlap with cited passage at 0.5 | 17.1% of content terms | same |
| Overlap at 0.9 (the free-generation default) | 12.8% | same |
| Verbatim echo of the passage | 0 words at every setting tested | same |

The refusal rule: a passage must clear the BM25 score floor and contain at least two of the
query's distinctive terms. `eval/tune_grounded.js` and the demo both exercise it. Asking
"who won the 2018 world cup" produces a refusal with the match count that caused it.

---

## Speed

| Claim | Value | Command |
|---|---|---|
| Generation, 70 words | about 2.5 to 4 s | demo page, measured in the browser |
| Throughput | 10 to 25 words per second | same |
| Retrieval plus generation | under 6 s for 42 tokens | `node out/pdf_script_run.js` |

Measured under Node and Chrome on this machine on CPU. Acrobat has no typed arrays, so the
PDF is slower than the browser; the browser number is a lower bound on how the PDF feels.

---

## Where it is compared to prior art

`llm.pdf` by Evan Zhou runs a **135M parameter** model inside a PDF by compiling llama.cpp
to asm.js. It is a larger model and a more capable one.

This project is 552,480 parameters and **does not compile an existing runtime**. The
transformer, the quantiser, the binary weight format, the byte decoder, the attention and
feed-forward passes and the BM25 index are all written for this file. That is a smaller
model and a larger amount of original code. Both statements are true, and the honest
framing is that they made a different trade.

---

## Reproducing a run from nothing

```
python train/prepare_tinystories.py --max-stories 200000     # ~4 min, 42.5M tokens
python train/train.py --run tiny --steps 1600 --batch 64 --ctx 256 \
    --d-model 96 --n-layer 3 --n-head 6 --data-dir data/tinystories   # ~85 min, 14 threads
python train/build_index_tiny.py --print-stories 8000         # index + printed prose
python train/export.py --ckpt train/runs/tiny/model.pt \
    --vocab data/tinystories/vocab.json --mode int8
python pdf/build_pdf.py                                        # 8,090-page PDF + page map
python pdf/verify_pdf.py && python eval/pdf_offline_audit.py
```

The token arrays (85 MB) are not committed; they regenerate in the first step.
