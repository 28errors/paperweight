# Verifying paperweight without trusting it

Everything in the README is a claim. This file lists the commands that check each
claim, so you can re-run them rather than believe me. All of it runs offline except
the one command that downloads a tokeniser for the pretrained comparison.

## 1. Does the JavaScript actually implement the same model as PyTorch?

This is the load-bearing check. It compares logits from the ES5 kernel against
PyTorch, using an **unquantised** float32 export so quantisation noise cannot mask a
real bug.

```bash
python train/export.py --ckpt train/runs/v4/model.pt --mode f32 --out out/weights_f32.js
python eval/parity.py --weights out/weights_f32.js --n 6
```

Expect `"failures": 0` and a max absolute difference around `1e-05`. If this fails,
the weights in the PDF are decoration and nothing else in the project is meaningful.

**Why float32 and not int8:** int8 quantisation deliberately changes the numbers, so
it cannot be compared against PyTorch at 1e-4. Comparing the two exports separately is
what separates "the port has a bug" from "the quantiser is coarse". Without that split
every mismatch looks identical.

## 2. What does quantisation actually cost?

```bash
python eval/generate.py --weights out/weights.js --n 8 --n-new 30
```

Expect 5 of 8 prompts character-identical and about 90% overall agreement. Divergence
partway through a completion is expected: int8 error accumulates one token at a time.

## 3. Does the shipped PDF work, with its own bytes?

This extracts the `/AA/Open` stream from the built file and runs it under Node
against a stub of Acrobat's field API. Not a source copy.

```bash
python pdf/verify_pdf.py
node out/pdf_ask_run.js pdf/paperweight.pdf "a white rabbit with pink eyes"
```

`verify_pdf.py` checks 11 structural properties including a byte-for-byte round trip
of the weight blob out of the PDF's own script text. `pdf_ask_run.js` should print an
answer, a citation naming `pg11 #5`, and `cited tokens=...`.

## 4. Does the ES5 retrieval rank the same passages as the Python reference?

```bash
python eval/retrieval_parity.py
```

Expect `12/12 queries rank identically`. The citation shown in the demo is only
honest if the passage named is the one the model was conditioned on, and this is what
pins that.

## 5. Does the abstraction rule actually refuse?

```bash
bash tools/test_grounded.sh
```

Five in-domain questions should cite. Six out-of-domain questions, including
"what is the capital of france" and "explain quantum entanglement", should refuse with
a reason. One known failure: `"who won the 2018 world cup"` is wrongly answered, and
that is documented rather than hidden.

## 6. Is the model better than a baseline?

```bash
python eval/evaluate.py --ckpt train/runs/v2/model.pt
```

Prints a bigram count model beside the trained model on the same held-out books.
The bigram baseline exists because a small language model looks fine in isolation.

## 7. Are the pretrained weights actually worse here?

```bash
python eval/teacher_check.py
```

Compares bits per character for distilgpt2, gpt2 and this model on the same held-out
prose. This is the check that justified not distilling, and it produced the
uncomfortable result that a 744K model at 12% training beats an 82M pretrained model
on this corpus.

## 8. Do the metrics move?

```bash
bash tools/test_api.sh
```

Starts the FastAPI service, drives every endpoint, and asserts the Prometheus counters
increment. Includes a 422 validation check on an empty question.

## Rebuilding everything from scratch

```bash
python train/prepare_word.py          # corpus and vocabulary
python train/train.py --run v4 --data-dir data/tokenized_word --resume --ckpt-every 250
python train/export.py --ckpt train/runs/v4/model.pt --mode int8 --out out/weights.js \
    --vocab data/tokenized_word/vocab.json
python train/build_index.py           # the 420-passage BM25 index
python pdf/build_pdf.py               # the artifact
python pdf/verify_pdf.py              # and verify it
```

`tools/finalize.sh v4` runs all of that in order and stops at the first failure.
Add `--publish` to also push the browser demo to GitHub Pages.
