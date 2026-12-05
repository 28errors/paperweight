# Paperweight — architecture

**One line.** A 110,784-parameter character-level transformer whose quantised weights are printed
into a PDF as text and whose entire inference engine (tokeniser, attention, softmax, sampling) is
written in the PDF's own embedded JavaScript, so that typing into a text field makes the document
autocomplete itself. No network, no host process, no external reader.

This is not a wrapper around an API. The model *is* the file.

---

## 1. The physical pipeline

```
   ┌─────────────────────── OFFLINE (Python, PyTorch, CPU) ────────────────────────┐
   │                                                                              │
   │  Gutenberg .txt ──► prepare.py ──► train.npy / val.npy  (uint16 ids, 41 vocab) │
   │                         │                                                    │
   │                         ▼                                                    │
   │                    train.py ──► model.pt   (float32, 110,784 params)          │
   │                         │                                                    │
   │                         ▼                                                    │
   │                    export.py ──► int8 blob + manifest ──► weights.js (b64)    │
   │                         │                                                    │
   │                         ▼                                                    │
   │                    build_pdf.py ─────────────────────────► paperweight.pdf    │
   └──────────────────────────────────────────────────────────────────────────────┘
                                                                      │
                                                                      ▼
   ┌──────────────────── AT RUNTIME (inside the PDF viewer) ───────────────────────┐
   │                                                                              │
   │  text field "prompt"        keyup / button                                     │
   │        │                        │                                              │
   │        └──────────┬─────────────┘                                             │
   │                   ▼                                                           │
   │        ┌──────────────────────┐    weights from PPW_B64 (base64 → int8)        │
   │        │  Acrobat JavaScript  │◄────────────────────────────────────────────┐  │
   │        │  ─────────────────   │                                             │  │
   │        │  decode(base64)      │                                             │  │
   │        │  dequantise → f32    │                                             │  │
   │        │  tokenise (char→id)  │──── argmax next-token ──┐                    │  │
   │        │  forward pass        │      (greedy / temp)   │  loop up to N      │  │
   │        │   · embed + pos      │                        │                    │  │
   │        │   · 2 × [LN→attn→LN→FFN]  ◄────────────────────┘                    │  │
   │        │   · softmax over vocab                                               │  │
   │        │  decode(ids→chars)   │                                             │  │
   │        └──────────┬───────────┘                                             │  │
   │                   ▼                                                           │
   │        field "output".value = completion      (no other side effect)          │
   └──────────────────────────────────────────────────────────────────────────────┘
```

The only moving parts are a PDF file and the reader's JavaScript interpreter.

---

## 2. Seven layers, each with an explicit contract

| # | Layer | Language | Contract it must satisfy |
|---|---|---|---|
| 1 | **Corpus** `data/` | Python | Normalised text, 41-symbol alphabet, deterministic train/val split by offset. Licensed (Gutenberg = public domain). |
| 2 | **Tokenizer** `train/prepare.py` + `pdf/js/tokenizer.js` | Python + JS | A character maps to exactly one id in both implementations; unknown characters map to `<unk>` = 2, never throw. |
| 3 | **Model** `train/model.py` | PyTorch | Uses only ops the JS kernel can mirror: matmul, softmax, layer-norm, GELU(tanh), embedding lookup, causal mask. |
| 4 | **Quantiser + packer** `train/export.py` | Python | int8 symmetric per-tensor, deterministic blob layout, manifest-driven offsets (JS hardcodes nothing). |
| 5 | **Inference kernel** `pdf/js/engine.js` | ES5 JS | Bit-comparable with PyTorch to ≤ 1e-4 max abs diff on logits; otherwise the parity test fails the build. |
| 6 | **PDF assembler** `pdf/build_pdf.py` | Python (reportlab) | Emits AcroForm fields + `/AA` JavaScript actions; the weight text and the kernel both live in the same document. |
| 7 | **Evaluation** `eval/` | Python | Perplexity, top-1, citation-free honesty checks; ablations vs a bigram baseline. Numbers land in `STATUS.md`. |

**The reason layer 5 exists in both languages:** a second implementation of the same forward pass is
the only way to prove the blob is faithful. If the JS kernel diverges from PyTorch, either the
quantiser or the kernel is wrong, and the parity test names which.

---

## 3. Parameter budget (the real design constraint)

The weights are printed as text, so the budget is *page count*, not VRAM.

| Tensor | Shape | Count |
|---|---|---|
| `tok_emb` (tied head) | 41 × 64 | 2,624 |
| `pos_emb` | 128 × 64 | 8,192 |
| per block: `ln1`, fused `attn` (3d×d), `proj`, `ln2`, `ff1` (4d×d), `ff2` (d×4d) | | 49,984 |
| × 2 blocks | | 99,968 |
| **total** | | **110,784** |

| Stage | Size |
|---|---|
| float32 checkpoint | 443 KB |
| int8 blob | 108 KB |
| base64 in PDF | 144 KB |
| A4 pages of weight text @ ~3.5 KB/page | **~42** |

Weight tying (the output projection *is* `tok_emb`) saves 2,624 params — small, but it also removes
one matrix from the JS kernel, which is a correctness win as well as a size win.

**Why not bigger:** 3 layers, d=96 would be 358 K params → 136 pages on CPU-only training in
minutes. Reported as a measured tradeoff in `docs/EXPERIMENTS.md`, not a guess.

---

## 4. Tokenisation, stated exactly

"Multiplying by a mathematical formula to get the tokenization" is, precisely:

1. **Encode** — each character maps to an integer id via a 41-entry table:
   `id(c) = stoi[c]`, with `<pad>=0, <bos>=1, <unk>=2` and the alphabet occupying 3…40.
2. **Forward** — `logits = TinyGPT(ids)[-1]` of shape `(41,)`.
3. **Tokenise** — the next token is `argmax_v logits[v]`, computed by scanning 41 floats.
4. **Decode** — `itos[id]` back to a character, append, repeat.

Step 3 is the "multiplication by a formula": the logits are produced by
`x_final · tok_embᵀ`, a `(64,) × (64×41)` matmul followed by a 41-way `argmax`. The same arithmetic
CPU-side produces the ground truth in `eval/parity.py`.

Sampling is greedy by default; a temperature variant divides logits by `T` before the max, using the
same 41-element loop.

---

## 5. Runtime constraints (honest, not hidden)

| Constraint | Consequence in the design |
|---|---|
| PDF JavaScript executes only in **Acrobat Reader / Acrobat Pro** (and partially Foxit). Chrome, Firefox and pdf.js **do not** run PDF JS. | The demo is a PDF that must be opened in Acrobat. This is documented in the README rather than pretended away. |
| Acrobat's engine is old-ish | JS is written in **ES5**: `var`, `function`, no arrow functions, no classes, no template literals, no `let`/`const`. |
| `atob` does not exist in Acrobat JS | A ~25-line base64 decoder is implemented in `engine.js` and unit-tested against Python's `base64`. |
| No `console` in some builds | Diagnostics go through `console.println` when available, otherwise to a hidden field. |
| Script size limits | The kernel is minified and kept under ~40 KB; the weight blob is data, not code, so it is not minified. |
| No file system, no network, no timers of consequence | No streaming, no caching across documents. Entire completion is computed in one blocking pass and limits `max_new` tokens. |

---

## 6. Forward pass, layer by layer

```
ids (T,) ──► tok_emb[ids] + pos_emb[0:T]              → x (T, 64)

for block in 0..1:
    h  = LayerNorm(x)                                  μ, σ over the 64-vector
    qkv = h·W_attnᵀ + b_attn                           (T, 192)
    q,k,v = split(qkv, 3)                              each (T, 64) → 4 heads × 16
    A  = softmax( q·kᵀ / √16  + causal_mask )          (4, T, T), −inf above diagonal
    x  = x + (A·v)·W_projᵀ + b_proj                    residual
    h  = LayerNorm(x)
    x  = x + GELU(h·W_ff1ᵀ + b_ff1)·W_ff2ᵀ + b_ff2      residual, 64→256→64

logits = x · tok_embᵀ                                  (T, 41)  ← tied weights
```

Every operation above has a line-for-line counterpart in `pdf/js/engine.js`; the parity test
(`eval/parity.py`) runs the same prompt through both and asserts `max|Δlogits| ≤ 1e-4`.

---

## 7. Failure modes and how each is handled

| Failure | Handling |
|---|---|
| Character not in the alphabet | `<unk>` id 2; never throws, never silently drops the character position. |
| Prompt longer than `ctx` | Truncate from the left (keep the most recent 128 chars) — the field shows a truncated marker. |
| NaN/Inf in a layer | Layer norm uses `eps=1e-5`; dequantised weights are clamped to the int8 range. A NaN guard aborts the pass and writes an error into the output field instead of printing garbage. |
| Model produces only `<unk>` | Output field shows a diagnostic rather than an empty string; counted as a failure in evaluation. |
| Viewer lacks PDF JS | The PDF renders as a normal document: the weight text is visible and legible, with an explanatory note. Degrades to an artefact rather than an error. |
| Script too slow | `max_new` capped; completion is O(max_new · T · d²) — measured, and reported. |
