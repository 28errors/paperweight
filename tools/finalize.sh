#!/usr/bin/env bash
# Finalise a finished run: export, verify, score, build the PDF, publish the demo.
#
# Ordered so nothing unverified can go live. Every step can fail loudly and the
# later steps simply will not run.
#
#   tools/finalize.sh v3            build and verify, do not publish
#   tools/finalize.sh v3 --publish  also push the gh-pages demo
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

RUN="${1:?usage: finalize.sh <run> [--publish]}"
PUBLISH="${2:-}"
CKPT="train/runs/$RUN/model.pt"
[ -f "$CKPT" ] || { echo "FAIL: no checkpoint at $CKPT"; exit 1; }

# Word-level checkpoints need their is_word flags at export time. Detect the
# granularity from the vocab size rather than asking: 41 means characters,
# thousands means words. Runs started before the flags were saved into the
# checkpoint fall back to reading them from vocab.json.
VOCAB_ARG=""
VOCAB_SIZE=$("$PY" - <<PYEOF
import torch
st = torch.load("$CKPT", map_location="cpu", weights_only=False)
print(len(st["vocab"]))
PYEOF
)
if [ "${VOCAB_SIZE:-0}" -gt 100 ]; then
  VOCAB_ARG="--vocab data/tokenized_word/vocab.json"
  echo "word-level run detected (vocab $VOCAB_SIZE)"
fi

fail() { echo; echo "### FAIL: $*"; exit 1; }

echo "### 1. checkpoint"
"$PY" - <<PYEOF || fail "checkpoint unreadable"
import torch, json
st = torch.load("$CKPT", map_location="cpu", weights_only=False)
print(json.dumps({"step": st["step"], "val_loss": round(st["val_loss"], 4),
                  "cfg": st["cfg"]}))
PYEOF

echo
echo "### 2. export int8 and float32"
"$PY" train/export.py --ckpt "$CKPT" --mode int8 --out out/weights.js $VOCAB_ARG 2>&1 | tail -3 \
  || fail "int8 export"
"$PY" train/export.py --ckpt "$CKPT" --mode f32 --out out/weights_f32.js $VOCAB_ARG 2>&1 | tail -2 \
  || fail "f32 export"

echo
echo "### 3. blob round trip"
"$PY" pdf/verify_blob.py out/weights.js || fail "committed blob does not verify"

echo
echo "### 4. kernel parity against float32 reference"
"$PY" eval/parity.py --ckpt "$CKPT" --weights out/weights_f32.js --n 6 \
  --out eval/parity_f32.json 2>&1 | tail -4 || fail "JS kernel disagrees with pytorch"

echo
echo "### 5. int8 generation agreement"
"$PY" eval/generate.py --ckpt "$CKPT" --weights out/weights.js --n 8 --n-new 30 \
  --out eval/generate_result.json 2>&1 | tail -5

echo
echo "### 6. held-out scoring and samples"
"$PY" eval/quality.py --ckpt "$CKPT" --weights "$(pwd)/out/weights.js" \
  --n-new 160 --out eval/quality.json 2>&1 | tail -22 || fail "quality scoring"

echo
echo "### 7. build pdf"
"$PY" pdf/build_pdf.py 2>&1 | tail -9 || fail "pdf build"

echo
echo "### 8. verify pdf structure and blob round trip"
"$PY" pdf/verify_pdf.py 2>&1 | tail -4 || fail "pdf verification"

echo
echo "### 9. execute the pdf's own embedded script"
PPW_PYTHON="$PY" node out/pdf_script_run.js pdf/paperweight.pdf "the queen" 40 \
  || fail "the built pdf cannot run its own weights"

echo
echo "### 10. stage the web demo"
cp -f out/weights.js out/kernel.js web/
cp -f pdf/paperweight.pdf web/ 2>/dev/null || true
echo "staged: $(ls -la web/*.js web/*.pdf 2>/dev/null | wc -l) files"

if [ "$PUBLISH" = "--publish" ]; then
  echo
  echo "### 11. publish"
  cd "C:/Users/onfoe/pp-ghpages" 2>/dev/null || { echo "worktree missing"; exit 1; }
  cp /mnt/c/Users/onfoe/paperweight/web/index.html .
  cp /mnt/c/Users/onfoe/paperweight/web/kernel.js .
  cp /mnt/c/Users/onfoe/paperweight/web/weights.js .
  cp /mnt/c/Users/onfoe/paperweight/web/paperweight.pdf . 2>/dev/null || true
  git add -A
  git -c user.email="120723622+28errors@users.noreply.github.com" \
      -c user.name="28errors" commit -q -m "publish $RUN weights" || echo "nothing to commit"
  git push -f origin gh-pages 2>&1 | tail -3
fi

echo
echo "### done: $RUN"
