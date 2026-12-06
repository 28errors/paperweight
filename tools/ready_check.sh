#!/usr/bin/env bash
# What is actually shipped right now vs what the tiny run produced.
# "Ready" means the model is inside the PDF and the PDF verifies, not that a checkpoint exists.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

echo "=== checkpoints"
for r in v5 tiny; do
  f="train/runs/$r/model.pt"
  if [ -f "$f" ]; then
    printf '  %-6s %8s bytes  ' "$r" "$(stat -c%s "$f")"
    "$PY" -c "
import torch,json
ck=torch.load('$f',map_location='cpu',weights_only=False)
raw=ck['cfg']; c=raw if isinstance(raw,dict) else raw.__dict__
n=sum(p.numel() for p in ck['state'].values() if p.dim()>1)
print('step',ck.get('step'),'vocab',c.get('vocab_size'),'params~',n)
" 2>&1 | tail -1
  else
    echo "  $r MISSING"
  fi
done

echo
echo "=== exports present in out/"
ls -l out/weights.js out/kernel.js out/retrieval_index.js 2>/dev/null | awk '{printf "  %-28s %10s B\n", $9, $5}'

echo
echo "=== vocab each export expects"
for f in out/*.js; do
  case "$f" in
    *weights*) head -c 400 "$f" | grep -o '"vocab_size":[0-9]*' | head -1 | sed "s|^|  $(basename $f) |" ;;
  esac
done

echo
echo "=== shipped PDF"
if [ -f pdf/paperweight.pdf ]; then
  printf '  %s bytes  ' "$(stat -c%s pdf/paperweight.pdf)"
  "$PY" -c "
import pikepdf
p=pikepdf.open('pdf/paperweight.pdf')
print(len(p.pages),'pages')
" 2>&1 | tail -1
else
  echo "  no PDF built"
fi

echo
echo "=== corpus the shipped retrieval index covers"
"$PY" -c "
import json,pathlib
p=pathlib.Path('data/index/index.json')
if p.exists():
    d=json.loads(p.read_text())
    n=d.get('passages') or len(d.get('docs',[]))
    print('  passages:',n if isinstance(n,int) else len(n))
else:
    print('  no index')
" 2>&1 | tail -2

echo
echo "=== git"
"/c/Program Files/Git/cmd/git.exe" status --porcelain 2>/dev/null | head -12
echo "  branch: $("/c/Program Files/Git/cmd/git.exe" rev-parse --abbrev-ref HEAD)"
echo "  head:   $("/c/Program Files/Git/cmd/git.exe" log -1 --format=%h\ %s)"
