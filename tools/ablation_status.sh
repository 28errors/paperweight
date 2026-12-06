#!/usr/bin/env bash
# Depth ablation status. A script file because $r inside a for loop gets eaten by the
# Windows shell before it reaches bash, which is why inline loops keep printing "no file".
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1

for r in depth3 depth6; do
  echo "=== $r"
  f="train/runs/$r/metrics.jsonl"
  m="train/runs/$r/meta.json"
  if [ -f "$m" ]; then
    /home/onfoe/.venvs/pageproof/bin/python -c "
import json,sys
d=json.load(open('$m'))
print('  n_params', d.get('n_params'), 'steps', d.get('steps'))
" 2>/dev/null
  fi
  if [ -f "$f" ]; then
    echo "  latest: $(tail -1 "$f")"
    echo "  evals:"
    grep '"kind": "eval"' "$f" 2>/dev/null | tail -4 | sed 's/^/    /'
  else
    echo "  no metrics file"
  fi
  echo
done

echo "=== running now"
ps -eo etime,cmd | grep train.py | grep -v grep | sed 's/^/  /' || echo "  nothing"
