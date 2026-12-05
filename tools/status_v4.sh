#!/usr/bin/env bash
# Compact training status. A script file because inline awk through wsl.exe loses
# its $ variables (they are expanded by the Windows shell first) and errors out.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

"$PY" tools/eta.py v4
echo -n "evals recorded: "
grep -c '"kind": "eval"' train/runs/v4/metrics.jsonl
echo "last eval:"
grep '"kind": "eval"' train/runs/v4/metrics.jsonl | tail -1
echo "checkpoints:"
for f in last.pt model.pt; do
  if [ -f "train/runs/v4/$f" ]; then
    printf '  %-10s %s bytes  %s\n' "$f" "$(stat -c %s "train/runs/v4/$f")" \
      "$(stat -c %y "train/runs/v4/$f" | cut -d. -f1)"
  fi
done
echo "memory:"
free -m | sed -n '2p'
