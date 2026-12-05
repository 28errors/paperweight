#!/usr/bin/env bash
# Compact status for both runs. Cheap enough to call often.
cd /mnt/c/Users/onfoe/paperweight || exit 1
for run in v2 v3; do
  f="train/runs/$run/metrics.jsonl"
  [ -f "$f" ] || { echo "$run: no log yet"; continue; }
  last=$(tail -1 "$f")
  ev=$(grep '"kind": "eval"' "$f" | tail -1)
  [ -z "$ev" ] && ev="(no eval yet)"
  tput=$(wc -l < "$f")
  echo "$run  lines=$tput"
  echo "   last: $last"
  echo "   eval: $ev"
done
echo "--- load / memory"
uptime | sed 's/^ *//'
free -m | awk '/Mem:/{printf "mem used %s MB of %s MB\n",$3,$2}'
