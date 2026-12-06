#!/usr/bin/env bash
# Second batch: get the corpus from ~12.3M to ~20M chars so training tokens roughly
# double. Same rules as the first batch: long, English, public domain in the US, and
# from genres the corpus does not already cover heavily. VAL_BOOKS is 98 and 74, so
# nothing here may use those ids.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight/data || exit 1

IDS="768 120 1400 205 1080 25328 158 45 16328 1952 2554 28054 514 4300 1998 30254 16 2814 159 160 3600 4217 1250 766 114 271 541 1001 244 1260x"

echo "=== fetching batch 2"
for id in $IDS; do
  case "$id" in *x) continue;; esac
  f="pg${id}.txt"
  if [ -s "$f" ]; then
    printf '  %-14s already have (%s chars)\n' "$f" "$(wc -c < "$f" | tr -d ' ')"
    continue
  fi
  code=$(curl -sL -m 150 -w "%{http_code}" -o "$f" \
         "https://www.gutenberg.org/cache/epub/${id}/pg${id}.txt")
  size=$(wc -c < "$f" 2>/dev/null | tr -d ' ')
  [ -z "$size" ] && size=0
  if [ "$code" != "200" ] || [ "$size" -lt 50000 ]; then
    printf '  FAIL %-14s http=%s size=%s\n' "$f" "$code" "$size"
    rm -f "$f"
  else
    printf '  ok   %-14s %9s\n' "$f" "$size"
  fi
  sleep 1
done

echo
total=0; n=0
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f" | tr -d ' ')
  total=$((total + s)); n=$((n + 1))
done
printf '=== %s books, %s bytes total\n' "$n" "$total"
