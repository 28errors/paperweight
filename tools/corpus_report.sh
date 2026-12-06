#!/usr/bin/env bash
cd /mnt/c/Users/onfoe/paperweight/data || exit 1
echo "=== files:"
total=0
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f" | tr -d ' ')
  total=$((total + s))
  printf '%-16s %10s\n' "$f" "$s"
done
echo "---"
printf 'count %s   total %s bytes\n' "$(ls -1 pg*.txt | wc -l | tr -d ' ')" "$total"

echo
echo "=== any too small to be a book?"
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f" | tr -d ' ')
  if [ "$s" -lt 50000 ]; then
    printf 'SUSPECT %-14s %s bytes\n' "$f" "$s"
    head -c 200 "$f"
    echo
  fi
done
