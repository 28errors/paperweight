#!/usr/bin/env bash
# The first fetch script word-split a multi-line list, so book titles became fake
# ids and produced ~50 failed downloads. Failures were rm'd, but confirm that, because
# any surviving pg*.txt gets globbed into the corpus by prepare_word.py and would
# contribute garbage tokens with no warning.
#
# A real Gutenberg file always has a "Project Gutenberg eBook" header, so that is the
# test: anything without it is junk regardless of its size.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight/data || exit 1

echo "=== all pg*.txt that do NOT look like a Gutenberg book:"
bad=0
for f in pg*.txt; do
  [ -f "$f" ] || continue
  if ! head -c 2000 "$f" | grep -q "Project Gutenberg"; then
    printf '  JUNK %-20s %s bytes\n' "$f" "$(wc -c < "$f" | tr -d ' ')"
    bad=$((bad + 1))
  fi
done
[ "$bad" -eq 0 ] && echo "  none"

echo
echo "=== files under 50k (below --min-chars, will be skipped anyway):"
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f" | tr -d ' ')
  [ "$s" -lt 50000 ] && printf '  %-20s %s\n' "$f" "$s"
done

echo
echo "=== .rejected files (excluded by the .txt glob):"
ls -1 *.rejected 2>/dev/null || echo "  none"
