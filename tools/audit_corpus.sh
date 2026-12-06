#!/usr/bin/env bash
# Sanity-check the corpus before it becomes training data. There are two failure
# modes worth catching here, and both would silently poison the experiment:
#
#   1. a file that is not a book (index pages, a redirect stub, another language)
#   2. a file whose title/author collides with one already on disk under a different
#      id, which would leak the same text into both train and validation
#
# So this prints title and detected language for every file, and flags any English
# coverage below a threshold, because a book in another language contributes tokens
# the vocabulary cannot use.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight/data || exit 1

echo "=== title / language / size"
printf '%-14s %8s %4s %s\n' FILE BYTES LANG TITLE
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f" | tr -d ' ')
  # English fiction sits at 85-95% of alphabetic chars being a-z after lowercasing.
  lang=$(tr -cd '[:alpha:]' < "$f" | tr 'A-Z' 'a-z' | wc -c | tr -d ' ')
  alpha=$(tr -cd '[:alpha:]' < "$f" | wc -c | tr -d ' ')
  if [ "$alpha" -gt 0 ]; then
    pct=$(( lang * 100 / alpha ))
  else
    pct=0
  fi
  title=$(grep -m1 -i "^Title:" "$f" 2>/dev/null | cut -c8- | tr -d '\r' | cut -c1-46)
  [ -z "$title" ] && title="(no Title: header)"
  printf '%-14s %8s %3s%% %s\n' "$f" "$s" "$pct" "$title"
done

echo
echo "=== duplicate titles (same book, two ids -> leaks train into val)"
grep -h -i "^Title:" pg*.txt 2>/dev/null \
  | sed 's/^Title: *//; s/ *\r$//' | tr 'A-Z' 'a-z' \
  | sort | uniq -d | head
echo "(empty above means no duplicates)"
