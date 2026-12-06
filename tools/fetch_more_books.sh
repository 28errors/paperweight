#!/usr/bin/env bash
# Fetch 10 more Gutenberg books. Picked for length and for being clearly public
# domain in the US, and deliberately from genres the current ten do not cover
# (adventure, gothic, satire, children's, colonial) so the extra tokens buy
# vocabulary breadth and not just more of the same sentences.
#
# None of these may be in VAL_BOOKS (98, 74) and none may duplicate what is already
# on disk, otherwise the by-book holdout silently changes meaning.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight/data || exit 1

# id:title:reason
BOOKS="
1513:Dracula:gothic, dialogue heavy
2701-already-have-placeholder:skip
36:The War of the Worlds:science fiction, plain prose
16643:Anne of Green Gables:children's, different register
2542:A Doll's House:stage dialogue
5200:Metamorphosis:short, translated
1232:The Prince:translated non-fiction
219:Heart of Darkness:stream of consciousness
174:The Picture of Dorian Gray:gothic society
120:Treasure Island:adventure
768:Wuthering Heights:mixed narration
"

echo "=== fetching"
for line in $BOOKS; do
  id="${line%%:*}"
  title="${line#*:}"; title="${title%%:*}"
  [ "$id" = "2701-already-have-placeholder" ] && continue
  f="pg${id}.txt"
  if [ -s "$f" ]; then
    echo "  $f exists ($(wc -c < "$f") chars), skipping"
    continue
  fi
  # Gutenberg redirects /cache/epub/N/pgN.txt to the latest revision; follow it.
  code=$(curl -sL -m 120 -w "%{http_code}" -o "$f" \
         "https://www.gutenberg.org/cache/epub/${id}/pg${id}.txt")
  size=$(wc -c < "$f" 2>/dev/null || echo 0)
  if [ "$code" != "200" ] || [ "$size" -lt 20000 ]; then
    echo "  FAILED $f http=$code size=$size"
    rm -f "$f"
  else
    echo "  ok $f $size chars  ($title)"
  fi
  sleep 1
done

echo
echo "=== corpus now"
total=0
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f")
  total=$((total + s))
  printf "  %-14s %9d\n" "$f" "$s"
done
echo "  TOTAL          $total"
