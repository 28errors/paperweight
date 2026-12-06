#!/usr/bin/env bash
# Remove corpus files that fail the audit, with the reason recorded so the decision
# is reproducible rather than a mystery deletion.
#
# Rejected:
#   pg25328  91% non-ASCII (a Chinese text). English vocabulary cannot use the bytes,
#            and it would inflate the reported <unk> rate without adding signal.
#   pg30254  Victorian erotica. Public domain, but wrong content for a public repo.
#   pg1998   Nietzsche in translation. Philosophy aphorisms are not prose the model
#            needs, and the translation is dense with archaic constructions.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight/data || exit 1

for f in pg25328.txt pg30254.txt pg1998.txt; do
  if [ -f "$f" ]; then
    mv "$f" "$f.rejected"
    printf 'rejected %s\n' "$f"
  fi
done

echo
total=0; n=0
for f in pg*.txt; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f" | tr -d ' ')
  total=$((total + s)); n=$((n + 1))
done
printf '=== %s books, %s bytes\n' "$n" "$total"
printf '=== vs original 9,855,818 bytes: %.2fx\n' "$(echo "scale=2; $total/9855818" | bc)"
