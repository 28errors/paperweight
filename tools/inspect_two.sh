#!/usr/bin/env bash
cd /mnt/c/Users/onfoe/paperweight/data || exit 1
echo "=== pg25328 header:"
head -c 320 pg25328.txt
echo
echo "--- byte composition:"
total=$(wc -c < pg25328.txt | tr -d ' ')
nonascii=$(LC_ALL=C tr -d '\000-\177' < pg25328.txt | wc -c | tr -d ' ')
echo "total $total  non-ascii $nonascii"
echo
echo "=== pg30254 header:"
head -c 420 pg30254.txt
echo
echo "--- line count and sample line:"
wc -l < pg30254.txt | xargs echo "lines:"
sed -n '60p' pg30254.txt | cut -c1-100
