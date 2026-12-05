#!/usr/bin/env bash
# Render the first PDF page to a PNG for the README. poppler's pdftoppm is the only
# dependency and it is already installed.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
mkdir -p docs
pdftoppm -png -r 110 -f 1 -l 1 pdf/paperweight.pdf docs/cover
mv docs/cover-1.png docs/screenshot.png 2>/dev/null || mv docs/cover-01.png docs/screenshot.png
echo "wrote docs/screenshot.png"
ls -la docs/screenshot.png
