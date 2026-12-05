#!/usr/bin/env bash
# Publish the web demo to a gh-pages branch containing nothing but the static files.
# A separate branch keeps the main tree clean (no docs/ folder, no build output) and
# still gives Pages a "/" root to serve.
set -euo pipefail
cd /mnt/c/Users/onfoe/paperweight
PY=/home/onfoe/.venvs/pageproof/bin/python

test -f web/index.html || { echo "web/index.html missing"; exit 1; }
test -f web/weights.js || { echo "web/weights.js missing, run the export first"; exit 1; }

WT=$(mktemp -d)
git worktree add -f "$WT" gh-pages 2>/dev/null || {
  git branch -D gh-pages 2>/dev/null || true
  git worktree add -b gh-pages "$WT" HEAD --no-checkout >/dev/null 2>&1
  ( cd "$WT" && git checkout --orphan gh-pages && git rm -rf . -q 2>/dev/null || true )
}

cp web/index.html web/kernel.js web/weights.js "$WT"/
cd "$WT"
git add -A
git -c user.email="120723622+28errors@users.noreply.github.com" \
    -c user.name="28errors" \
    commit -q -m "publish web demo" || echo "nothing to commit"
git push -f origin gh-pages 2>&1 | tail -3
echo "files on branch:"; git ls-files
