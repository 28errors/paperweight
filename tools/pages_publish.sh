#!/usr/bin/env bash
# Publish the web demo to a gh-pages branch. Verbose on purpose: the first attempt
# failed inside a quiet subshell and reported nothing.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1

echo "== files"
ls -la web/

WT=/tmp/pp-ghpages
rm -rf "$WT"
git worktree prune
git worktree add -f "$WT" --detach 2>&1 | tail -2
cd "$WT" || exit 1
git checkout --orphan gh-pages 2>&1 | tail -2
git rm -rf . >/dev/null 2>&1
cp /mnt/c/Users/onfoe/paperweight/web/index.html .
cp /mnt/c/Users/onfoe/paperweight/web/kernel.js .
cp /mnt/c/Users/onfoe/paperweight/web/weights.js .
printf '%s\n' "" > .nojekyll
git add -A
echo "== staged"
git ls-files
git -c user.email="120723622+28errors@users.noreply.github.com" \
    -c user.name="28errors" commit -q -m "publish web demo"
echo "== commit rc=$?"
git log --oneline -2
echo "== push"
git push -f origin gh-pages 2>&1 | tail -4
