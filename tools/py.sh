#!/usr/bin/env bash
# Run a Python file with the project venv. Usage: tools/py.sh train/prepare.py --stats
set -uo pipefail
cd "$HOME/paperweight" 2>/dev/null || cd /mnt/c/Users/onfoe/paperweight
exec "$HOME/.venvs/pageproof/bin/python" "$@"
