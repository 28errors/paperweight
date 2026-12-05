#!/usr/bin/env bash
# Run a Python entrypoint inside WSL with the project venv.
# usage: tools/wslpy.sh train/prepare.py --stats
set -uo pipefail
SCRIPT="$1"; shift
wsl.exe -d Ubuntu -u root -- bash -lc "cd /mnt/c/Users/onfoe/paperweight && /home/onfoe/.venvs/pageproof/bin/python '$SCRIPT' $*"
