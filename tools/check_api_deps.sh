#!/usr/bin/env bash
set -uo pipefail
P=/home/onfoe/.venvs/pageproof/bin/python
for pkg in fastapi uvicorn prometheus_client pydantic; do
  "$P" -c "import $pkg; print('$pkg', getattr($pkg,'__version__','ok'))" 2>&1 | tail -1
done
