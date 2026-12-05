#!/usr/bin/env bash
# Start the API, exercise every endpoint, and check the metrics actually move.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python

"$PY" -m uvicorn api.service:app --host 127.0.0.1 --port 8021 \
  --log-level warning >/tmp/ppw_api.log 2>&1 &
API=$!
trap 'kill $API 2>/dev/null' EXIT

for i in $(seq 1 40); do
  curl -sf -m 2 http://127.0.0.1:8021/healthz >/dev/null 2>&1 && break
  sleep 0.5
done

echo "=== healthz"
curl -s http://127.0.0.1:8021/healthz; echo

echo "=== readyz"
curl -s http://127.0.0.1:8021/readyz; echo

echo "=== ask: should answer"
curl -s -X POST http://127.0.0.1:8021/ask -H 'content-type: application/json' \
  -d '{"question":"a white rabbit with pink eyes"}' \
  | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print("answered",d["answered"],"| book",(d["citation"] or {}).get("book"),"| ms",d["timings_ms"])'

echo "=== ask: should abstain"
curl -s -X POST http://127.0.0.1:8021/ask -H 'content-type: application/json' \
  -d '{"question":"what is the capital of france"}' \
  | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print("answered",d["answered"],"| reason",d["reason"][:60])'

echo "=== ask: empty question rejected"
curl -s -o /dev/null -w '  status %{http_code}\n' -X POST http://127.0.0.1:8021/ask \
  -H 'content-type: application/json' -d '{"question":""}'

echo "=== metrics (non-zero counters?)"
curl -s http://127.0.0.1:8021/metrics | grep -E '^ppw_(answered|abstentions|requests)_total' | head -6
echo "  latency buckets recorded:"
curl -s http://127.0.0.1:8021/metrics | grep -E '^ppw_ask_seconds_count' | head -2
curl -s http://127.0.0.1:8021/metrics | grep -E '^ppw_stage_seconds_count' | head -4
