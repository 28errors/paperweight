#!/usr/bin/env bash
# Measure the training job's actual memory footprint, which is what decides whether
# it can run alongside browser tabs.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python
wsl_used_before=$(free -m | awk '/Mem:/{print $3}')
echo "=== WSL used before: ${wsl_used_before} MB of $(free -m | awk '/Mem:/{print $2}') MB"

# 90 seconds of real training, then read the peak RSS
"$PY" train/train.py --run memprobe --steps 40 --batch 64 --ctx 256 \
  --d-model 96 --n-layer 3 --n-head 6 --data-dir data/tokenized_word \
  --eval-every 40 --eval-batches 4 --warmup 5 --threads 14 --ckpt-every 0 \
  >/tmp/memprobe.log 2>&1 &
PID=$!
sleep 55
echo "=== during training:"
ps -o rss=,pcpu= -p "$PID" 2>/dev/null | awk '{printf "  python RSS  %.0f MB   cpu %s%%\n", $1/1024, $2}' || echo "  (finished early)"
free -m | awk '/Mem:/{printf "  WSL total   %s MB\n  WSL used    %s MB\n  WSL free    %s MB\n", $2, $3, $4}'
wait $PID 2>/dev/null
echo "=== after:"
ps -o rss= -p "$PID" 2>/dev/null || echo "  process exited"
free -m | awk '/Mem:/{printf "  WSL used    %s MB\n", $3}'
tail -2 /tmp/memprobe.log
