#!/usr/bin/env bash
# Stop the v5 run launched at 26,000 steps. The plan changed: tokens_seen is
# steps*batch*ctx and is independent of corpus size, so 26,000 steps is 69 epochs on
# the new 6.19M corpus for 23 hours. Relaunching at ~4 epochs instead.
set -uo pipefail
pkill -f "train/train.py --run v5" && echo "TERM sent"
sleep 6
echo "remaining processes: $(ps aux | grep 'train.py' | grep -v grep | wc -l | tr -d ' ')"
echo "v5 dir:"
ls -1 /mnt/c/Users/onfoe/paperweight/train/runs/v5/ 2>/dev/null || echo "  (none)"
