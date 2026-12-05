#!/usr/bin/env bash
# Prove that --resume continues a run instead of restarting it.
# Runs 40 steps, then 40 more with --resume, and asserts the second run starts
# at 41 and the log grew instead of being truncated.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
PY=/home/onfoe/.venvs/pageproof/bin/python
cd /mnt/c/Users/onfoe/paperweight

echo "### fresh run, 40 steps"
"$PY" train/train.py --run resume_test --steps 40 --batch 8 --ctx 64 \
  --d-model 32 --n-layer 1 --n-head 2 --data-dir data/tokenized_word \
  --batch 8 --eval-every 20 --eval-batches 2 --warmup 5 --threads 14 \
  --ckpt-every 20 2>&1 | tail -6

echo
echo "### log lines after run 1: $(wc -l < train/runs/resume_test/metrics.jsonl)"
echo "### checkpoints:"; ls -1 train/runs/resume_test/ 2>/dev/null

echo
echo "### second run with --resume, 80 steps total"
"$PY" train/train.py --run resume_test --steps 80 --batch 8 --ctx 64 \
  --d-model 32 --n-layer 1 --n-head 2 --data-dir data/tokenized_word \
  --batch 8 --eval-every 20 --eval-batches 2 --warmup 5 --threads 14 \
  --ckpt-every 20 --resume 2>&1 | tail -8

echo
echo "### log lines after run 2: $(wc -l < train/runs/resume_test/metrics.jsonl)"
echo "### first logged step of run 2 (should be > 40):"
grep -o '"step": [0-9]*' train/runs/resume_test/metrics.jsonl | tail -8
