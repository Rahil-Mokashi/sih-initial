#!/bin/bash
# Watcher for the epoch-39-replica run (configs/_scratch_exp01a_epoch39_replica.yaml).
# Polls for each target epoch's checkpoint, runs the mean-pred/correlation
# diagnostic against it, and prints one SUMMARY line per epoch to stdout
# (the event stream a Monitor call watches). Also watches the training
# log for failure signatures so a crash doesn't look like silence.
set -u

EPOCHS_DIR="data/processed/checkpoints/_scratch_exp01a_epoch39_replica/epochs"
TRAIN_LOG="logs/_scratch_exp01a_epoch39_replica.log"
DIAG_LOG="logs/_diag_epoch39_replica_progress.log"
MAX_WAIT_SECONDS=$((4 * 3600))  # generous vs. the ~45min/epoch estimate -- catches a real stall, not a slow epoch

echo "WATCHER_STARTED targets=5,10,15"

for target in 5 10 15; do
  ckpt="$EPOCHS_DIR/epoch_$(printf '%04d' "$target").pt"
  echo "WAITING_FOR_EPOCH $target"
  waited=0
  while [ ! -f "$ckpt" ]; do
    if grep -qiE "Traceback|CUDA out of memory|ERROR:" "$TRAIN_LOG" 2>/dev/null; then
      echo "TRAINING_FAILURE detected before epoch $target"
      tail -30 "$TRAIN_LOG"
      exit 1
    fi
    if [ ! -f "$TRAIN_LOG" ]; then
      echo "TRAINING_LOG_MISSING $TRAIN_LOG -- training process may not have started"
    fi
    sleep 60
    waited=$((waited + 60))
    if [ "$waited" -ge "$MAX_WAIT_SECONDS" ]; then
      echo "STALLED waiting for epoch $target after ${waited}s with no checkpoint and no detected error"
      tail -20 "$TRAIN_LOG" 2>/dev/null
      exit 1
    fi
  done
  echo "CHECKPOINT_READY epoch=$target -- running diagnostic"
  venv/Scripts/python.exe scripts/_diag_epoch39_replica_progress.py --checkpoint "$ckpt" --epoch-label "$target" >> "$DIAG_LOG" 2>&1
  tail -1 "$DIAG_LOG"
done

echo "WATCHER_DONE all target epochs (5-30) processed"
