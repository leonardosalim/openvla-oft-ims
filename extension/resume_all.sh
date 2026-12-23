#!/usr/bin/env bash
# After a power-off or reboot: clean up half-written files and restart every run that is not finished.
# Safe to run at any time when no run is active; finished work is skipped.
cd "$(dirname "$0")"
REPO=$(cd .. && pwd)
if docker ps --format '{{.Image}}' | grep -q openvla-oft-libero; then
    echo "a run is still active (docker ps); stop it first or wait"; exit 1
fi
# files written in the last seconds before a power loss come back empty; delete them and hand files back to the user
docker run --rm -v "$REPO":/workspace openvla-oft-libero:ext bash -c \
    "find /workspace/results_ext \( -name '*.npz' -o -name '*.mp4' -o -name '*.json' \) -size 0 -print -delete; chown -R $(id -u):$(id -g) /workspace/results_ext"
LOG=../results_ext/queue.log
# What is left runs one after the other: the speed measurement needs the GPU alone, then the held-out test.
# Finished parts are skipped. (full_rec and the full_q4p chain are finished; queue_final.sh is kept for reference.)
nohup bash -c "./run_clean.sh; ./queue_heldout.sh" >> $LOG 2>&1 &
echo "started; progress: tail -f $REPO/results_ext/queue.log   and   python3 extension/analysis/summarize.py full held_rec"
