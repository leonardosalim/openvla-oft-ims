#!/usr/bin/env bash
# Print the evidence for the reproduction: the final lines written by the authors' unmodified
# evaluation script (run_libero_eval.py) for each suite, plus the GPU and the per-episode log counts.
# Usage: scripts/show_proof.sh
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_DIR/results" || exit 1

echo "\$ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in libero_spatial libero_object libero_goal libero_10; do
    log=$(ls "${s}_50trials"/experiments/logs/EVAL-*.txt)
    echo
    echo "\$ tail -3 $log"
    tail -3 "$log"
    echo "  (episodes.jsonl: $(wc -l < "${s}_50trials/episodes.jsonl") episodes, $(grep -c '"success": true' "${s}_50trials/episodes.jsonl") successes; finished $(date -r "$log" '+%F %H:%M'))"
done
