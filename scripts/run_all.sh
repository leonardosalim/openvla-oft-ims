#!/usr/bin/env bash
# Full reproduction: all four LIBERO suites with the paper's protocol (50 trials per task, 500 per suite).
# Suites that already have a summary.json are skipped, so the script can be re-run after an interruption.
# Usage: scripts/run_all.sh [trials_per_task] [suite ...]
#   default: 50 trials, order libero_spatial libero_object libero_goal libero_10
set -uo pipefail

TRIALS=${1:-50}
shift || true
SUITES=("$@")
[ ${#SUITES[@]} -eq 0 ] && SUITES=(libero_spatial libero_object libero_goal libero_10)
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)

for SUITE in "${SUITES[@]}"; do
    if [ -f "$REPO_DIR/results/${SUITE}_${TRIALS}trials/summary.json" ]; then
        echo "[$(date '+%F %T')] SKIP  $SUITE (already finished)"
        continue
    fi
    echo "[$(date '+%F %T')] START $SUITE ($TRIALS trials/task)"
    "$REPO_DIR/scripts/run_suite.sh" "$SUITE" "$TRIALS" > /dev/null 2>&1
    echo "[$(date '+%F %T')] END   $SUITE exit=$?"
done
echo "[$(date '+%F %T')] ALL DONE"
