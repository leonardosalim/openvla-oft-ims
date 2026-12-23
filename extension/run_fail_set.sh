#!/usr/bin/env bash
# Run the 71 episodes that failed in the midterm baseline under a given configuration
# (same scenes, thanks to reset replay), all in one process. Can be started again after an interruption.
#
# Usage: extension/run_fail_set.sh <name> [options of run_eval_ext.py ...]
#   e.g. extension/run_fail_set.sh rec_v1 --recover backoff
set -uo pipefail
cd "$(dirname "$0")"
NAME=${1:?name}; shift
mkdir -p ../results_ext/$NAME
echo "[$(date '+%F %T')] START $NAME"
./dock.sh python /workspace/extension/run_eval_ext.py --out_dir /workspace/results_ext/$NAME \
    --suite libero_spatial,libero_object,libero_goal,libero_10 \
    --episodes "/workspace/results_ext/lists/fail_{suite}.json" --video all "$@" >> ../results_ext/$NAME/run.log 2>&1
echo "[$(date '+%F %T')] END   $NAME exit=$?"
