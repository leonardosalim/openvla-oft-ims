#!/usr/bin/env bash
# Re-run the episodes listed by extension/analysis/derive_norec.py (those in which a watchdog rule fired, plus
# control episodes) with the watchdog switched off. Same scenes, thanks to reset replay. Can be started again.
#
# Usage: extension/run_list.sh <new name> <name of the run with watchdog> [model options of run_eval_ext.py ...]
#   e.g. extension/run_list.sh full_q4p_norec full_q4p_rec --quant 4bit-llm --strip_hooks 1 --prune_layer 3 --keep 0.25 --keep_wrist 0.5
set -uo pipefail
cd "$(dirname "$0")"
NAME=${1:?name}; FROM=${2:?run with watchdog}; shift 2
mkdir -p ../results_ext/$NAME
echo "[$(date '+%F %T')] START $NAME"
./dock.sh python /workspace/extension/run_eval_ext.py --out_dir /workspace/results_ext/$NAME \
    --suite libero_spatial,libero_object,libero_goal,libero_10 \
    --episodes "/workspace/results_ext/lists/${FROM}_fired_{suite}.json" --video none --recover none "$@" >> ../results_ext/$NAME/run.log 2>&1
echo "[$(date '+%F %T')] END   $NAME exit=$?"
