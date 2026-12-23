#!/usr/bin/env bash
# Evaluate one configuration on the LIBERO suites, all in one process (the model is loaded once).
# Finished suites are skipped and an interrupted suite continues where it stopped,
# so after a crash or power loss the same command can simply be started again.
#
# Usage: extension/run_config.sh <name> <trials_per_task> [options of run_eval_ext.py ...]
#   e.g. extension/run_config.sh base_rerun 50
#        extension/run_config.sh q4_keep50 50 --quant 4bit-llm --keep 0.5
# Env:  SUITES="libero_spatial,libero_10"   to run only some suites
set -uo pipefail
cd "$(dirname "$0")"
NAME=${1:?name}; TRIALS=${2:?trials per task}; shift 2
SUITES=${SUITES:-"libero_spatial,libero_object,libero_goal,libero_10"}
mkdir -p ../results_ext/$NAME
echo "[$(date '+%F %T')] START $NAME"
./dock.sh python /workspace/extension/run_eval_ext.py --out_dir /workspace/results_ext/$NAME --suite $SUITES \
    --trials $TRIALS "$@" >> ../results_ext/$NAME/run.log 2>&1
echo "[$(date '+%F %T')] END   $NAME exit=$?"
