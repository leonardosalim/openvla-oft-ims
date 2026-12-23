#!/usr/bin/env bash
# Re-run the 71 episodes that failed in the midterm baseline, with the unmodified policy,
# and record a per-step trace and a video of each. Used for the stall diagnosis.
cd "$(dirname "$0")"
for S in libero_spatial libero_object libero_goal libero_10; do
    ./dock.sh python /workspace/extension/run_eval_ext.py --out_dir /workspace/results_ext/fail_rerun/$S \
        --suite $S --episodes /workspace/results_ext/lists/fail_$S.json --video all \
        > ../results_ext/fail_rerun_$S.log 2>&1
done
