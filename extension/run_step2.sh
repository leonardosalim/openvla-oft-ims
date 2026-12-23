#!/usr/bin/env bash
# Step 2: (a) re-run the Spatial failures with reset replay, (b) run 2 episodes per task on all suites with
# the unmodified policy and save every 2nd model input for the offline experiments.
cd "$(dirname "$0")"
./dock.sh python /workspace/extension/run_eval_ext.py --out_dir /workspace/results_ext/fail_rerun/libero_spatial \
    --suite libero_spatial --episodes /workspace/results_ext/lists/fail_libero_spatial.json --video all \
    > ../results_ext/fail_rerun_libero_spatial.log 2>&1
./run_config.sh obs_collect 2 --save_obs_every 2 --video none
