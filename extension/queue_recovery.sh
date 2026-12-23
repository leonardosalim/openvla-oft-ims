#!/usr/bin/env bash
# Recovery experiments on the 71 failed baseline episodes, one after another.
# Every step skips what is already finished, so this script can be started again after an interruption.
cd "$(dirname "$0")"
# wait for the stall-rule run that is already in progress (two full-precision models do not fit on the GPU together)
until [ -s ../results_ext/rec_v1/libero_10/summary.json ]; do sleep 20; done
./run_fail_set.sh rec_v2 --recover regrasp      # empty-grasp rule only
./run_fail_set.sh rec_both --recover both       # both rules
