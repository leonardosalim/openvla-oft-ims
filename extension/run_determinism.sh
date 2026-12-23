#!/usr/bin/env bash
# Is an episode's outcome fixed by its start state? Short tests on LIBERO-Spatial task 4,
# where episodes 18 and 19 failed in the midterm run:
#   seq:  episodes 0..19 in order, exactly as in the midterm run
#   skip: only episodes 18 and 19, with the 18 earlier env.reset() calls replayed
#   solo: only episodes 18 and 19, without replaying the earlier resets
cd "$(dirname "$0")"
R=/workspace/results_ext
E="python /workspace/extension/run_eval_ext.py --suite libero_spatial --video none"
./dock.sh $E --out_dir $R/determinism/seq  --episodes $R/lists/det_spatial_t4_seq.json > ../results_ext/determinism_seq.log 2>&1
./dock.sh $E --out_dir $R/determinism/skip --episodes $R/lists/det_spatial_t4_two.json > ../results_ext/determinism_skip.log 2>&1
./dock.sh $E --out_dir $R/determinism/solo --episodes $R/lists/det_spatial_t4_two.json --replay_resets 0 > ../results_ext/determinism_solo.log 2>&1
