#!/usr/bin/env bash
# The small model (4-bit language model, 192 image tokens) on all 2,000 episodes.
#   full_q4p_rec    with the watchdog  = the final system
#   full_q4p        without the watchdog, derived: only episodes in which a rule fired are played again
# Every step skips what is already finished, so this script can be started again after an interruption.
cd "$(dirname "$0")"
Q="--quant 4bit-llm --strip_hooks 1 --prune_layer 3 --keep 0.25 --keep_wrist 0.5"
until [ -s ../results_ext/scr_q4_L3_c12_w38/libero_10/summary.json ]; do sleep 30; done
./run_config.sh full_q4p_rec 50 $Q --recover both --video fail
[ -s ../results_ext/full_q4p_rec/libero_10/summary.json ] || exit 1
python3 analysis/derive_norec.py lists full_q4p_rec
./run_list.sh full_q4p_norec full_q4p_rec $Q
python3 analysis/derive_norec.py merge full_q4p_rec full_q4p_norec full_q4p
