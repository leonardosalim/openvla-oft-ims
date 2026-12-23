#!/usr/bin/env bash
# Short closed-loop tests of the compression settings: the first 5 episodes of each of the 40 tasks
# (200 episodes per setting, same scenes as the midterm run). Used to choose the setting for the full run.
# Every step skips what is already finished, so this script can be started again after an interruption.
cd "$(dirname "$0")"
Q="--quant 4bit-llm --strip_hooks 1 --video none"
./run_config.sh scr_q4_full        5 $Q
./run_config.sh scr_q4_L3_c38_w62  5 $Q --prune_layer 3 --keep 0.375 --keep_wrist 0.625
./run_config.sh scr_q4_L3_c25_w50  5 $Q --prune_layer 3 --keep 0.25  --keep_wrist 0.5
./run_config.sh scr_q4_L3_c12_w38  5 $Q --prune_layer 3 --keep 0.125 --keep_wrist 0.375
