#!/usr/bin/env bash
# Speed and memory, measured alone on the GPU. Start this only when no other run is active.
# 1. offline: 200 saved model inputs, time split into vision / language model (results_ext/offline/final_*.json)
# 2. in the simulator: 2 episodes of every task (80 episodes), which gives the peak memory of the whole
#    evaluation process as nvidia-smi sees it, the same measure as the midterm's 17.1 GiB (results_ext/clean_*)
cd "$(dirname "$0")"
if docker ps --format '{{.Image}}' | grep -q openvla-oft-libero; then echo "another run is active; wait for it"; exit 1; fi
OBS="/workspace/results_ext/obs_collect/*/obs/*.npz"
for Q in none 4bit-llm 4bit; do
    [ -s ../results_ext/offline/final_$Q.json ] || ./dock.sh python /workspace/extension/offline_bench.py --obs_glob "$OBS" --max_obs 200 \
        --quant $Q --strip_hooks 1 --grid /workspace/extension/grids/final.json --out /workspace/results_ext/offline/final_$Q.json \
        >> ../results_ext/offline/final.log 2>&1
done
P="--prune_layer 3 --keep 0.25 --keep_wrist 0.5"
done_() { [ -s ../results_ext/$1/libero_10/summary.json ]; }
done_ clean_base || ./run_config.sh clean_base 2 --video none
done_ clean_q4   || ./run_config.sh clean_q4   2 --video none --quant 4bit-llm --strip_hooks 1
done_ clean_q4p  || ./run_config.sh clean_q4p  2 --video none --quant 4bit-llm --strip_hooks 1 $P
done_ clean_p    || ./run_config.sh clean_p    2 --video none $P
