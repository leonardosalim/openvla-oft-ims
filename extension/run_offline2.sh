#!/usr/bin/env bash
# Second offline sweep: (a) does removing the device hooks make 4-bit faster, (b) how to split the token
# budget between the two cameras. Run on an idle GPU: the latencies are measurements.
cd "$(dirname "$0")"
R=/workspace/results_ext
B="python /workspace/extension/offline_bench.py --obs_glob $R/obs_collect/*/obs/*.npz --max_obs 200"
./dock.sh $B --quant 4bit-llm --strip_hooks 1 --grid /workspace/extension/grids/cams.json        --out $R/offline/4bit-llm_nohooks.json > ../results_ext/offline_4bit-llm_nohooks.log 2>&1
./dock.sh $B --quant 4bit     --strip_hooks 1 --grid /workspace/extension/grids/prune_small.json --out $R/offline/4bit_nohooks.json     > ../results_ext/offline_4bit_nohooks.log 2>&1
./dock.sh $B --quant none                     --grid /workspace/extension/grids/cams.json        --out $R/offline/none_cams.json        > ../results_ext/offline_none_cams.log 2>&1
