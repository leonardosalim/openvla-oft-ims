#!/usr/bin/env bash
# Offline sweeps on saved model inputs (no simulator). Run on an idle GPU: the latencies are measurements.
cd "$(dirname "$0")"
R=/workspace/results_ext
B="python /workspace/extension/offline_bench.py --obs_glob $R/obs_collect/*/obs/*.npz --max_obs 200"
./dock.sh $B --quant none     --grid /workspace/extension/grids/prune_full.json  --out $R/offline/none.json     > ../results_ext/offline_none.log 2>&1
./dock.sh $B --quant 4bit     --grid /workspace/extension/grids/prune_small.json --out $R/offline/4bit.json     > ../results_ext/offline_4bit.log 2>&1
./dock.sh $B --quant 4bit-llm --grid /workspace/extension/grids/prune_small.json --out $R/offline/4bit-llm.json > ../results_ext/offline_4bit-llm.log 2>&1
