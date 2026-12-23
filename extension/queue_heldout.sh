#!/usr/bin/env bash
# Held-out test of the watchdog: the same 2,000 episodes with another simulator seed, which gives slightly
# different scenes that were never looked at while the rules were designed. Original 16-bit model.
#   held_rec     with the watchdog
#   held_base    without the watchdog, derived: only episodes in which a rule fired are played again
# Starts when the full run with the watchdog (full_rec) is finished, because two 16-bit models do not fit the GPU.
cd "$(dirname "$0")"
until [ -s ../results_ext/full_rec/libero_10/summary.json ]; do sleep 30; done
./run_config.sh held_rec 50 --env_seed 1 --recover both --video fail
[ -s ../results_ext/held_rec/libero_10/summary.json ] || exit 1
python3 analysis/derive_norec.py lists held_rec
./run_list.sh held_norec held_rec --env_seed 1
python3 analysis/derive_norec.py merge held_rec held_norec held_base
