"""
smoke_test.py

Quick checks that need no simulator (random images, about one minute per setting):
  1. The layer-loop forward pass gives the same actions as the authors' forward pass.
  2. The model loads with 4-bit weights, and how much memory and time one call needs.

Usage (inside the container):
  python /workspace/extension/smoke_test.py --ckpt /checkpoints/oft --quant none --check_equal 1
  python /workspace/extension/smoke_test.py --ckpt /checkpoints/oft --quant 4bit --keep 0.5
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oft_ext as ox  # noqa: E402
from experiments.robot.libero import run_libero_eval as rle  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="/checkpoints/oft")
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--check_equal", type=int, default=0)
    ox.add_setting_args(p)
    args = p.parse_args()
    st = ox.settings_from_args(args)

    cfg = rle.GenerateConfig(pretrained_checkpoint=args.ckpt, task_suite_name="libero_spatial", center_crop=True)
    os.chdir(ox.OFT_ROOT)  # the authors' loader looks for ./prismatic when it syncs files into the checkpoint
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    vla = ox.load_vla(cfg, st)
    load_s = time.perf_counter() - t0
    proprio_projector = rle.get_proprio_projector(cfg, vla.llm_dim, proprio_dim=8)
    action_head = rle.get_action_head(cfg, vla.llm_dim)
    processor = rle.get_processor(cfg)
    rle.check_unnorm_key(cfg, vla)
    after_load = ox.gpu_mem_gib()

    rng = np.random.default_rng(0)

    def fake_obs():
        return {
            "full_image": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
            "wrist_image": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
            "state": rng.normal(0, 0.1, 8),
        }

    def act(obs):
        obs = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs.items()}
        return np.stack(rle.get_action(cfg, vla, obs, "pick up the black bowl and place it on the plate",
                                       processor=processor, action_head=action_head,
                                       proprio_projector=proprio_projector, use_film=False))

    out = {"settings": {k: v for k, v in vars(args).items()}, "layers": ox.count_layers(vla), "load_s": round(load_s, 1)}

    if args.check_equal:
        # Compare the loop forward pass with the authors' forward pass on the same inputs
        loop_fn = vla._regression_or_discrete_prediction
        diffs = []
        for _ in range(5):
            obs = fake_obs()
            a_loop = act(obs)
            del vla._regression_or_discrete_prediction  # fall back to the class method (authors' code)
            a_orig = act(obs)
            vla._regression_or_discrete_prediction = loop_fn
            diffs.append(float(np.abs(a_loop - a_orig).max()))
        out["max_abs_action_diff_vs_authors_forward"] = diffs

    lat = []
    for i in range(args.calls):
        obs = fake_obs()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        act(obs)
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
    lat = np.array(lat[3:])
    out["latency_ms"] = {"mean": round(float(lat.mean()) * 1000, 1), "p50": round(float(np.median(lat)) * 1000, 1)}
    out["vram_after_load"] = after_load
    out["vram_after_calls"] = ox.gpu_mem_gib()
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
