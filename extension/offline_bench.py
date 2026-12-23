"""
offline_bench.py

Fast experiments that need no simulator. It replays model inputs that were saved during real
episodes (run_eval_ext.py --save_obs_every N) and measures, for many settings in one go:

  - action error: how far the predicted 8-action chunk is from the unmodified model's chunk
  - latency of one call, split into vision encoders, language model and the rest
  - peak GPU memory

This is used to choose which settings are worth a slow closed-loop evaluation.

Usage (inside the container):
  python /workspace/extension/offline_bench.py --obs_glob "/workspace/results_ext/obs_collect/*/obs/*.npz" \
      --quant none --grid /workspace/extension/grids/prune.json --out /workspace/results_ext/offline/none.json
"""

import argparse
import glob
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
    p.add_argument("--obs_glob", required=True)
    p.add_argument("--max_obs", type=int, default=300)
    p.add_argument("--grid", required=True, help="JSON list of setting dicts, e.g. [{'keep': 0.5, 'prune_layer': 2}]")
    p.add_argument("--out", required=True)
    p.add_argument("--quant", default="none", choices=["none", "4bit", "4bit-llm"])
    p.add_argument("--profile", type=int, default=1)
    p.add_argument("--strip_hooks", type=int, default=0)
    args = p.parse_args()

    files = sorted(glob.glob(args.obs_glob))
    rng = np.random.default_rng(0)
    if len(files) > args.max_obs:
        files = [files[i] for i in sorted(rng.choice(len(files), args.max_obs, replace=False))]
    samples = [dict(np.load(f, allow_pickle=True)) for f in files]
    print(f"{len(samples)} saved model inputs", flush=True)

    st = ox.ExtSettings(quant=args.quant, profile=bool(args.profile), strip_hooks=bool(args.strip_hooks))
    cfgs = {}
    for suite in sorted({str(s["suite"]) for s in samples}):
        cfgs[suite] = rle.GenerateConfig(pretrained_checkpoint=args.ckpt, task_suite_name=suite, center_crop=True)
    any_cfg = next(iter(cfgs.values()))
    os.chdir(ox.OFT_ROOT)
    torch.cuda.reset_peak_memory_stats()
    vla = ox.load_vla(any_cfg, st)
    proprio_projector = rle.get_proprio_projector(any_cfg, vla.llm_dim, proprio_dim=8)
    action_head = rle.get_action_head(any_cfg, vla.llm_dim)
    processor = rle.get_processor(any_cfg)
    for cfg in cfgs.values():
        rle.check_unnorm_key(cfg, vla)
    mem_load = ox.gpu_mem_gib()

    def act(s):
        obs = {"full_image": s["full_image"], "wrist_image": s["wrist_image"], "state": s["state"].copy()}
        return np.stack(rle.get_action(cfgs[str(s["suite"])], vla, obs, str(s["task"]), processor=processor,
                                       action_head=action_head, proprio_projector=proprio_projector, use_film=False))

    for s in samples[:5]:  # warm-up
        act(s)

    # Finished settings are kept in <out>.rows.jsonl, so an interrupted sweep continues where it stopped
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows_path = args.out + ".rows.jsonl"
    rows = []
    if os.path.exists(rows_path):
        for line in open(rows_path, errors="ignore"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    done = [{k: r.get(k) for k in s} for r in rows for s in [r["_setting"]]]
    for setting in json.load(open(args.grid)):
        if setting in done:
            continue
        for k, v in setting.items():
            setattr(st, k, v)
        st.stats.clear()
        torch.cuda.reset_peak_memory_stats()
        lat, err_move, err_first, grip_flip = [], [], [], []
        for s in samples:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            a = act(s)
            torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
            ref = s["actions"]
            err_move.append(np.abs(a[:, :6] - ref[:, :6]).mean())  # 6 motion dimensions, whole chunk
            err_first.append(np.abs(a[0, :6] - ref[0, :6]).mean())  # first action only
            grip_flip.append(np.mean((a[:, 6] > 0.5) != (ref[:, 6] > 0.5)))  # gripper open/close disagreements
        row = dict(setting)
        row["_setting"] = dict(setting)
        row.update({
            "quant": args.quant, "strip_hooks": bool(args.strip_hooks), "n": len(samples),
            "latency_ms": round(float(np.mean(lat)) * 1000, 2), "latency_p50_ms": round(float(np.median(lat)) * 1000, 2),
            "vision_ms": round(float(np.mean(st.stats.get("vision_s", [0]))) * 1000, 2),
            "llm_ms": round(float(np.mean(st.stats.get("llm_s", [0]))) * 1000, 2),
            "tokens_in": st.stats.get("tokens_in"), "tokens_after_prune": st.stats.get("tokens_after_prune"),
            "action_err": round(float(np.mean(err_move)), 5), "action_err_first": round(float(np.mean(err_first)), 5),
            "gripper_flip_rate": round(float(np.mean(grip_flip)), 5),
            "attn_share": np.mean(st.stats["attn_share"], axis=0).round(4).tolist() if "attn_share" in st.stats else None,
            "peak_allocated_gib": ox.gpu_mem_gib()["peak_allocated_gib"],
        })
        rows.append(row)
        with open(rows_path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print("ROW " + json.dumps(row), flush=True)

    json.dump({"vram_after_load": mem_load, "layers": ox.count_layers(vla), "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
