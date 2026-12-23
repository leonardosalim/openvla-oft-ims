"""
run_eval_logged.py

Runs the authors' unmodified LIBERO evaluation (openvla-oft/experiments/robot/libero/run_libero_eval.py)
and adds the measurements required by the course:
  - GPU model, driver, PyTorch/CUDA versions
  - peak VRAM (PyTorch allocator peak and nvidia-smi process peak)
  - wall-clock time (model loading and evaluation)
  - per-call policy latency (one call = one action chunk) and resulting action throughput
  - per-episode success, steps and duration

All command-line flags are passed through to the original script, e.g.
  python run_eval_logged.py --pretrained_checkpoint /checkpoints/... --task_suite_name libero_spatial \
      --num_trials_per_task 10 --center_crop True --out_dir /workspace/results/libero_spatial
"""

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np
import torch

OFT_ROOT = "/opt/openvla-oft"
sys.path.insert(0, OFT_ROOT)

# Pull our own flag out before draccus parses the rest
out_dir = "/workspace/results/run"
if "--out_dir" in sys.argv:
    i = sys.argv.index("--out_dir")
    out_dir = os.path.abspath(sys.argv[i + 1])
    del sys.argv[i : i + 2]
os.makedirs(out_dir, exist_ok=True)
if os.path.exists(os.path.join(out_dir, "episodes.jsonl")):
    os.remove(os.path.join(out_dir, "episodes.jsonl"))  # start fresh; episodes are appended during the run
# The original script writes logs and rollout videos relative to the working directory
os.chdir(out_dir)

from experiments.robot.libero import run_libero_eval as rle  # noqa: E402
from prismatic.vla.constants import NUM_ACTIONS_CHUNK  # noqa: E402


class VramSampler(threading.Thread):
    """Polls nvidia-smi for this GPU's used memory; keeps the peak (includes CUDA context and allocator cache)."""

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.peak_mib, self._halt = interval, 0, threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                used = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"], text=True
                )
                self.peak_mib = max(self.peak_mib, int(used.strip().splitlines()[0]))
            except Exception:
                pass
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


latencies = []  # seconds per policy call (one action chunk)
episodes = []  # one record per episode
_current = {"task": None}

_orig_get_action = rle.get_action


def timed_get_action(*args, **kwargs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    actions = _orig_get_action(*args, **kwargs)
    torch.cuda.synchronize()
    latencies.append(time.perf_counter() - t0)
    return actions


_orig_run_episode = rle.run_episode


def logged_run_episode(cfg, env, task_description, *args, **kwargs):
    n_calls_before = len(latencies)
    t0 = time.perf_counter()
    success, replay_images = _orig_run_episode(cfg, env, task_description, *args, **kwargs)
    record = {
        "task": task_description,
        "success": bool(success),
        "policy_steps": len(replay_images),
        "policy_calls": len(latencies) - n_calls_before,
        "duration_s": round(time.perf_counter() - t0, 3),
    }
    episodes.append(record)
    # Write each episode as it finishes so a crash mid-run keeps the completed results
    with open(os.path.join(out_dir, "episodes.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")
    return success, replay_images


_orig_initialize_model = rle.initialize_model
timing = {}


def timed_initialize_model(cfg):
    # The authors' loader syncs modeling files into a local checkpoint by searching "./prismatic/",
    # so load from the repo root exactly as their instructions do, then return to the output dir.
    os.chdir(OFT_ROOT)
    t0 = time.perf_counter()
    out = _orig_initialize_model(cfg)
    timing["model_load_s"] = round(time.perf_counter() - t0, 2)
    os.chdir(out_dir)
    timing["vram_after_load_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    return out


rle.get_action = timed_get_action
rle.run_episode = logged_run_episode
rle.initialize_model = timed_initialize_model


def gpu_info():
    q = "name,driver_version,memory.total"
    out = subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader", "-i", "0"], text=True)
    name, driver, total = [s.strip() for s in out.strip().split(",")]
    return {"gpu": name, "driver": driver, "gpu_memory_total": total}


def main():
    argv = list(sys.argv[1:])
    sampler = VramSampler()
    sampler.start()
    torch.cuda.reset_peak_memory_stats()
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    success_rate = rle.eval_libero()

    wall = time.perf_counter() - t0
    sampler.stop()

    # Per-task success
    per_task = {}
    for e in episodes:
        d = per_task.setdefault(e["task"], {"episodes": 0, "successes": 0})
        d["episodes"] += 1
        d["successes"] += int(e["success"])
    for d in per_task.values():
        d["success_rate"] = d["successes"] / d["episodes"]

    lat = np.array(latencies[1:]) if len(latencies) > 1 else np.array(latencies)  # drop first (warm-up) call
    summary = {
        "started": started,
        "args": argv,
        "success_rate": success_rate,
        "episodes": len(episodes),
        "successes": sum(e["success"] for e in episodes),
        "per_task": per_task,
        "hardware": {
            **gpu_info(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "vram": {
            "peak_torch_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_torch_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "peak_nvidia_smi_gib": round(sampler.peak_mib / 1024, 3),
            "after_model_load_gib": timing.get("vram_after_load_gib"),
        },
        "time": {
            "wall_clock_total_s": round(wall, 1),
            "model_load_s": timing.get("model_load_s"),
            "eval_s": round(wall - timing.get("model_load_s", 0), 1),
        },
        "policy_speed": {
            "calls": int(len(latencies)),
            "actions_per_call": NUM_ACTIONS_CHUNK,
            "latency_mean_ms": round(float(lat.mean()) * 1000, 2),
            "latency_p50_ms": round(float(np.percentile(lat, 50)) * 1000, 2),
            "latency_p95_ms": round(float(np.percentile(lat, 95)) * 1000, 2),
            "throughput_actions_per_s": round(NUM_ACTIONS_CHUNK / float(lat.mean()), 2),
            "note": "latency = wall time of get_action (preprocessing + forward pass), CUDA-synchronized, "
            "first call excluded as warm-up",
        },
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("success_rate", "episodes", "vram", "time", "policy_speed")}, indent=2))


if __name__ == "__main__":
    main()
