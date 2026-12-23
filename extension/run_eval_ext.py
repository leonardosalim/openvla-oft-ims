"""
run_eval_ext.py

LIBERO evaluation for the extension. Same protocol as the midterm (same checkpoint, same start
states, same step limits, same seed), with these additions:

  - settings of the extension (4-bit weights, token pruning, execution horizon, stall recovery)
  - a per-step trace of every episode (gripper position, commanded action), saved to traces/
  - the run can be stopped and started again: finished episodes are skipped
  - it can re-run a chosen list of episodes (--episodes file.json with [[task_id, episode_idx], ...])
  - it can save some of the model's inputs for the offline experiments (--save_obs_every N)

With the default settings it behaves exactly like the authors' run_libero_eval.py.

Usage (inside the container):
  python /workspace/extension/run_eval_ext.py --out_dir /workspace/results_ext/base_spatial \
      --suite libero_spatial --trials 50
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

import imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oft_ext as ox  # noqa: E402
from recovery import StallRecovery  # noqa: E402
from experiments.robot.libero import run_libero_eval as rle  # noqa: E402
from prismatic.vla.constants import NUM_ACTIONS_CHUNK  # noqa: E402


class VramSampler(threading.Thread):
    """Polls nvidia-smi for the GPU's used memory and keeps the peak (all processes on the GPU)."""

    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval, self.peak_mib, self._halt = interval, 0, threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                used = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"], text=True)
                self.peak_mib = max(self.peak_mib, int(used.strip().splitlines()[0]))
            except Exception:
                pass
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


def run_episode(cfg, env, task_description, policy, initial_state, args, recovery, obs_dir, tag):
    """One episode. Follows the authors' loop step by step; the additions are marked."""
    env.reset()
    obs = env.set_init_state(initial_state)
    action_queue = deque()
    t, success, replay_images = 0, False, []
    max_steps = rle.TASK_MAX_STEPS[cfg.task_suite_name]
    trace = {"eef": [], "quat": [], "grip": [], "action": [], "call_steps": [], "events": []}
    latencies = []
    recovery.reset()

    while t < max_steps + cfg.num_steps_wait:
        if t < cfg.num_steps_wait:  # let the objects settle, as in the authors' code
            obs, _, _, _ = env.step(rle.get_libero_dummy_action(cfg.model_family))
            t += 1
            continue

        observation, img = rle.prepare_observation(obs, policy["resize_size"])
        replay_images.append(img)
        step = t - cfg.num_steps_wait
        trace["eef"].append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32))
        trace["quat"].append(np.asarray(obs["robot0_eef_quat"], dtype=np.float32))
        trace["grip"].append(np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32))

        # [added] stall recovery may insert its own actions or ask for an early re-plan
        override = recovery.step(step, obs, trace)
        if override is not None:
            if override["clear_queue"]:
                action_queue.clear()
            if override["actions"]:
                action_queue.extendleft(reversed(override["actions"]))
            trace["events"].append([step, override["label"]])

        if len(action_queue) == 0:
            state_copy = observation["state"].copy()  # the authors' code normalises this array in place
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            actions = rle.get_action(
                cfg, policy["vla"], observation, task_description, processor=policy["processor"],
                action_head=policy["action_head"], proprio_projector=policy["proprio_projector"],
                noisy_action_projector=None, use_film=cfg.use_film)
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)
            trace["call_steps"].append(step)
            # [fixed] the authors' deque(maxlen=k) keeps the LAST k actions when k < 8; we keep the first k
            horizon = recovery.horizon(args.horizon)
            action_queue.extend([("model", a) for a in actions[:horizon]])
            # [added] save some model inputs for the offline experiments
            if obs_dir and (len(trace["call_steps"]) - 1) % args.save_obs_every == 0:
                np.savez_compressed(
                    os.path.join(obs_dir, f"{tag}_s{step:03d}.npz"), full_image=observation["full_image"],
                    wrist_image=observation["wrist_image"], state=state_copy, task=task_description,
                    suite=cfg.task_suite_name, actions=np.stack(actions))

        source, action = action_queue.popleft()
        if source == "model":
            action = rle.process_action(action, cfg.model_family)
        trace["action"].append(np.asarray(action, dtype=np.float32))
        obs, _, done, _ = env.step(np.asarray(action).tolist())
        if done:
            success = True
            break
        t += 1

    return success, replay_images, trace, latencies


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ckpt", default="/checkpoints/oft")
    p.add_argument("--suite", required=True, help="one suite, or several separated by commas (run in one process, "
                   "model loaded once; results then go to <out_dir>/<suite>)")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--horizon", type=int, default=NUM_ACTIONS_CHUNK, help="actions executed per model call (1..8)")
    p.add_argument("--recover", default="none", help="stall recovery mode, see recovery.py")
    p.add_argument("--episodes", default="", help="JSON file with [[task_id, episode_idx], ...] to run only those; "
                   "the text {suite} in the path is replaced by the suite name")
    p.add_argument("--save_obs_every", type=int, default=0, help="save the model input of every N-th call (0: off)")
    p.add_argument("--video", default="fail", choices=["none", "fail", "all"])
    p.add_argument("--replay_resets", type=int, default=1, help="replay env.reset() of skipped episodes (see below)")
    p.add_argument("--env_seed", type=int, default=0, help="seed of the simulator's random numbers. The authors' code "
                   "always uses 0; another value gives the same tasks with slightly different scenes (held-out test)")
    ox.add_setting_args(p)
    args = p.parse_args()
    st = ox.settings_from_args(args)

    suites = args.suite.split(",")
    state = {}  # holds the loaded model, so several suites share one model load
    for suite in suites:
        out_dir = os.path.abspath(args.out_dir if len(suites) == 1 else os.path.join(args.out_dir, suite))
        summary_path = os.path.join(out_dir, "summary.json")
        if os.path.exists(summary_path) and os.path.getsize(summary_path) > 0:
            print(f"[{datetime.now():%H:%M:%S}] {suite}: already finished, skipping", flush=True)
            continue
        run_suite(args, st, suite, out_dir, state)


def run_suite(args, st, suite, out_dir, state):
    for sub in ("traces", "videos"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    obs_dir = os.path.join(out_dir, "obs") if args.save_obs_every else ""
    if obs_dir:
        os.makedirs(obs_dir, exist_ok=True)

    cfg = rle.GenerateConfig(
        pretrained_checkpoint=args.ckpt, task_suite_name=suite, num_trials_per_task=args.trials,
        center_crop=True, seed=args.seed, num_open_loop_steps=args.horizon)
    rle.validate_config(cfg)
    rle.set_seed_everywhere(cfg.seed)

    sampler = VramSampler()
    sampler.start()
    torch.cuda.init()  # the next line needs an initialised GPU
    torch.cuda.reset_peak_memory_stats()
    started = datetime.now().isoformat(timespec="seconds")
    t_start = time.perf_counter()

    os.chdir(ox.OFT_ROOT)  # the authors' loader looks for ./prismatic when it syncs files into the checkpoint
    if "policy" not in state:
        vla = ox.load_vla(cfg, st)
        state["policy"] = {
            "vla": vla,
            "proprio_projector": rle.get_proprio_projector(cfg, vla.llm_dim, proprio_dim=8),
            "action_head": rle.get_action_head(cfg, vla.llm_dim),
            "processor": rle.get_processor(cfg),
            "resize_size": rle.get_image_resize_size(cfg),
        }
    policy = state["policy"]
    vla = policy["vla"]
    rle.check_unnorm_key(cfg, vla)
    os.chdir(out_dir)
    load_s = time.perf_counter() - t_start
    vram_after_load = round(torch.cuda.memory_allocated() / 2**30, 3)

    # Episodes that are already in episodes.jsonl are not run again
    ep_path = os.path.join(out_dir, "episodes.jsonl")
    records = []
    if os.path.exists(ep_path):
        for line in open(ep_path, errors="ignore"):
            try:
                records.append(json.loads(line))
            except ValueError:
                pass  # a line damaged by a power loss; that episode is simply run again
        with open(ep_path, "w") as f:  # rewrite the file with the good lines only
            f.writelines(json.dumps(r) + "\n" for r in records)
    done = {(r["task_id"], r["episode_idx"]) for r in records}
    only = None
    if args.episodes:
        only = {tuple(x) for x in json.load(open(args.episodes.replace("{suite}", suite)))}

    task_suite = rle.benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    recovery = StallRecovery(args.recover, cfg.task_suite_name)
    all_lat = []
    for task_id in range(task_suite.n_tasks):
        wanted = [e for e in range(cfg.num_trials_per_task)
                  if (task_id, e) not in done and (only is None or (task_id, e) in only)]
        if not wanted:
            continue
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = rle.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
        if args.env_seed != 0:
            env.seed(args.env_seed)  # get_libero_env has just seeded with 0; LIBERO's seed() sets numpy's global seed
        # Every env.reset() draws random numbers that slightly change the scene (the authors note this next to
        # env.seed(0)). To give episode k the same scene as in a full run, the resets of skipped episodes are replayed.
        todo = range(max(wanted) + 1) if args.replay_resets else wanted
        for episode_idx in todo:
            if episode_idx not in wanted:
                env.reset()
                continue
            tag = f"t{task_id:02d}_e{episode_idx:02d}"
            t0 = time.perf_counter()
            try:
                success, frames, trace, lat = run_episode(
                    cfg, env, task_description, policy, initial_states[episode_idx], args, recovery, obs_dir, tag)
                error = None
            except Exception as exc:  # the authors' loop also counts a crashed episode as a failure
                success, frames, trace, lat, error = False, [], None, [], repr(exc)
            record = {
                "task_id": task_id, "episode_idx": episode_idx, "task": task_description, "success": bool(success),
                "policy_steps": len(frames), "policy_calls": len(lat), "latency_sum_s": round(float(np.sum(lat)), 4),
                "duration_s": round(time.perf_counter() - t0, 3),
                "events": trace["events"] if trace else [], "error": error,
            }
            records.append(record)
            all_lat.extend(lat)
            with open(ep_path, "a") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())  # this PC has lost power mid-run before; make sure the line is on disk
            if trace:
                np.savez_compressed(
                    os.path.join(out_dir, "traces", tag + ".npz"), eef=np.array(trace["eef"]), quat=np.array(trace["quat"]),
                    grip=np.array(trace["grip"]), action=np.array(trace["action"]),
                    call_steps=np.array(trace["call_steps"]), success=success,
                    events=np.array([e[0] for e in trace["events"]]),
                    event_labels=np.array([e[1] for e in trace["events"]]))
            if frames and (args.video == "all" or (args.video == "fail" and (not success or record["events"]))):
                name = f"{tag}_{'success' if success else 'fail'}.mp4"
                imageio.mimwrite(os.path.join(out_dir, "videos", name), frames, fps=30)
            n_ok = sum(r["success"] for r in records)
            print(f"[{datetime.now():%H:%M:%S}] {suite} {tag} success={success} steps={len(frames)} "
                  f"events={len(record['events'])} | total {n_ok}/{len(records)}", flush=True)
        env.close()

    sampler.stop()
    per_task = {}
    for r in records:
        d = per_task.setdefault(r["task"], {"episodes": 0, "successes": 0})
        d["episodes"] += 1
        d["successes"] += int(r["success"])
    calls = sum(r["policy_calls"] for r in records)
    lat_mean = sum(r["latency_sum_s"] for r in records) / max(calls, 1)
    lat_arr = np.array(all_lat[1:]) if len(all_lat) > 1 else np.array([lat_mean])
    summary = {
        "started": started, "suite": suite, "settings": vars(args), "layers": ox.count_layers(vla),
        "episodes": len(records), "successes": sum(r["success"] for r in records),
        "success_rate": sum(r["success"] for r in records) / max(len(records), 1),
        "episodes_with_recovery": sum(1 for r in records if r["events"]),
        "per_task": per_task,
        "vram": {
            "after_model_load_gib": vram_after_load,
            "peak_torch_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_torch_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "peak_nvidia_smi_gib": round(sampler.peak_mib / 1024, 3),
        },
        "time": {"model_load_s": round(load_s, 1), "wall_clock_this_process_s": round(time.perf_counter() - t_start, 1),
                 "episode_time_sum_s": round(sum(r["duration_s"] for r in records), 1)},
        "policy_speed": {
            "calls": calls, "latency_mean_ms": round(lat_mean * 1000, 2),
            "latency_p50_ms_this_process": round(float(np.percentile(lat_arr, 50)) * 1000, 2),
            "latency_p95_ms_this_process": round(float(np.percentile(lat_arr, 95)) * 1000, 2),
            "note": "latency = wall time of get_action (preprocessing + forward pass), CUDA-synchronised. "
                    "Only valid as a speed measurement when nothing else was using the GPU.",
        },
    }
    tmp = os.path.join(out_dir, "summary.json.tmp")
    with open(tmp, "w") as f:  # write, force to disk, then rename: a power loss cannot leave a half-written summary
        json.dump(summary, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(out_dir, "summary.json"))
    print("SUMMARY " + json.dumps({k: summary[k] for k in ("success_rate", "episodes", "vram", "policy_speed")}))


if __name__ == "__main__":
    main()
