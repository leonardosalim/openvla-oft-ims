"""Show what the robot is doing when the stall detector fires in a successful episode (debugging aid)."""
import glob
import json
import os
import sys

import numpy as np

still, box = int(sys.argv[2]), float(sys.argv[3])
for run in sorted(glob.glob(sys.argv[1])):
    names = {(r["task_id"], r["episode_idx"]): r["task"] for r in map(json.loads, open(os.path.join(run, "episodes.jsonl")))}
    for f in sorted(glob.glob(os.path.join(run, "traces", "*.npz"))):
        d = np.load(f)
        if not bool(d["success"]):
            continue
        eef, act, grip = d["eef"], d["action"], d["grip"]
        for t in range(still, len(act) + 1):
            w = slice(t - still, t)
            if np.ptp(eef[w], axis=0).max() < box:
                tid, ep = int(os.path.basename(f)[1:3]), int(os.path.basename(f)[5:7])
                print(os.path.basename(run), os.path.basename(f)[:7], f"fires at {t - 1} of {len(act)}",
                      f"grip_range_mm {np.ptp(grip[w, 0]) * 1000:.1f}", f"|a_xyz| {np.abs(act[w, :3]).mean():.3f}",
                      f"|a_rot| {np.abs(act[w, 3:6]).mean():.3f}", f"grip_cmd_mean {act[w, 6].mean():+.2f}",
                      "|", names[(tid, ep)][:50])
                break
