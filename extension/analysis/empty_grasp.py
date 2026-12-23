"""
empty_grasp.py

How often does the gripper close on nothing? A fully closed gripper (fingers touching) while the
policy is commanding "close" means there is no object between the fingers.
For each saved trace this prints the first step at which the finger gap stayed below GAP metres
for RUN consecutive steps, separately for failed and successful episodes.

Usage: python empty_grasp.py "<glob of run folders>" [more globs ...]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

GAP, RUN = 0.004, 6


def first_empty(grip):
    gap = grip[:, 0] - grip[:, 1]
    count = 0
    for t, g in enumerate(gap):
        count = count + 1 if g < GAP else 0
        if count >= RUN:
            return t
    return -1


stats = defaultdict(lambda: [0, 0, []])  # (success, task) -> [episodes, episodes with empty close, steps]
for pattern in sys.argv[1:]:
    for run in sorted(r for r in glob.glob(pattern) if os.path.isdir(r)):
        names = {(r["task_id"], r["episode_idx"]): r["task"] for r in map(json.loads, open(os.path.join(run, "episodes.jsonl")))}
        for f in sorted(glob.glob(os.path.join(run, "traces", "*.npz"))):
            try:
                d = np.load(f)
                grip, ok = d["grip"], bool(d["success"])
            except Exception:
                continue
            base = os.path.basename(f)
            task = names.get((int(base[1:3]), int(base[5:7])), "?")
            t = first_empty(grip)
            s = stats[(ok, os.path.basename(run)[7:] + ": " + task)]
            s[0] += 1
            if t >= 0:
                s[1] += 1
                s[2].append(f"{t}/{len(grip)}")
for ok in (False, True):
    print("\nSUCCEEDED" if ok else "FAILED")
    tot = hit = 0
    for (o, task), (n, k, steps) in sorted(stats.items()):
        if o != ok:
            continue
        tot += n
        hit += k
        print(f"  {k}/{n}  {task[:62]:62s} {' '.join(steps[:8])}")
    print(f"  total: gripper closed on nothing in {hit} of {tot} episodes")
