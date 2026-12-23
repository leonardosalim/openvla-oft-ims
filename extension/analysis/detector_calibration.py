"""
detector_calibration.py

Replays saved traces of the unmodified policy and asks, for several detector settings:
in how many failed episodes would the stall detector fire (and how many steps before the time limit),
and in how many successful episodes would it fire by mistake?

Usage: python detector_calibration.py "<glob of run folders>" [more globs ...]
"""
import glob
import os
import sys

import numpy as np


GRIP = 0.002  # the gripper fingers must also be still: finger position changes by less than 2 mm


FLIPS = 3  # ... or the gripper command keeps switching between open and close (the policy cannot decide)


def first_fire(eef, grip, act, still, box):
    for t in range(still, len(act) + 1):
        w = slice(t - still, t)
        if np.ptp(eef[w], axis=0).max() >= box:
            continue
        flips = int(np.sum(np.diff(np.sign(act[w, 6])) != 0))
        if np.ptp(grip[w, 0]) < GRIP or flips >= FLIPS:
            return t - 1
    return -1


traces = []
for pattern in sys.argv[1:]:
    for run in sorted(r for r in glob.glob(pattern) if os.path.isdir(r)):
        for f in sorted(glob.glob(os.path.join(run, "traces", "*.npz"))):
            try:
                d = np.load(f)
                traces.append((bool(d["success"]), d["eef"], d["grip"], d["action"]))
            except Exception:
                print("skipping unreadable file", f)
fails = [(e, g, a) for s, e, g, a in traces if not s]
succs = [(e, g, a) for s, e, g, a in traces if s]
print(f"{len(fails)} failed and {len(succs)} successful episodes")
print("still box_cm | fires in failures  median steps left | fires in successes (false alarms)")
for box in (0.01, 0.02, 0.03):
    for still in (24, 32, 40, 48, 64, 80):
        ff = [(first_fire(e, g, a, still, box), len(a)) for e, g, a in fails]
        hit = [n - t for t, n in ff if t >= 0]
        fa = sum(first_fire(e, g, a, still, box) >= 0 for e, g, a in succs)
        left = int(np.median(hit)) if hit else 0
        print(f"{still:5d} {box * 100:5.0f}  | {len(hit):3d}/{len(fails):<3d}          {left:5d}             | {fa:3d}/{len(succs)}")
