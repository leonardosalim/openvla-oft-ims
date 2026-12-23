"""Print a per-chunk view of saved traces (debugging aid)."""
import glob
import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=200)
for f in sorted(glob.glob(sys.argv[1]))[: int(sys.argv[2])]:
    d = np.load(f)
    eef, grip, act = d["eef"], d["grip"], d["action"]
    print(f.split("/")[-1], eef.shape, act.shape, "calls", len(d["call_steps"]))
    for t in range(0, len(act), 8):
        a = act[t : t + 8]
        end = min(t + 8, len(eef) - 1)
        print(t, "eef", eef[t], "grip", grip[t], "|a_xyz|", np.abs(a[:, :3]).mean().round(3), "|a_rot|",
              np.abs(a[:, 3:6]).mean().round(3), "g", a[:, 6].mean().round(2), "moved_mm",
              (np.linalg.norm(eef[end] - eef[t]) * 1000).round(1))
