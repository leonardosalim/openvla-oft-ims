"""Smallest finger gap that was held for 6 steps in a row, per episode (to choose the empty-grasp threshold)."""
import glob
import os
import sys

import numpy as np

out = {True: [], False: []}
for pattern in sys.argv[1:]:
    for run in sorted(r for r in glob.glob(pattern) if os.path.isdir(r)):
        for f in sorted(glob.glob(os.path.join(run, "traces", "*.npz"))):
            try:
                d = np.load(f)
            except Exception:
                continue
            gap = (d["grip"][:, 0] - d["grip"][:, 1]) * 1000  # millimetres
            if len(gap) < 6:
                continue
            held = np.array([gap[t : t + 6].max() for t in range(len(gap) - 5)]).min()
            out[bool(d["success"])].append(held)
edges = [0, 1, 2, 3, 4, 6, 10, 20, 40, 100]
for ok in (False, True):
    h, _ = np.histogram(out[ok], bins=edges)
    print("SUCCEEDED" if ok else "FAILED   ", {f"{edges[i]}-{edges[i+1]}mm": int(n) for i, n in enumerate(h)})
