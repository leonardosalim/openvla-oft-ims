"""
stall_analysis.py

Reads the per-step traces written by run_eval_ext.py and describes how episodes end.

For every episode it measures, over a sliding window of the last W steps:
  - how far the gripper really moved (size of the box that contains its positions)
  - how much motion the policy asked for (mean size of the commanded translation)
  - how often the gripper command changed between open and close

and reports the longest time the gripper stayed inside a small box ("still time").
The output is a table (CSV) and a summary printed to the screen.

Usage: python stall_analysis.py "<glob of run folders>" <output csv> [window] [box in metres]
"""

import csv
import glob
import json
import os
import sys

import numpy as np


def still_runs(eef, window, box):
    """For each step: True if all gripper positions of the last `window` steps fit in a cube of side `box`."""
    n = len(eef)
    still = np.zeros(n, dtype=bool)
    for t in range(window - 1, n):
        seg = eef[t - window + 1 : t + 1]
        still[t] = np.ptp(seg, axis=0).max() < box
    return still


def longest_run(mask):
    best = cur = 0
    start = best_start = 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def episode_row(path, window, box):
    d = np.load(path)
    eef, act, grip = d["eef"], d["action"], d["grip"]
    n = len(act)
    still = still_runs(eef[:n], window, box)
    run, run_start = longest_run(still)
    last = slice(max(0, n - 80), n)  # the last 80 steps (4 seconds at 20 Hz)
    g = act[:, 6]
    flips_last = int(np.sum(np.abs(np.diff(np.sign(g[last]))) > 0))
    return {
        "file": os.path.basename(path), "success": bool(d["success"]), "steps": n,
        "longest_still_steps": int(run + (window - 1 if run else 0)),  # the window before the first still step counts too
        "still_from_step": int(run_start - window + 1) if run else -1,
        "still_fraction": round(float(still.mean()), 3),
        "end_box_cm": round(float(np.ptp(eef[last], axis=0).max()) * 100, 1),  # box that holds the last 80 positions
        "end_cmd_xyz": round(float(np.abs(act[last, :3]).mean()), 3),  # commanded translation, last 80 steps
        "all_cmd_xyz": round(float(np.abs(act[:, :3]).mean()), 3),
        "end_gripper_flips": flips_last,  # open/close command changes in the last 80 steps
        "end_gripper_width_cm": round(float(grip[n - 1, 0] - grip[n - 1, 1]) * 100, 2),
        "end_height_m": round(float(eef[n - 1, 2]), 3),
    }


def main():
    runs = sorted(glob.glob(sys.argv[1]))
    out_csv = sys.argv[2]
    window = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    box = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02
    rows = []
    for run in runs:
        for f in sorted(glob.glob(os.path.join(run, "traces", "*.npz"))):
            try:
                row = episode_row(f, window, box)
            except Exception:
                print("skipping unreadable file", f)
                continue
            row["run"] = os.path.basename(run.rstrip("/"))
            rows.append(row)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run"] + [k for k in rows[0] if k != "run"])
        w.writeheader()
        w.writerows(rows)

    for label, sel in (("FAILED", [r for r in rows if not r["success"]]), ("SUCCEEDED", [r for r in rows if r["success"]])):
        if not sel:
            continue
        print(f"\n{label}: {len(sel)} episodes (window {window} steps, box {box * 100:.0f} cm)")
        for key in ("longest_still_steps", "still_fraction", "end_box_cm", "end_cmd_xyz", "all_cmd_xyz", "end_gripper_flips"):
            v = np.array([r[key] for r in sel], dtype=float)
            print(f"  {key:22s} median {np.median(v):7.3f}   p10 {np.percentile(v, 10):7.3f}   p90 {np.percentile(v, 90):7.3f}   max {v.max():7.3f}")
    print(json.dumps({"episodes": len(rows), "csv": out_csv}))


if __name__ == "__main__":
    main()
