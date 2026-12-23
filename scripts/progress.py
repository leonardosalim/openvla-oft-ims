"""Print progress of the full run: episodes done, success rate per suite, and seconds since the last episode."""
import glob
import json
import os
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

total = 0
for suite in SUITES:
    path = os.path.join(REPO, "results", f"{suite}_50trials", "episodes.jsonl")
    if not os.path.exists(path):
        print(f"{suite:15s} not started")
        continue
    eps = []
    for line in open(path, errors="replace"):
        try:
            eps.append(json.loads(line))
        except ValueError:
            pass  # a line cut off by a crash or power loss
    n, s = len(eps), sum(e["success"] for e in eps)
    total += n
    idle = time.time() - os.path.getmtime(path)
    done = os.path.exists(os.path.join(REPO, "results", f"{suite}_50trials", "summary.json"))
    status = "DONE" if done else f"last episode {idle / 60:.1f} min ago"
    rate = f"{100 * s / n:.1f}%" if n else "-"
    print(f"{suite:15s} {n:3d}/500 episodes  {s:3d} successes ({rate})  {status}")
print(f"TOTAL {total}/2000 episodes")
