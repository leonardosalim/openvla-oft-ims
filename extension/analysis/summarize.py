"""
summarize.py

Prints the result tables from results_ext. It needs only the Python standard library.

  python3 extension/analysis/summarize.py rec      recovery tests on the 71 failed midterm episodes
  python3 extension/analysis/summarize.py scr      short compression tests (first 5 episodes per task)
  python3 extension/analysis/summarize.py full NAME [NAME ...]   full runs, compared with the midterm run
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SHORT = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "Long"}


def read_jsonl(path):
    """Episode records. Damaged lines (left by a power-off) are skipped."""
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, errors="ignore"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def midterm(suite):
    """Midterm records keyed by (task_id, episode_idx). The file holds 10 tasks x 50 episodes in order."""
    rows = read_jsonl(f"{ROOT}/results/{suite}_50trials/episodes.jsonl")
    return {(i // 50, i % 50): r for i, r in enumerate(rows)}


def ext(name, suite):
    rows = read_jsonl(f"{ROOT}/results_ext/{name}/{suite}/episodes.jsonl")
    return {(r["task_id"], r["episode_idx"]): r for r in rows}


def rec():
    names = [n for n in ["rec_v1", "rec_v2", "rec_both"] + sys.argv[2:] if os.path.isdir(f"{ROOT}/results_ext/{n}")]
    print(f"{'suite':8} {'fails':>5} " + " ".join(f"{n:>22}" for n in names))
    totals = {n: [0, 0, 0] for n in names}
    rescued_sets = {}
    for suite in SUITES:
        cells = []
        n_fail = 0
        for n in names:
            e = ext(n, suite)
            n_fail = max(n_fail, len(e))
            ok = sum(r["success"] for r in e.values())
            fired = sum(bool(r["events"]) for r in e.values())
            err = sum(r["error"] is not None for r in e.values())
            cells.append(f"{ok:>3} rescued, fired {fired:>2}" + (f" ERR{err}" if err else ""))
            totals[n][0] += ok
            totals[n][1] += fired
            totals[n][2] += len(e)
            rescued_sets.setdefault(n, set()).update((suite, k) for k, r in e.items() if r["success"])
        print(f"{SHORT[suite]:8} {n_fail:>5} " + " ".join(f"{c:>22}" for c in cells))
    print(f"{'TOTAL':8} {'':>5} " + " ".join(f"{t[0]:>3} of {t[2]}, fired {t[1]:>2}".rjust(22) for t in totals.values()))
    if len(names) >= 2:
        union = set().union(*rescued_sets.values())
        print(f"rescued by at least one mode: {len(union)}")
        for a in names:
            for b in names:
                if a < b:
                    print(f"  {a} only: {len(rescued_sets[a] - rescued_sets[b])}, {b} only: {len(rescued_sets[b] - rescued_sets[a])},"
                          f" both: {len(rescued_sets[a] & rescued_sets[b])}")
    # what the rules did in rescued and not-rescued episodes
    for n in names:
        kinds = {}
        for suite in SUITES:
            for r in ext(n, suite).values():
                kind = "+".join(sorted({label.split()[0] for _, label in r["events"]})) or "nothing fired"
                c = kinds.setdefault(kind, [0, 0])
                c[0] += r["success"]
                c[1] += 1
        print(n, {k: f"{v[0]}/{v[1]}" for k, v in kinds.items()})


def compare(names):
    print(f"{'run':24} {'suite':8} {'n':>4} {'new':>5} {'mid':>5} {'lost':>4} {'gained':>6} {'fired':>5} {'err':>3} {'ms/call':>7}")
    for n in names:
        tot = [0, 0, 0, 0, 0, 0, 0, 0.0, 0]
        for suite in SUITES:
            e, m = ext(n, suite), midterm(suite)
            if not e:
                continue
            keys = [k for k in e if k in m]
            new = sum(e[k]["success"] for k in keys)
            mid = sum(m[k]["success"] for k in keys)
            lost = sum(m[k]["success"] and not e[k]["success"] for k in keys)
            gained = sum(e[k]["success"] and not m[k]["success"] for k in keys)
            fired = sum(bool(e[k].get("events")) for k in keys)
            err = sum(e[k].get("error") is not None for k in keys)
            lat = sum(e[k]["latency_sum_s"] for k in keys)
            calls = sum(e[k]["policy_calls"] for k in keys)
            print(f"{n:24} {SHORT[suite]:8} {len(keys):>4} {new:>5} {mid:>5} {lost:>4} {gained:>6} {fired:>5} {err:>3} {1000 * lat / max(calls, 1):>7.1f}")
            for i, v in enumerate([len(keys), new, mid, lost, gained, fired, err, lat, calls]):
                tot[i] += v
        if tot[0]:
            print(f"{n:24} {'TOTAL':8} {tot[0]:>4} {tot[1]:>5} {tot[2]:>5} {tot[3]:>4} {tot[4]:>6} {tot[5]:>5} {tot[6]:>3} {1000 * tot[7] / max(tot[8], 1):>7.1f}"
                  f"   {100 * tot[1] / tot[0]:.2f}% vs {100 * tot[2] / tot[0]:.2f}%")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "rec"
    if mode == "rec":
        rec()
    elif mode == "scr":
        compare(sorted(d for d in os.listdir(f"{ROOT}/results_ext") if d.startswith("scr_")))
    else:
        compare(sys.argv[2:])
