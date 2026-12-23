"""
make_numbers.py

Collects every number that appears in the final slides into one file, slides/final_numbers.json,
so that no result is typed by hand. Runs that are not finished yet simply give null entries
(the slides show them as a dash). Run it inside the extension image:

  extension/dock.sh python /workspace/extension/analysis/make_numbers.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize as S  # noqa: E402

ROOT = S.ROOT
RES = f"{ROOT}/results_ext"
# Names of the full runs (2,000 episodes each). Change them here if a run is repeated under another name.
FULL = {"recovery": "full_rec", "compressed": "full_q4p", "compressed_recovery": "full_q4p_rec"}
HELD_OUT = {"recovery": "held_rec", "baseline": "held_base"}  # other random seed, see slides
CLEAN = ["clean_base", "clean_q4", "clean_q4p", "clean_p"]  # speed and memory, measured alone on the GPU


def summary(name, suite):
    path = f"{RES}/{name}/{suite}/summary.json"
    return json.load(open(path)) if os.path.exists(path) and os.path.getsize(path) > 0 else None


def recovery_tests():
    """The 71 failed midterm episodes, re-run with each recovery mode."""
    out = {"suites": [S.SHORT[s] for s in S.SUITES], "modes": {}, "types": {}}
    runs = {m: {s: S.ext(n, s) for s in S.SUITES} for m, n in
            [("stall", "rec_v1"), ("regrasp", "rec_v2"), ("both", "rec_both")]}
    for m, per_suite in runs.items():
        out["modes"][m] = {
            "failures": [len(per_suite[s]) for s in S.SUITES],
            "rescued": [sum(r["success"] for r in per_suite[s].values()) for s in S.SUITES],
            "fired": [sum(bool(r["events"]) for r in per_suite[s].values()) for s in S.SUITES],
            # successes in which no rule fired are luck (the episode is not perfectly repeatable), not rescues
            "rescued_without_firing": sum(r["success"] and not r["events"] for s in S.SUITES for r in per_suite[s].values()),
        }
    # What goes wrong in each failed episode. Up to the first rule firing the run equals the original one,
    # so "the stall rule fired in rec_v1" means "the original episode contains a stall", and so on.
    for s in S.SUITES:
        counts = {"empty grasp only": 0, "both": 0, "stall only": 0, "neither": 0}
        for k in runs["stall"][s]:
            stall, empty = bool(runs["stall"][s][k]["events"]), bool(runs["regrasp"][s][k]["events"])
            counts["both" if stall and empty else "stall only" if stall else "empty grasp only" if empty else "neither"] += 1
        out["types"][S.SHORT[s]] = counts
    ok = {m: {(s, k) for s in S.SUITES for k, r in runs[m][s].items() if r["success"]} for m in runs}
    out["rescued_by_stall_only_rule_not_regrasp_rule"] = len(ok["stall"] - ok["regrasp"])
    out["rescued_by_regrasp_rule_not_stall_rule"] = len(ok["regrasp"] - ok["stall"])
    out["rescued_by_each_rule_alone"] = len(ok["stall"] & ok["regrasp"])
    return out


def compare(name, base=None):
    """One run against the midterm run (or against another run), episode by episode."""
    out = {"name": name, "suites": {}, "complete": True}
    tot = dict(n=0, new=0, old=0, lost=0, gained=0, fired=0, lost_fired=0, gained_fired=0, err=0, lat=0.0, calls=0)
    for s in S.SUITES:
        e = S.ext(name, s)
        m = S.ext(base, s) if base else S.midterm(s)
        keys = [k for k in e if k in m]
        if summary(name, s) is None:
            out["complete"] = False
        if not keys:
            continue
        c = dict(
            n=len(keys), new=sum(e[k]["success"] for k in keys), old=sum(m[k]["success"] for k in keys),
            lost=sum(m[k]["success"] and not e[k]["success"] for k in keys),
            gained=sum(e[k]["success"] and not m[k]["success"] for k in keys),
            fired=sum(bool(e[k].get("events")) for k in keys),
            lost_fired=sum(m[k]["success"] and not e[k]["success"] and bool(e[k].get("events")) for k in keys),
            gained_fired=sum(e[k]["success"] and not m[k]["success"] and bool(e[k].get("events")) for k in keys),
            err=sum(e[k].get("error") is not None for k in keys),
            lat=sum(e[k]["latency_sum_s"] for k in keys), calls=sum(e[k]["policy_calls"] for k in keys),
        )
        for k2 in tot:
            tot[k2] += c[k2]
        out["suites"][S.SHORT[s]] = c
    out["total"] = tot if tot["n"] else None
    return out


def gap_series(suite, task, episode, n_steps):
    """Finger gap in millimetres at every step, without and with recovery (for the line chart)."""
    name = f"t{task:02d}_e{episode:02d}.npz"
    series = {}
    for label, run in (("before", "fail_rerun"), ("after", "rec_both")):
        path = f"{RES}/{run}/{suite}/traces/{name}"
        if not os.path.exists(path):
            return None
        grip = np.load(path)["grip"]
        gap = (grip[:, 0] - grip[:, 1]) * 1000
        series[label] = [round(float(g), 2) if i < len(gap) else None for i, g in enumerate(np.resize(gap, n_steps))]
        series[label] = [v if i < len(gap) else None for i, v in enumerate(series[label])]
        series[label + "_steps"] = int(len(gap))
    return series


def offline():
    """Selected rows of the offline tests (200 saved model inputs)."""
    out = {}
    for name in ("none", "4bit", "4bit-llm", "4bit-llm_nohooks", "none_cams", "final_none", "final_4bit", "final_4bit-llm"):
        path = f"{RES}/offline/{name}.json"
        if os.path.exists(path):
            d = json.load(open(path))
            out[name] = {"vram_after_load_gib": d["vram_after_load"]["allocated_gib"], "layers": d["layers"],
                         "rows": [{k: v for k, v in r.items() if k != "_setting"} for r in d["rows"]]}
    return out


def clean():
    """Short runs made alone on the GPU: the only valid numbers for speed and peak memory."""
    out = {}
    for name in CLEAN:
        rows = [summary(name, s) for s in S.SUITES]
        rows = [r for r in rows if r]
        if rows:
            calls = sum(r["policy_speed"]["calls"] for r in rows)
            out[name] = {
                "latency_ms": round(sum(r["policy_speed"]["latency_mean_ms"] * r["policy_speed"]["calls"] for r in rows) / calls, 1),
                "peak_nvidia_smi_gib": max(r["vram"]["peak_nvidia_smi_gib"] for r in rows),
                "peak_torch_gib": max(r["vram"]["peak_torch_allocated_gib"] for r in rows),
                "after_load_gib": rows[0]["vram"]["after_model_load_gib"],
                "calls": calls,
            }
    return out


def main():
    numbers = {
        "recovery_tests": recovery_tests(),
        "screening": {n: compare(n) for n in sorted(os.listdir(RES)) if n.startswith("scr_")},
        "full": {k: compare(n) for k, n in FULL.items()},
        "held_out": {"recovery_vs_baseline": compare(HELD_OUT["recovery"], HELD_OUT["baseline"])},
        "clean": clean(),
        "offline": offline(),
        "gap_example": gap_series("libero_spatial", 9, 12, 220),
    }
    path = f"{ROOT}/slides/final_numbers.json"
    with open(path, "w") as f:
        json.dump(numbers, f, indent=1)
    print("wrote", path)
    for k, v in numbers["full"].items():
        print(k, v["complete"], v["total"])


if __name__ == "__main__":
    main()
