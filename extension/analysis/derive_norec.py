"""
derive_norec.py

Gets the "without watchdog" result of a configuration without running all 2,000 episodes a second time.

Idea: the watchdog does nothing until one of its rules fires. So an episode in which no rule fired
is, step for step, the episode that the same model plays without the watchdog. Only the episodes in
which a rule fired have to be played again with the watchdog switched off.

  step 1   python3 derive_norec.py lists <run with watchdog>
           writes results_ext/lists/<run>_fired_<suite>.json: the episodes in which a rule fired, plus
           10 control episodes per suite in which no rule fired (to check that a re-run gives the same result)
  step 2   run those lists without the watchdog (extension/run_list.sh <new name> <run> [model options])
  step 3   python3 derive_norec.py merge <run with watchdog> <re-run> <name of the merged result>
           writes results_ext/<merged>/<suite>/episodes.jsonl and prints the control check

Needs only the Python standard library.
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize as S  # noqa: E402

RES = f"{S.ROOT}/results_ext"
N_CONTROL = 10


def lists(run):
    rng = random.Random(0)
    os.makedirs(f"{RES}/lists", exist_ok=True)
    for suite in S.SUITES:
        e = S.ext(run, suite)
        fired = sorted(k for k, r in e.items() if r["events"])
        quiet = sorted(k for k, r in e.items() if not r["events"])
        control = sorted(rng.sample(quiet, min(N_CONTROL, len(quiet))))
        with open(f"{RES}/lists/{run}_fired_{suite}.json", "w") as f:
            json.dump([list(k) for k in sorted(fired + control)], f)
        with open(f"{RES}/lists/{run}_control_{suite}.json", "w") as f:
            json.dump([list(k) for k in control], f)
        print(f"{S.SHORT[suite]:8} {len(e)} episodes, rule fired in {len(fired)}, control episodes {len(control)}")


def merge(run, rerun, out):
    same = differ = 0
    for suite in S.SUITES:
        e, r = S.ext(run, suite), S.ext(rerun, suite)
        control = {tuple(k) for k in json.load(open(f"{RES}/lists/{run}_control_{suite}.json"))}
        merged = []
        for k in sorted(e):
            if e[k]["events"]:
                if k not in r:
                    sys.exit(f"{suite} {k}: a rule fired but the episode is missing in {rerun}")
                merged.append(r[k])
            else:
                merged.append(e[k])
                if k in control and k in r:
                    if r[k]["success"] == e[k]["success"] and r[k]["policy_steps"] == e[k]["policy_steps"]:
                        same += 1
                    else:
                        differ += 1
                        print(f"  control differs: {suite} {k}: {e[k]['success']}/{e[k]['policy_steps']} steps with watchdog idle,"
                              f" {r[k]['success']}/{r[k]['policy_steps']} steps in the re-run")
        os.makedirs(f"{RES}/{out}/{suite}", exist_ok=True)
        with open(f"{RES}/{out}/{suite}/episodes.jsonl", "w") as f:
            f.writelines(json.dumps(m) + "\n" for m in merged)
        with open(f"{RES}/{out}/{suite}/summary.json", "w") as f:
            json.dump({"suite": suite, "derived_from": [run, rerun], "episodes": len(merged),
                       "successes": sum(m["success"] for m in merged),
                       "note": "episodes without a rule firing are taken from the run with the watchdog; the others were re-run without it"}, f, indent=1)
        print(f"{S.SHORT[suite]:8} {sum(m['success'] for m in merged)}/{len(merged)} without watchdog,"
              f" {sum(x['success'] for x in e.values())}/{len(e)} with watchdog")
    print(f"control episodes: {same} identical, {differ} different")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "lists":
        lists(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "merge":
        merge(*sys.argv[2:])
    else:
        sys.exit(__doc__)
