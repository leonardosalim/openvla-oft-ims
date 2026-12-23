# Final project: finding and fixing what still goes wrong in OpenVLA-OFT

The midterm reproduced OpenVLA-OFT on LIBERO: 96.5% success (1,929 of 2,000 episodes), 17.1 GiB peak
GPU memory, 203 ms per model call on an RTX 3090. This folder holds the final project. It asks what
still goes wrong in that reproduced system, finds the cause, and fixes it. Nothing is retrained; the
authors' checkpoint and code are used as they are, and the midterm files (`results/`, `scripts/`,
`docker/`) are not touched.

| | Problem | Cause (measured) | Fix |
|---|---|---|---|
| 1 | 71 episodes fail, all by time-out | The policy has no memory, is deterministic and never checks success. When the gripper closes on nothing or the arm stalls, the same images come back and it repeats the same plan | A watchdog (`recovery.py`) with two rules changes the scene with a short scripted move and lets the policy plan again |
| 2 | 17.1 GiB and 203 ms per call | 14.4 GiB are 16-bit weights. 79% of the time is spent in the language model, and 85% of its tokens are image patches that the action slots hardly attend to | 4-bit weights for the language model only, and image patches with low attention are dropped after layer 3 (`oft_ext.py`) |

Results are in `../results_ext/`. Print them with `python3 extension/analysis/summarize.py rec`, `scr`
or `full <run> ...`. The per-step logs and videos are not in the
repository because of their size; the diagnosis scripts in `analysis/` need them and work after a new run.

## How to run

Everything runs inside the Docker image `openvla-oft-libero:ext`, which is the midterm image plus
`bitsandbytes` and `accelerate`:

```bash
docker build -t openvla-oft-libero:ext extension/docker
```

```bash
extension/run_config.sh full_rec 50 --recover both
```

That command plays all 2,000 episodes with the watchdog. Other useful options of `run_eval_ext.py`:
`--quant 4bit-llm`, `--keep 0.25 --keep_wrist 0.5 --prune_layer 3`, `--episodes <list.json>`,
`--env_seed 1`. A run can be stopped at any time (this PC sometimes loses power); the same command
continues where it stopped. After a power-off, `extension/resume_all.sh` restarts every unfinished run.

## Files

| File | What it does |
|---|---|
| `run_eval_ext.py` | Evaluation loop. Follows the authors' loop and adds: a per-step log (gripper position, finger gap, commands), the watchdog, a list of episodes to run, resumable output |
| `recovery.py` | The watchdog: rule A (empty grasp) and rule B (stall) |
| `oft_ext.py` | Loads the model in 16-bit or 4-bit and replaces the forward pass by a loop over the 32 language-model layers, so that image tokens can be dropped in the middle. Without dropping it returns exactly the authors' actions |
| `offline_bench.py` | Fast tests without the simulator: replays saved model inputs and measures time, memory and how much the actions change |
| `grids/*.json` | The settings tested offline |
| `run_config.sh`, `run_fail_set.sh`, `run_list.sh` | Launchers: all episodes, the 71 failed midterm episodes, or a list |
| `queue_*.sh`, `resume_all.sh` | Chains of runs |
| `analysis/summarize.py` | Result tables |
| `analysis/derive_norec.py` | Gets the result without watchdog from a run with watchdog by re-playing only the episodes in which a rule fired |
| `analysis/make_numbers.py` | Writes every number used in the slides to `slides/final_numbers.json` |
| `analysis/*.py` (others) | Diagnosis: stall statistics, empty-grasp statistics, picture sheets |

## Two things to know before comparing runs

**Scenes depend on the number of earlier resets.** Every `env.reset()` draws random numbers that move
the objects slightly (the authors mention this next to `env.seed(0)`). An episode played alone
therefore starts from another scene than the same episode in a full run: 6 of the 11 failed Spatial
episodes succeeded when re-run alone, with no change to the model. `run_eval_ext.py` replays the resets
of skipped episodes (`--replay_resets 1`, the default). With that, all 71 midterm failures fail again
and 79 of 80 re-run episodes have the same outcome and the same number of steps.

**Speed and memory numbers are only valid when the GPU does nothing else.** Many runs here shared the
GPU with another run to save time. Their success rates are valid, their latencies are not. The numbers
in the slides come from separate short runs made alone on the GPU (`clean_*`).
