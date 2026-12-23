# Finding and Fixing What Still Goes Wrong in OpenVLA-OFT

A training-free recovery watchdog and a compact model on LIBERO. Final project of the course Intelligent Manufacturing Systems (Fall 2026, NTUST).

The project reproduces [OpenVLA-OFT](https://github.com/moojink/openvla-oft) (Kim, Finn, Liang, RSS 2025) on the LIBERO benchmark, measures what still goes wrong, and fixes two problems. **Nothing is retrained**: the authors' released checkpoint is used as it is, and all changes act while the model runs.

| Problem | Measured cause | Fix |
|---|---|---|
| The robot gives up: 71 of 2,000 episodes fail, all by time-out | The policy has no memory, is deterministic and never checks success. After an empty grasp or a stall it repeats the same plan | **Watchdog** ([`extension/recovery.py`](extension/recovery.py)): two rules on the gripper state open and lift the gripper, or back the arm off; the policy then plans again |
| The model is heavy: 16.2 GiB, 206 ms per call | 14.4 GiB are 16-bit weights; 85% of the input tokens are image patches that get only 8% of the attention of the action slots | **Compact model** ([`extension/oft_ext.py`](extension/oft_ext.py)): 4-bit language model, and 192 of 512 image tokens kept after layer 3 |

The single techniques are known. The contribution is the diagnosis that links each one to a measured cause, and the test of each fix for harm.

## Results

Success on 2,000 episodes (4 suites x 10 tasks x 50 trials), one RTX 3090:

| | Reproduced | + watchdog | + compact model | Both |
|---|---|---|---|---|
| Success | 96.5% | 97.5% | 96.7% | 97.2% |
| Peak GPU memory | 16.2 GiB | 16.2 GiB | 7.5 GiB | 7.5 GiB |
| Time per call (8 actions) | 206 ms | 206 ms | 206 ms | 206 ms |

On 2,000 held-out scenes (another simulator seed) the watchdog raises success from 95.8% to 96.8%.

## Quick start

You need Linux, an NVIDIA GPU (18 GB or more for the 16-bit model), Docker, and the NVIDIA Container Toolkit.

```bash
docker build -t openvla-oft-libero:repro -f docker/Dockerfile .     # environment, 20-40 min
docker build -t openvla-oft-libero:ext extension/docker             # adds 4-bit support
scripts/download_checkpoint.sh                                      # released checkpoint, 15.5 GB, into ../checkpoints
```

Run all 2,000 episodes (several hours; an interrupted run continues with the same command):

```bash
extension/run_config.sh full_rec 50 --recover both                  # full model + watchdog
extension/run_config.sh full_q4p_rec 50 --quant 4bit-llm --strip_hooks 1 --prune_layer 3 --keep 0.25 --keep_wrist 0.5 --recover both   # compact model + watchdog
```

For a short test, use `1` instead of `50` and a new name. Print the result tables from the included logs:

```bash
python3 extension/analysis/summarize.py full full_rec full_q4p_rec
```

More detail on the final project is in [`extension/README.md`](extension/README.md).

## What is in this repository

| Path | Content |
|---|---|
| `docker/`, `scripts/` | Dockerfile and scripts of the baseline reproduction |
| `extension/` | the final project: watchdog, compact model, evaluation loop, analysis |
| `results/` | baseline: `summary.json` (GPU, memory, time, success) and one line per episode |
| `results_ext/` | final project: the same files for every run, the offline tests and the episode lists |
| `slides/final_numbers.json` | every number used in the report, computed by `extension/analysis/make_numbers.py` |

No dataset is needed for evaluation. Checkpoints, videos and per-step logs are not in the repository. LIBERO scenes come from the LIBERO package inside the Docker image.

---

# Baseline: reproducing OpenVLA-OFT on LIBERO

The authors' released checkpoint is evaluated with their **unmodified** evaluation script, inside Docker, on a single consumer GPU (RTX 3090, 24 GB). No training is performed. A thin wrapper adds the measurements required by the course: GPU model, peak VRAM, wall-clock time, and per-call latency.

## Result

Success rate (%) on the four LIBERO task suites, 10 tasks × 50 trials = 500 episodes per suite (the paper's protocol), seed 7.

| | Spatial | Object | Goal | Long | Average |
|---|---|---|---|---|---|
| Paper, Table XIV (one policy for all 4 suites, A100) | 97.7 | 98.0 | 96.1 | 95.3 | 96.8 |
| **This reproduction (RTX 3090)** | **97.8** (489/500) | **97.4** (487/500) | **96.0** (480/500) | **94.6** (473/500) | **96.5** (1929/2000) |
| Difference (pp) | +0.1 | −0.6 | −0.1 | −0.7 | −0.3 |

All four suites are within 0.7 pp of the paper. With 500 episodes per suite the standard error of a success rate near 97% is about 0.8 pp (95% interval ≈ ±1.5 pp), so the differences are within sampling noise: **the LIBERO result reproduces.**

Resources (measured per suite, see `results/<suite>_50trials/summary.json`):

| | Spatial | Object | Goal | Long |
|---|---|---|---|---|
| Peak VRAM, nvidia-smi (GiB) | 16.8 | 16.6 | 16.5 | 17.1 |
| Peak VRAM, PyTorch allocated (GiB) | 15.0 | 15.0 | 15.0 | 15.0 |
| Wall-clock time, 500 episodes (min) | 70.8 | 78.2 | 66.5 | 127.7 |
| Policy latency per call, mean / p95 (ms) | 203.3 / 222.0 | 203.3 / 221.4 | 203.3 / 220.1 | 204.3 / 222.5 |
| Action throughput (actions/s) | 39.4 | 39.4 | 39.4 | 39.2 |

Total evaluation time 5.7 h for 2,000 episodes (excluding the interrupted runs in the [run log](#run-log)). The model weights alone take 14.4 GiB after loading. During the run the GPU drew 204 W on average (max 254 W) and stayed at or below 72 °C.

Paper reference for speed (Table II, A100, 100 queries): OFT with additional inputs (2 images + proprio) 0.112 s per call, 71.4 Hz; original OpenVLA 0.240 s, 4.2 Hz. Our RTX 3090 is about 1.8× slower per call than the paper's A100. The 280 W power limit had no measurable effect: Object (partly run at 350 W) has the same mean latency as the other suites, and the GPU never reached 280 W.

Hardest tasks (lowest success, of 50 trials): Long "put the yellow and white mug in the microwave and close it" 44; Spatial "pick up the black bowl on the stove and place it on the plate" 45; Object "pick up the alphabet soup and place it in the basket" 45; Goal "open the top drawer and put the bowl inside" and "put the wine bottle on the rack" 45 each.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3090, 24 GB (driver 595.91.07); power limit 280 W from 2026-10-04 01:59 (see [Run log](#run-log)) |
| CPU / RAM | Intel Core i7-10700 (8 cores) / 30 GB |
| Host OS | Ubuntu 26.04, Docker 29.1.3, NVIDIA Container Toolkit 1.20.1 |
| Container | `nvidia/cuda:12.1.1-base-ubuntu22.04`, Python 3.10, PyTorch 2.2.0 (CUDA 12.1), transformers 4.40.1 (authors' fork), robosuite 1.4.1, MuJoCo 3.1.6, TensorFlow 2.15.0 |
| openvla-oft commit | `e4287e94541f459edc4feabc4e181f537cd569a8` |
| LIBERO commit | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |
| Checkpoint | [`moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10`](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10) |

## How to reproduce

**Prerequisites:** Linux with an NVIDIA GPU (≥ 18 GB VRAM), Docker, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Check that Docker sees the GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

**1. Build the image** (~20–40 min; clones the upstream code at the pinned commits):

```bash
docker build -t openvla-oft-libero:repro -f docker/Dockerfile .
```

**2. Download the checkpoint** (~15.5 GB) into `../checkpoints/`, outside the repository:

```bash
scripts/download_checkpoint.sh
```

**3. Smoke test** (1 trial for each of the 10 Spatial tasks, ~5 min):

```bash
scripts/run_suite.sh libero_spatial 1 smoke_libero_spatial_1trial
```

**4. Full evaluation** (4 suites × 500 episodes; 5.7 h on our RTX 3090):

```bash
scripts/run_all.sh 50
```

Single suite: `scripts/run_suite.sh <libero_spatial|libero_object|libero_goal|libero_10> <trials_per_task>`. `run_all.sh` skips suites that already have a `summary.json`, so it can be re-run after an interruption. Progress while running:

```bash
python3 scripts/progress.py
```

Each run writes to `results/<suite>_<N>trials/`:

| File | Content |
|---|---|
| `summary.json` | success rate overall and per task, GPU/driver/PyTorch versions, peak VRAM, wall-clock time, latency (mean/p50/p95) and throughput |
| `episodes.jsonl` | one line per episode: task, success, steps, policy calls, duration (written as each episode finishes) |
| `console.log` | full console output of the authors' script |
| `rollouts/` | an MP4 video of every episode (not committed; large) |
| `experiments/logs/` | the authors' own text log |

## What the wrapper measures

[`scripts/run_eval_logged.py`](scripts/run_eval_logged.py) imports the authors' `run_libero_eval.py` and wraps three of its functions without changing their behaviour:

- `get_action` → latency per policy call (CUDA-synchronized wall time, including image preprocessing; first call excluded as warm-up). One call returns a chunk of 8 actions, so throughput = 8 / mean latency.
- `run_episode` → per-episode success, length and duration.
- `initialize_model` → model loading time and VRAM after loading. Loading runs from the repo root, as in the authors' instructions, because their loader syncs `modeling_prismatic.py` into a local checkpoint by searching `./prismatic/`.

Peak VRAM is reported two ways: PyTorch's allocator peak (`torch.cuda.max_memory_allocated`), and the peak of `nvidia-smi` memory used, sampled every 0.5 s (this includes the CUDA context and the renderer).

Note: the paper's latency is the model call alone, averaged over 100 queries on an A100. Ours is measured during the full evaluation on an RTX 3090, so the comparison is indicative, not exact.

## Reproduction issues and fixes

The upstream instructions assume a conda environment from early 2025. Recreating it in Docker in late 2026 needed these changes, all in [`docker/Dockerfile`](docker/Dockerfile) and [`scripts/run_suite.sh`](scripts/run_suite.sh):

| Problem | Cause | Fix |
|---|---|---|
| **Evaluation hangs forever at episode 20** (100% CPU, no output) | Every LIBERO `env.reset()` (robosuite hard reset) leaks ~50 open mesh file handles. Docker's default soft limit is 1,024 open files, so the 21st reset fails. LIBERO's reset wrapper uses `finally: continue`, which swallows every exception and retries forever. Found with `py-spy` and reproduced with [`scripts/debug_reset.py`](scripts/debug_reset.py). | `docker run --ulimit nofile=524288:524288` (120 consecutive resets tested) |
| `ImportError: cannot import name 'runtime_version' from 'google.protobuf'` | The newest `tensorflow-metadata` needs protobuf ≥ 5; TensorFlow 2.15 pins protobuf 4.x | Pin `tensorflow-metadata==1.14.0`, contemporary with the authors' `tensorflow_datasets==4.9.3` |
| `ModuleNotFoundError: No module named 'libero'` | LIBERO's top-level folder has no `__init__.py`, so a modern editable install is not importable | `ENV PYTHONPATH=/opt/LIBERO` |
| `evdev` fails to build | robosuite pulls in `evdev` (keyboard teleop), which needs a C compiler | Install `build-essential` |
| Headless rendering | No display in the container | `MUJOCO_GL=egl`, `NVIDIA_DRIVER_CAPABILITIES=all`, NVIDIA EGL vendor file |
| LIBERO stops at an interactive prompt on first import | It asks where to store datasets when `~/.libero/config.yaml` is missing | Pre-create the config in the image |

Not needed: `flash-attn` (only used for training; the eval code has it commented out).

Harmless output: at the end of each run robosuite prints `EGLError` from `MjRenderContext.__del__` while Python shuts down. This happens after all results are saved.

## Run log

| Time | Event |
|---|---|
| 2026-10-03 17:14 | Smoke test, Spatial, 1 trial per task |
| 2026-10-03 17:41 | Full run started; hung at Spatial episode 20 (file-handle limit, see above). Kept in `results/failed_hang_libero_spatial_ep20/` |
| 2026-10-04 00:01 | Full run restarted with the `--ulimit` fix |
| 2026-10-04 ~01:15 | Host powered off abruptly at Spatial episode 496/500 (no kernel, GPU or memory errors logged). Partial results kept in `results/partial_crash_libero_spatial_496ep/` |
| 2026-10-04 01:49 | Restarted in the order Object → Goal → Long → Spatial |
| 2026-10-04 01:59 | GPU power limit lowered 350 W → 280 W as a precaution (affects speed only, not success) |
| 2026-10-04 07:34 | All four suites finished (Object 03:08, Goal 04:15, Long 06:23, Spatial 07:34), no further interruptions |

## Repository layout

```
docker/Dockerfile               reproducible environment (pinned commits and versions)
scripts/run_eval_logged.py      wrapper around the authors' eval script: VRAM, time, latency, per-episode log
scripts/run_suite.sh            run one suite in Docker
scripts/run_all.sh              run all four suites (resumable)
scripts/progress.py             progress of a running evaluation
scripts/download_checkpoint.sh  download the released checkpoint
scripts/debug_reset.py          minimal reproduction of the LIBERO reset hang
results/                        summaries and per-episode logs (videos excluded)
```

Datasets, checkpoints and videos are not committed.

## Citation

```bibtex
@inproceedings{kim2025openvlaoft,
  title     = {Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success},
  author    = {Kim, Moo Jin and Finn, Chelsea and Liang, Percy},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2025}
}
```
