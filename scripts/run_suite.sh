#!/usr/bin/env bash
# Run one LIBERO task suite with the released OpenVLA-OFT checkpoint inside Docker.
#
# Usage: scripts/run_suite.sh <suite> <trials_per_task> [run_name]
#   suite: libero_spatial | libero_object | libero_goal | libero_10
#   e.g.   scripts/run_suite.sh libero_spatial 10
#
# Env vars:
#   CKPT_DIR  host folder with the checkpoint (default: ../checkpoints/openvla-7b-oft-finetuned-libero-spatial-object-goal-10)
#   IMAGE     Docker image tag (default: openvla-oft-libero:repro)
set -euo pipefail

SUITE=${1:?suite name}
TRIALS=${2:?trials per task}
RUN_NAME=${3:-${SUITE}_${TRIALS}trials}

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
CKPT_DIR=${CKPT_DIR:-$REPO_DIR/../checkpoints/openvla-7b-oft-finetuned-libero-spatial-object-goal-10}
CKPT_DIR=$(cd "$CKPT_DIR" && pwd)
IMAGE=${IMAGE:-openvla-oft-libero:repro}
mkdir -p "$REPO_DIR/results/$RUN_NAME"

# The checkpoint is mounted writable: the authors' loader syncs config/modeling files into it.
# --ulimit: every LIBERO env.reset() leaks ~50 open mesh files (robosuite hard reset). With Docker's default
# soft limit of 1024 the 21st reset fails, and LIBERO's reset wrapper then retries forever (silent hang).
docker run --rm --gpus all --ulimit nofile=524288:524288 \
    -v "$CKPT_DIR":/checkpoints/oft \
    -v "$REPO_DIR":/workspace \
    "$IMAGE" \
    python /workspace/scripts/run_eval_logged.py \
        --out_dir "/workspace/results/$RUN_NAME" \
        --pretrained_checkpoint /checkpoints/oft \
        --task_suite_name "$SUITE" \
        --num_trials_per_task "$TRIALS" \
        --center_crop True \
        --seed 7 \
    2>&1 | tee "$REPO_DIR/results/$RUN_NAME/console.log"

# Files created inside the container belong to root; hand them back to the host user.
docker run --rm -v "$CKPT_DIR":/checkpoints/oft -v "$REPO_DIR":/workspace "$IMAGE" \
    chown -R "$(id -u):$(id -g)" "/workspace/results/$RUN_NAME" /checkpoints/oft
