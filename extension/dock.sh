#!/usr/bin/env bash
# Run a command inside the extension image with the checkpoint and this repository mounted.
# Usage: extension/dock.sh python /workspace/extension/smoke_test.py --quant 4bit
#   NAME=my_container extension/dock.sh ...   gives the container a name (useful for long runs)
set -uo pipefail

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
CKPT_DIR=${CKPT_DIR:-$REPO_DIR/../checkpoints/openvla-7b-oft-finetuned-libero-spatial-object-goal-10}
CKPT_DIR=$(cd "$CKPT_DIR" && pwd)
IMAGE=${IMAGE:-openvla-oft-libero:ext}
NAME_ARG=()
[ -n "${NAME:-}" ] && NAME_ARG=(--name "$NAME")

# --ulimit: every LIBERO env.reset() leaks open files; Docker's default limit of 1024 makes long runs hang.
# The container runs as root (LIBERO keeps its config in /root); files are handed back to the host user afterwards.
docker run --rm --gpus all --ulimit nofile=524288:524288 "${NAME_ARG[@]}" \
    -v "$CKPT_DIR":/checkpoints/oft \
    -v "$REPO_DIR":/workspace \
    "$IMAGE" "$@"
STATUS=$?

# Files created inside the container belong to root; hand them back to the host user.
docker run --rm -v "$CKPT_DIR":/checkpoints/oft -v "$REPO_DIR":/workspace "$IMAGE" \
    chown -R "$(id -u):$(id -g)" /workspace/extension /workspace/results_ext /checkpoints/oft 2>/dev/null
exit $STATUS
