#!/usr/bin/env bash
# Download the released OpenVLA-OFT LIBERO checkpoint (one policy for all four suites, ~15.5 GB)
# from Hugging Face into ../checkpoints (outside the repository). Resumable: re-run to continue.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
NAME=openvla-7b-oft-finetuned-libero-spatial-object-goal-10
DEST=${1:-$REPO_DIR/../checkpoints/$NAME}
URL=https://huggingface.co/moojink/$NAME/resolve/main
mkdir -p "$DEST"

FILES=(
    added_tokens.json config.json configuration_prismatic.py dataset_statistics.json generation_config.json
    model.safetensors.index.json modeling_prismatic.py preprocessor_config.json processing_prismatic.py
    processor_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json
    proprio_projector--300000_checkpoint.pt action_head--300000_checkpoint.pt
    model-00001-of-00004.safetensors model-00002-of-00004.safetensors
    model-00003-of-00004.safetensors model-00004-of-00004.safetensors
)
for f in "${FILES[@]}"; do
    echo "downloading $f"
    curl -fSL -C - --retry 5 -o "$DEST/$f" "$URL/$f"
done
echo "checkpoint ready in $DEST"
