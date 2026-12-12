#!/bin/bash
# One-time setup for `pa.py sam31`: SAM 3.1 open-vocabulary segmentation on the local ROCm ComfyUI.
# ComfyUI >= 0.38 has native SAM3 nodes; this only downloads the Comfy-Org repackaged checkpoint.
# No custom nodes and no loader patches are needed - CheckpointLoaderSimple auto-detects SAM3.1.
set -euo pipefail
M=/mnt/ssd/ComfyUI/models
F="$M/checkpoints/sam3.1_multiplex_fp16.safetensors"
BASE=https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints
URL=${SAM31_URL:-$BASE/sam3.1_multiplex_fp16.safetensors}

if [ -f "$F" ]; then
  echo "have $(basename "$F") ($(du -h "$F" | cut -f1))"
else
  echo "downloading sam3.1_multiplex_fp16.safetensors (1.75 GB, resumable) ..."
  mkdir -p "$M/checkpoints"
  curl -fL -C - -o "$F.part" "$URL" && mv "$F.part" "$F" && echo "done $(basename "$F")"
fi

echo "checkpoint: $F"
echo "now restart ComfyUI so CheckpointLoaderSimple sees the new file, then: pa.py sam31 <name> <image> <object>"
