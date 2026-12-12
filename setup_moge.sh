#!/bin/bash
# One-time setup for `pa.py moge`: native ComfyUI MoGe nodes need no custom node pack, only
# the Comfy-Org repackaged weights in models/geometry_estimation/. Default is MoGe-2 (metric
# depth + normals, recommended); the other three checkpoints are optional.
set -euo pipefail
COMFY=/mnt/ssd/ComfyUI
DIR=$COMFY/models/geometry_estimation
HF=https://huggingface.co/Comfy-Org/MoGe/resolve/main/geometry_estimation

mkdir -p "$DIR"
# name:size-in-MiB — MoGe-2 is the default; the rest are optional but small enough to cache.
for spec in \
  "moge_1_vitl_fp16.safetensors" \
  "moge_2_vitl_normal_fp16.safetensors" \
  "moge_3_vitl_fp16.safetensors" \
  "moge_3_vitg_fp16.safetensors"; do
  f=$DIR/$spec
  if [ -f "$f" ]; then
    echo "have $spec ($(du -h "$f" | cut -f1))"
  else
    echo "downloading $spec (resumable) ..."
    curl -fL -C - -o "$f.part" "$HF/$spec" && mv "$f.part" "$f"
  fi
done

echo "MoGe nodes are built into ComfyUI 0.38+; a restart is only needed if ComfyUI was running"
echo "before an update. Then:"
echo "  pa.py moge <name> <image.png> [--mode depth_colored|depth|normal|mask|mesh]"
