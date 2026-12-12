#!/bin/bash
# One-time setup for `pa.py pbrfusion4`: PBRFusion4 baked-texture depth/normal maps on the local ROCm ComfyUI.
# The node pack auto-downloads PBRFusion4.safetensors (~4.1 GB) on first use; we fetch it here up front
# with a resumable curl so a flaky connection doesn't leave the node pack's non-resumable urllib download
# half-finished. Dependencies are already in the ComfyUI conda env; see dev/PBRFUSION4_ROCM.md.
set -euo pipefail
COMFY=/mnt/ssd/ComfyUI
M=$COMFY/models
NODES=$COMFY/custom_nodes/COMFYUI-PBRFusion4
MODEL=$M/pbrfusion4/PBRFusion4.safetensors
HF=https://huggingface.co/NightRaven109/PBRFusion4/resolve/main/PBRFusion4.safetensors

if [ -d "$NODES" ]; then
  echo "have node pack $NODES"
else
  echo "cloning COMFYUI-PBRFusion4 ..."
  git clone --depth 1 https://github.com/Night1099/COMFYUI-PBRFusion4.git "$NODES"
fi

PY=/mnt/ssd/conda-envs/ComfyUI/bin/python
if ! $PY -c 'import diffusers, transformers, cv2, safetensors' 2>/dev/null; then
  echo "installing PBRFusion4 node dependencies into the ComfyUI env ..."
  $PY -m pip install -r "$NODES/requirements.txt"
fi

mkdir -p "$(dirname "$MODEL")"
if [ -f "$MODEL" ]; then
  echo "have $(basename "$MODEL") ($(du -h "$MODEL" | cut -f1))"
else
  echo "downloading PBRFusion4.safetensors (~4.1 GB, resumable) ..."
  curl -fL -C - -o "$MODEL.part" "$HF" && mv "$MODEL.part" "$MODEL"
fi

echo "now restart ComfyUI so AIXPOLY_PBRFusion4SimpleDepthAndNormalGenerator registers, then:"
echo "  pa.py pbrfusion4 <name> <image.png> [--intensity-blend 0.3] [--opengl] [--no-optimize]"
