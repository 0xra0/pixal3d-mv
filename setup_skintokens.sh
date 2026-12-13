#!/usr/bin/env bash
# One-time setup for SkinTokens auto-rigging on this ComfyUI rig (gfx1030/ROCm).
# Installs the dependency-free Aero-Ex node pack and downloads a converted checkpoint.
# Idempotent: rerunning is a no-op. Restart ComfyUI after the first run.
set -euo pipefail

COMFY=/mnt/ssd/ComfyUI
NODES=$COMFY/custom_nodes/ComfyUI-SkinTokens
MODEL_DIR=$COMFY/models/checkpoints
MODEL=$MODEL_DIR/skintokens_bf16.safetensors
HF=https://huggingface.co/Aero-Ex/ComfyUI-SkinToken/resolve/main/checkpoints/skintokens_bf16.safetensors

# SKINTOKENS_QUANT=int8 selects the smaller 0.70 GB INT8 ConvRot checkpoint instead.
if [ "${SKINTOKENS_QUANT:-bf16}" = "int8" ]; then
  MODEL=$MODEL_DIR/skintokens_int8_convrot.safetensors
  HF=https://huggingface.co/Aero-Ex/ComfyUI-SkinToken/resolve/main/checkpoints/skintokens_int8_convrot.safetensors
fi

if [ -d "$NODES" ]; then
  echo "have node pack $NODES"
else
  echo "cloning ComfyUI-SkinTokens ..."
  git clone --depth 1 https://github.com/Aero-Ex/ComfyUI-SkinTokens.git "$NODES"
fi

# ComfyUI 0.38 removed Llama2_.forward(freqs_cis=...), which this upstream pack still passes.
# Apply the small adapter once (idempotent via grep) so a fresh clone works here.
MODEL_PY=$NODES/skintokens/model.py
if grep -q '_generate_impl' "$MODEL_PY"; then
  echo "have ComfyUI 0.38 RoPE compatibility patch"
else
  echo "applying ComfyUI 0.38 RoPE compatibility patch ..."
  PATCH=$(cd "$(dirname "$0")" && pwd)/dev/skintokens_comfy038.patch
  (cd "$NODES/skintokens" && patch -p1 --forward < "$PATCH")
fi

mkdir -p "$MODEL_DIR"
if [ -f "$MODEL" ]; then
  echo "have $(basename "$MODEL") ($(du -h "$MODEL" | cut -f1))"
else
  echo "downloading $(basename "$MODEL") (resumable) ..."
  curl -fL -C - -o "$MODEL.part" "$HF" && mv "$MODEL.part" "$MODEL"
fi

echo "done. Restart ComfyUI so SkinTokensModelLoader / SkinTokensGenerator register."
