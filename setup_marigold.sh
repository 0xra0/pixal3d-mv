#!/bin/bash
# One-time setup for `pa.py marigold`: Marigold V2 depth / normals / albedo on the local ROCm ComfyUI.
# Uses ComfyUI's bring-your-own-weights path (path A): the frozen Qwen-Image-Edit DiT and VAE are
# already on this rig, so only the custom nodes, the depth LoRA, and the few-MB prompt embeddings
# are needed. The normals/albedo LoRAs are already in models/loras/ on this rig.
set -euo pipefail
COMFY=/mnt/ssd/ComfyUI
M=$COMFY/models
NODES=$COMFY/custom_nodes/ComfyUI-Marigold-v2
HF=https://huggingface.co/huawei-bayerlab/marigold-v2-0/resolve/main
EMB=$M/marigold-v2/Marigold-V2/qwen_text_embeddings

if [ -d "$NODES" ]; then
  echo "have node pack $NODES"
else
  echo "cloning ComfyUI-Marigold-v2 ..."
  git clone --depth 1 https://github.com/visualbruno/ComfyUI-Marigold-v2 "$NODES"
fi

# Dependencies are already present in the ComfyUI conda env (diffusers 0.38, peft 0.19,
# bitsandbytes 0.50); pip install -r is only needed if a future node-pack revision bumps them.
if ! /mnt/ssd/conda-envs/ComfyUI/bin/python -c 'import diffusers, peft, bitsandbytes' 2>/dev/null; then
  echo "installing Marigold node dependencies into the ComfyUI env ..."
  /mnt/ssd/conda-envs/ComfyUI/bin/python -m pip install -r "$NODES/requirements.txt"
fi

# The two Loras already on the rig are named marigoldv2-{normals,albedo}.safetensors.
# Fetch the matching default depth checkpoint so `pa.py marigold ... --modality depth` works too.
DEPTH=$M/loras/marigoldv2-depth-Log-stage2.safetensors
if [ -f "$DEPTH" ]; then
  echo "have $(basename "$DEPTH") ($(du -h "$DEPTH" | cut -f1))"
else
  echo "downloading Marigold V2 Log-stage2 checkpoint (1.8 GB, resumable) ..."
  curl -fL -C - -o "$DEPTH.part" "$HF/depth/Log-stage2/trainables.safetensors" && mv "$DEPTH.part" "$DEPTH"
fi

# Frozen prompt embeddings - one set per modality (the text encoder is replaced by these).
mkdir -p "$EMB"
for spec in \
  "depth:qwen_edit_2509_qwen_depth_realimg512" \
  "normals:qwen_edit_2509_qwen_normals_dummy512" \
  "albedo:qwen_edit_2509_qwen_albedo_rgb_dummy512"; do
  modality=${spec%%:*}
  prefix=${spec#*:}
  for kind in embeds mask; do
    f="$EMB/${prefix}_prompt_${kind}.pt"
    if [ -f "$f" ]; then
      echo "have $(basename "$f")"
    else
      echo "downloading $(basename "$f") ..."
      curl -fL -C - -o "$f.part" "$HF/qwen_text_embeddings/${prefix}_prompt_${kind}.pt" && mv "$f.part" "$f"
    fi
  done
done

echo "now restart ComfyUI so MarigoldV2LoRALoader / MarigoldV2Predict register, then:"
echo "  pa.py marigold <name> <image.png> [--modality depth|normals|albedo]"
