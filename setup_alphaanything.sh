#!/bin/bash
# One-time setup for `pa.py alpha`: AlphaAnything RGBA extraction via supElement's native
# ComfyUI pack + WLuLi's adapter. The pack registers three nodes (LoRA loader, element prompts,
# RGBA VAE decode); the adapter holds the alpha branch. No loader patches are needed: the rig
# already has flux-2-klein-base-9b-Q8_0.gguf, flux2-vae and Qwen3-8B for the text encoder.
set -euo pipefail
C=/mnt/ssd/ComfyUI
N="$C/custom_nodes/ComfyUI_Alpha_Anything"
A="$C/models/alphaanything/flux2_klein_base_9b_t2rgba"
BASE=https://huggingface.co/WLuLi/AlphaAnything/resolve/main/flux2_klein_base_9b_t2rgba

if [ -d "$N/.git" ]; then
  echo "have node pack: $N"
elif [ -e "$N" ]; then
  echo "WARNING: $N exists but is not a git checkout; move it aside and rerun" >&2
  exit 1
else
  echo "cloning ComfyUI_Alpha_Anything into $N ..."
  git clone --depth 1 https://github.com/supElement/ComfyUI_Alpha_Anything.git "$N"
fi

mkdir -p "$A"
for f in adapter_config.json pytorch_lora_weights.safetensors alpha_decoder.safetensors; do
  if [ -f "$A/$f" ]; then
    echo "have $(basename "$A")/$f ($(du -h "$A/$f" | cut -f1))"
  else
    echo "downloading $f (resumable) ..."
    curl -fL -C - -o "$A/$f.part" "$BASE/$f" && mv "$A/$f.part" "$A/$f" && echo "done $f"
  fi
done

echo "adapter: $A"
echo "now restart ComfyUI so it registers the new nodes, then: pa.py alpha <name> \"<prompt>\""
