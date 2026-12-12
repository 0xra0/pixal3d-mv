#!/bin/bash
# One-time setup for `pa.py ideo`: Ideogram 4.6 GGUF text-to-image on the local ROCm ComfyUI.
# The rig already has the Qwen3-VL-8B text encoder (Q8_0 GGUF + mmproj) and flux2-vae; this
# downloads the Ideogram GGUF and teaches ComfyUI-GGUF the model's architecture identifier.
set -euo pipefail
M=/mnt/ssd/ComfyUI/models
GGUF_DIR="$M/diffusion_models"
LOADER=/mnt/ssd/ComfyUI/custom_nodes/ComfyUI-GGUF/loader.py
BASE=https://huggingface.co/realrebelai/Ideogram-4.6-Dev_GGUFs/resolve/main
QUANT=${IDEOGRAM_QUANT:-ideogram-4.6-dev-Q8_0.gguf}    # Q8_0 (11.7G) is the default for best quality; Q4_K_S ~7.6G, Q6_K ~9.6G

get() {  # url dest
  [ -f "$2" ] && { echo "have $(basename "$2")"; return; }
  echo "downloading $2 (resumable) ..."
  curl -fL -C - -o "$2.part" "$1" && mv "$2.part" "$2" && echo "done $(basename "$2")"
}

get "$BASE/$QUANT" "$GGUF_DIR/$QUANT"

# The published GGUFs declare general.architecture = "ideogram" (confirmed from the file header),
# while ComfyUI-GGUF's IMG_ARCH_LIST only had "ideogram4". Without this the Unet Loader rejects
# the model with "Unexpected architecture type in GGUF file: 'ideogram'". Add the identifier
# without disturbing any existing entry; rerunning is a no-op.
if grep -q '"ideogram"' "$LOADER"; then
  echo "GGUF loader already recognizes ideogram"
else
  cp "$LOADER" "$LOADER.before-ideogram"
  python3 - "$LOADER" <<'PY'
import sys
path = sys.argv[1]
s = open(path).read()
old = 'IMG_ARCH_LIST = {"flux",'
new = 'IMG_ARCH_LIST = {"ideogram", "ideogram4", "flux",'
if old not in s:
    sys.exit("could not find IMG_ARCH_LIST in loader.py - apply the addition manually")
open(path, 'w').write(s.replace(old, new, 1))
PY
  echo "patched $LOADER (backup: $LOADER.before-ideogram) - restart ComfyUI"
fi

for f in "diffusion_models/$QUANT" text_encoders/Qwen3-VL-8B-Instruct-Q8_0.gguf \
         text_encoders/Qwen3-VL-8B-Instruct-mmproj-F16.gguf vae/flux2-vae.safetensors; do
  [ -f "$M/$f" ] && echo "ok   $f" || echo "MISSING $f"
done
