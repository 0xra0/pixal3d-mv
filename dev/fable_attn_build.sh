#!/usr/bin/env bash
# Build fable_attn (flash-attention-rdna2) on Linux/ROCm and install it into the
# ComfyUI conda env together with the flash_attn compat distribution.
# Stage 1 (build) needs a working torch; stage 2 (install) is pure file staging.
set -euo pipefail

REPO=/mnt/sata/projects/pixal3d-mv/dev/flash-attention-rdna2
PY=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
SP=/mnt/ssd/conda-envs/ComfyUI/lib/python3.12/site-packages
STAMP=$(date +%Y%m%d-%H%M%S)

case "${1:-build}" in
build)
  cd "$REPO/package"
  export PYTORCH_ROCM_ARCH=gfx1030
  export PATH=/opt/rocm/bin:$PATH
  "$PY" setup_linux.py build_ext --inplace
  ls -la fable_attn/_C*.so
  ;;
install)
  cd "$REPO/package"
  mkdir -p "$SP/.replaced-$STAMP"
  # archive anything we are about to replace (upstream flash_attn dist was broken here)
  for d in fable_attn flash_attn flash_attn_interface.py; do
    if [ -e "$SP/$d" ]; then mv "$SP/$d" "$SP/.replaced-$STAMP/"; fi
  done
  for d in flash_attn-2.8.3.post1.dist-info; do
    if [ -e "$SP/$d" ]; then mv "$SP/$d" "$SP/.replaced-$STAMP/"; fi
  done
  cp -r fable_attn "$SP/fable_attn"
  # engine dist-info (importlib.metadata.version("fable_attn"))
  mkdir -p "$SP/fable_attn-0.2.0.dist-info"
  printf 'Metadata-Version: 2.1\nName: fable_attn\nVersion: 0.2.0\nRequires-Dist: torch\n' \
    > "$SP/fable_attn-0.2.0.dist-info/METADATA"
  printf 'fable_attn\nfable_attn-0.2.0.dist-info\n' > "$SP/fable_attn-0.2.0.dist-info/RECORD"
  # compat distribution: upstream package name flash_attn, engine fable_attn
  cp -r "$REPO/compat/flash_attn" "$SP/flash_attn"
  cp "$REPO/compat/flash_attn_interface.py" "$SP/flash_attn_interface.py"
  mkdir -p "$SP/flash_attn-2.8.3+fable.0.2.0.dist-info"
  printf 'Metadata-Version: 2.1\nName: flash_attn\nVersion: 2.8.3+fable.0.2.0\nRequires-Dist: fable_attn\n' \
    > "$SP/flash_attn-2.8.3+fable.0.2.0.dist-info/METADATA"
  printf 'flash_attn\nflash_attn_interface.py\nflash_attn-2.8.3+fable.0.2.0.dist-info\n' \
    > "$SP/flash_attn-2.8.3+fable.0.2.0.dist-info/RECORD"
  echo "installed: $SP/fable_attn (0.2.0) + $SP/flash_attn (2.8.3+fable.0.2.0)"
  echo "previous copies archived in $SP/.replaced-$STAMP/"
  ;;
*)
  echo "usage: $0 build|install" >&2; exit 2;;
esac
