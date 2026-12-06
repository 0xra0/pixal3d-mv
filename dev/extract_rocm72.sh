#!/usr/bin/env bash
# Extract the bundled ROCm 7.2 userland from the official torch wheel into
# /opt/rocm-7.2.0/lib — the first RUNPATH entry of this torch build. This restores
# libhipblaslt.so.1 / libaotriton_v2 / friends that vanished when /opt/rocm was
# upgraded to 10.2 (torch 2.12.0+rocm7.2 was built against 7.2).
set -euo pipefail
WHL=/mnt/sata/projects/pixal3d-mv/dev/wheels/torch-2.12.0+rocm7.2-cp312-cp312-manylinux_2_28_x86_64.whl
EX=/mnt/sata/projects/pixal3d-mv/dev/wheels/extract
DST=/opt/rocm-7.2.0/lib

[ -e "$WHL" ] || { echo "wheel not downloaded yet: $WHL" >&2; exit 1; }

if [ ! -d "$EX/torch" ]; then
  mkdir -p "$EX"
  unzip -q -o "$WHL" 'torch/lib/*' 'torch/version.py' -d "$EX"
fi
mkdir -p "$DST"
# copy shared objects (not the torch .so symlinks — those stay in site-packages)
find "$EX/torch/lib" -maxdepth 1 -name "*.so*" -type f -exec cp -a {} "$DST/" \;
find "$EX/torch/lib" -maxdepth 1 -name "*.so*" -type l -exec cp -aP {} "$DST/" \; 2>/dev/null || true
ls "$DST" | wc -l
ls "$DST" | grep -E "hipblaslt|aotriton|amdhip64" || echo "NOTE: expected libs not found in wheel"
