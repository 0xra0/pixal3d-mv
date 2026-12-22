#!/usr/bin/env bash
# Motion2MixamoRig command-line pipeline for this rig.
# Pins the upstream source and installs it into a small venv that reuses the
# ComfyUI env's ROCm PyTorch (a fresh CUDA torch install is not wanted here).
# SMPL-X and Mixamo FBX are licensing-gated and must be supplied by the user.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_M2MR_ROOT:-"$here/dev/motion2mixamo"}
venv="$root/.venv"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=f05a718188026b06e7ee64b47bab077970444b19

if [[ ! -d "$root/.git" ]]; then
    mkdir -p "$root"
    git -C "$root" init -q
    git -C "$root" remote add origin https://github.com/MaxLiu22/Motion2MixamoRig.git
fi
if ! git -C "$root" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$root" fetch --depth 1 origin "$revision"
    git -C "$root" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$root" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected Motion2MixamoRig revision in $root; set PA_M2MR_ROOT to a fresh directory." >&2
    exit 1
fi

if [[ ! -x "$venv/bin/python" ]]; then
    echo "Creating $venv (reusing the ComfyUI env's ROCm torch) ..."
    "$python" -m venv --system-site-packages "$venv"
fi
VENV_PY="$venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel -q
# chumpy's legacy setup.py imports pip; PEP 517 isolation breaks it.
"$VENV_PY" -m pip install "numpy>=1.26" -q
"$VENV_PY" -m pip install --no-build-isolation "chumpy==0.70" -q
# The ROCm runner configures GVHMR's one-time backend initializer.
"$VENV_PY" -m pip install -e "$root" "gvhmr[preproc,rtmpose]==1.6.1" certifi -q

mkdir -p "$root/assets/body_models/smplx" "$root/assets/body_models/mano" \
         "$root/assets/mixamo" "$root/assets/video" "$root/assets/image" \
         "$root/weights" "$root/outputs"

echo
echo "Motion2MixamoRig ready: $root (CLI: $venv/bin/m2mr)"
echo "Required local assets (setup leaves these in place):"
echo "  $root/assets/body_models/smplx/SMPLX_NEUTRAL.npz  (https://smpl-x.is.tue.mpg.de/)"
echo "  $root/assets/mixamo/<Character>.fbx               (https://www.mixamo.com/, FBX Binary, T-pose)"
echo "Inference weights (~5 GB) are downloaded into $root/weights on the first run."
