#!/usr/bin/env bash
# Kimodo text-to-motion command-line pipeline for this rig.
# Pins the upstream source and installs it in a venv that reuses the ComfyUI
# env's ROCm PyTorch. Kimodo pins transformers==5.1.0, which conflicts with the
# 4.x build in the ComfyUI env, so the two must not share a site-packages.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_KIMODO_ROOT:-"$here/dev/kimodo"}
venv="$root/.venv"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954

if [[ ! -d "$root/.git" ]]; then
    mkdir -p "$root"
    git -C "$root" init -q
    git -C "$root" remote add origin https://github.com/nv-tlabs/kimodo.git
fi
if ! git -C "$root" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$root" fetch --depth 1 origin "$revision"
    git -C "$root" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$root" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected Kimodo revision in $root; set PA_KIMODO_ROOT to a fresh directory." >&2
    exit 1
fi

patch="$here/dev/patches/kimodo-constraints.patch"
if ! git -C "$root" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$root" apply --unidiff-zero "$patch"
fi

if [[ ! -x "$venv/bin/python" ]]; then
    echo "Creating $venv (reusing the ComfyUI env's ROCm torch) ..."
    "$python" -m venv --system-site-packages "$venv"
fi
VENV_PY="$venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel -q
# SKIP_MOTION_CORRECTION_IN_SETUP: build the C++ IK/foot-skate corrector separately
# so a pybind11/Eigen fetch failure cannot leave a half-installed Kimodo package.
SKIP_MOTION_CORRECTION_IN_SETUP=1 "$VENV_PY" -m pip install -e "$root" -q
# This revision defines FORCE_INLINE for GCC and MSVC only.
CC=gcc CXX=g++ "$VENV_PY" -m pip install -e "$root/MotionCorrection" -q

# Exercise the real entry point and C++ bindings before checking optional text access.
"$VENV_PY" -m kimodo.scripts.generate --help >/dev/null
"$VENV_PY" - <<'CHECK'
import os
import motion_correction
import torch
from huggingface_hub import get_hf_file_metadata, hf_hub_url, try_to_load_from_cache

print("Kimodo compute device:", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
model = "meta-llama/Meta-Llama-3-8B-Instruct"
if os.getenv("TEXT_ENCODER_MODE") == "api":
    print("Using the configured text encoder API.")
elif not isinstance(try_to_load_from_cache(model, "config.json"), str):
    try:
        get_hf_file_metadata(hf_hub_url(model, "config.json"))
    except Exception as error:
        print(f"Local text encoder access unconfirmed ({type(error).__name__}).")
        print(f"For text prompts, request access at https://huggingface.co/{model} and run hf auth login,")
        print("or configure TEXT_ENCODER_MODE=api and TEXT_ENCODER_URL. Constraints alone work without Llama.")
CHECK
echo "Kimodo ready: $root. Motion weights download on first use."
