#!/bin/bash
# Hi3D v1.0 (github.com/hi3d-official/Hi3Dv1.0) for pa.py hi3d: repo clone, weights, CUDA env.
# Idempotent: rerun it any time; every step prints have/done/ok/SKIP/FAIL and only redoes what is missing.
#
#   1. clone into $PA_HI3D_ROOT (default ../Hi3Dv1.0 beside this script, where pa.py hi3d looks by default)
#   2. download weights into $ROOT/models - no GPU needed, so this part works on any machine:
#        Hi3Dv1.0: the 8 files its loader validates, 7.7 GB
#        facebook/dinov2-large and openai/clip-vit-large-patch14: the conditioning encoders, which are not part of
#        the Hi3D weights (safetensors + configs only, 2.9 GB)
#   3. python 3.10 env with the verified stack from docs/installation.md:
#        torch 2.5.0+cu124 -> flash-attn 2.7.4.post1 --no-build-isolation -> pip -c docker/constraints.txt -e ".[inference]"
#
# Step 3 is NVIDIA-only: Hi3D needs compute capability 8.0+ and spconv-cu120/flash-attn have no ROCm build, so the
# RX 6800 can never run it. Without nvidia-smi the script SKIPs step 3: run it here for steps 1-2, then again on
# the CUDA machine. flash-attn takes a matching prebuilt wheel from GitHub when there is one and compiles otherwise
# (CUDA toolkit 12.0-12.5 with nvcc, a C compiler and the python3.10 headers). TORCH_CUDA_ARCH_LIST defaults to the
# local GPU so only that architecture is built; MAX_JOBS is yours to set.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${PA_HI3D_ROOT:-$(dirname "$HERE")/Hi3Dv1.0}

mkdir -p "$ROOT" || exit 1
avail=$(df -BG "$ROOT" 2>/dev/null | awk 'NR==2 {print substr($4, 1, length($4)-1); exit}')
if [ -n "$avail" ] && [ "$avail" -lt 20 ] 2>/dev/null; then
  echo "WARN  only ${avail} GB free under $ROOT: the weights are 10.7 GB and the env takes several more"
fi

if [ -d "$ROOT/.git" ]; then
  echo "have  repo $ROOT ($(git -C "$ROOT" log --oneline -1 2>/dev/null || echo unknown commit))"
else
  git clone --depth 1 -q https://github.com/hi3d-official/Hi3Dv1.0 "$ROOT" && echo "done  repo $ROOT" ||
    { echo "FAIL  repo clone"; exit 1; }
fi

DL_PY=""
for p in "$ROOT/.venv/bin/python" "${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}" python3; do
  "$p" -c "import huggingface_hub" >/dev/null 2>&1 && { DL_PY=$p; break; }
done
[ -n "$DL_PY" ] && echo "ok    download client: $DL_PY" || echo "FAIL  no python with huggingface_hub (set COMFY_PYTHON)"

download() {  # download <repo id> <dir under models/> "<files that must exist>" [snapshot allow patterns]
  local dest=$ROOT/models/$2 ok=1 f
  for f in $3; do [ -s "$dest/$f" ] || ok=0; done
  if [ "$ok" = 1 ]; then echo "have  models/$2"; return; fi
  [ -n "$DL_PY" ] || { echo "FAIL  models/$2"; return; }
  "$DL_PY" - "$1" "$dest" "${4:-$3}" <<'SNAPSHOT' && echo "done  models/$2" || echo "FAIL  models/$2"
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3].split())
SNAPSHOT
}
download hi3d-official/Hi3Dv1.0 Hi3Dv1.0 "model_index.json scheduler/scheduler_config.json vae/config.json \
  vae/model.safetensors transformer_512/config.json transformer_512/model.safetensors \
  transformer_1024/config.json transformer_1024/model.safetensors"   # sparc3d/pipelines/loader.py: _REQUIRED_FILES
download facebook/dinov2-large dinov2-large "config.json model.safetensors" "*.json *.safetensors *.txt"
download openai/clip-vit-large-patch14 clip-vit-large-patch14 "config.json model.safetensors" "*.json *.safetensors *.txt"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "SKIP  env: no NVIDIA driver here. Hi3D is CUDA-only - rerun this script on the NVIDIA machine"
else
  cd "$ROOT" || exit 1   # pip -e . installs from the repo root
  if [ -x .venv/bin/python ]; then
    echo "have  env .venv ($(./.venv/bin/python -V 2>&1))"
  elif command -v uv >/dev/null 2>&1; then
    uv venv --python 3.10 --seed -q .venv && echo "done  env .venv" || echo "FAIL  env venv"
  else
    echo "FAIL  env: no uv to provision python 3.10 (Hi3D needs >=3.10,<3.11)"
  fi
  if [ -x .venv/bin/pip ]; then
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    have() { .venv/bin/python -I -c "$1" >/dev/null 2>&1; }
    step() {  # step <label> <python statement that proves the step> <pip arguments>
      local label=$1 statement=$2
      shift 2
      if have "$statement"; then echo "have  $label"; else
        .venv/bin/pip install "$@" && echo "done  $label" || echo "FAIL  $label"
      fi
    }
    step "torch 2.5.0+cu124" \
      "import torch, torchvision; assert torch.__version__.startswith('2.5.0+cu124'), torch.__version__" \
      torch==2.5.0+cu124 torchvision==0.20.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
    if have "import flash_attn"; then
      echo "have  flash-attn"
    else
      # its setup.py imports torch, so it cannot build in pip's isolated environment; install it against this torch
      .venv/bin/pip install packaging ninja psutil &&
        TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(./.venv/bin/python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0))' 2>/dev/null)} \
        ./.venv/bin/pip install --no-build-isolation flash-attn==2.7.4.post1 &&
        echo "done  flash-attn" ||
        echo "FAIL  flash-attn (a source build needs nvcc from CUDA 12.0-12.5, gcc and the python3.10 headers)"
    fi
    step "sparc3d package" "import sparc3d" -c docker/constraints.txt -e ".[inference]"
  else
    echo "FAIL  env: no .venv/bin/pip"
  fi
fi

echo
echo "pa.py hi3d uses $ROOT/.venv/bin/python and $ROOT/models/Hi3Dv1.0 (PA_HI3D_PYTHON, PA_HI3D_MODEL override)."
