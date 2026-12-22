#!/usr/bin/env bash
# Install inference assets only. Keep the existing ComfyUI PyTorch/ROCm build.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_FLOODDIFFUSION2_ROOT:-"$here/dev/flooddiffusion2"}
repo="$root/FloodDiffusion2"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=12c38faa67d25ffb49722f064d9a49950a27b87d

if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/AlayaLab/FloodDiffusion2.git
fi
cd "$repo"
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    git fetch --depth 1 origin "$revision"
    git checkout --detach FETCH_HEAD
fi
if [[ $(git rev-parse HEAD) != "$revision" ]]; then
    echo "Expected FloodDiffusion2 $revision. Set PA_FLOODDIFFUSION2_ROOT to a fresh directory." >&2
    exit 1
fi

"$python" - <<'PY'
import cv2, diffusers, ftfy, huggingface_hub, numpy, omegaconf, scipy, sentencepiece, torch, transformers
from pathlib import Path
import json
import setup_project as setup

manifest = json.loads(Path("assets_manifest.json").read_text())
manifest["models"] = [next(m for m in manifest["models"] if m["name"] == "humanml3d_fk_60k")]
deps = manifest["dependencies"]
deps["files"] = [f for f in deps["files"] if f["path"].startswith("deps/t5_")]
setup.download_weights(manifest, Path.cwd())
setup.download_dependencies(deps, Path.cwd())
print("FloodDiffusion2 HumanML3D and UMT5 are ready.")
PY
