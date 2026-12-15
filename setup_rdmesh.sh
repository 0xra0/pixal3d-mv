#!/usr/bin/env bash
# Install R-DMesh inference assets into the ComfyUI Python env.
# Use the ComfyUI torch stack and a separate Blender executable.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_RDMESH_ROOT:-"$here/dev/rdmesh"}
root=$(realpath -m "$root")
repo="$root/R-DMesh"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=467cb35a9f53f6d61a0b36a5aa4e171e4d40ad0f

if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/Tencent-Hunyuan/R-DMesh.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected R-DMesh $revision. Set PA_RDMESH_ROOT to a fresh directory." >&2
    exit 1
fi

command -v "${BLENDER_BIN:-blender}" >/dev/null || {
    echo "Install Blender or set BLENDER_BIN to its executable." >&2
    exit 1
}
"$python" -m pip install -q decord torchdiffeq easydict ftfy pygltflib

patch="$here/dev/patches/rdmesh-inference.patch"
if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi
cp "$here/rdmesh_shim_render.py" "$repo/utils/render.py"
cp "$here/rdmesh_shim_export.py" "$repo/utils/render_texture.py"
cp "$here/rdmesh_fps.py" "$repo/pytorch3d_stub.py"

cd "$here"
"$python" - "$root" <<'PYTHON'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from rdmesh import missing_checkpoints

for repo, folder, name in missing_checkpoints(Path(sys.argv[1])):
    print(f"Downloading {repo}/{name}", flush=True)
    hf_hub_download(repo, name, local_dir=folder)
PYTHON

cd "$repo"
"$python" -c "import sys; sys.path.insert(0, '.'); import test_drive, Wan2_2.wan; print('R-DMesh imports OK')"
echo "R-DMesh ready at $repo (revision $revision). Run: $here/pa.py rdmesh <name> <mesh> <video>"
