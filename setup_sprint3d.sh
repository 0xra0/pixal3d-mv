#!/usr/bin/env bash
# Sprint3D students for the rig's existing Pixal3D-GGUF ROCm environment.
# Clones the pinned source commit and downloads the four LoRA adapters.
# pa.py sprint3d then runs inference in a standalone Comfy Python process.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_SPRINT3D_ROOT:-"$here/dev/sprint3d"}
repo="$root/sprint3d"
students="$root/students"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=1053b33b4564c7d28a9afe31b711ba660c210204

if [[ ! -d "$repo/.git" ]]; then
    mkdir -p "$repo"
    git -C "$repo" init -q
    git -C "$repo" remote add origin https://github.com/AlayaLab/sprint3d.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected Sprint3D $revision in $repo. Set PA_SPRINT3D_ROOT to a fresh directory." >&2
    exit 1
fi

# CPU surface reconstruction runs inside the same interpreter as generation.
"$python" -c 'from meshlib import mrmeshpy, mrmeshnumpy' 2>/dev/null ||
    "$python" -m pip install meshlib==3.1.2.192
mkdir -p "$students"
"$python" - "$students" <<'PY'
import hashlib, json, sys
import cv2
from scipy.spatial import cKDTree
from pathlib import Path
from huggingface_hub import hf_hub_download

dest = Path(sys.argv[1])
repo = "AlayaLab/sprint3d"
def download(name):
    return Path(hf_hub_download(repo, name, revision="69cb29c6949ef74507414ed03726fee3c6fd80b0", local_dir=dest))

manifest = json.loads(download("students.json").read_text())
for meta in manifest["students"].values():
    target = download(meta["file"])
    with target.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256")
    if digest.hexdigest() != meta["sha256"]:
        sys.exit(f"sha256 mismatch for {target}")
    print(f"verified {target.name}")
download("README.md")
PY
echo "Sprint3D ready: $repo + $students"
