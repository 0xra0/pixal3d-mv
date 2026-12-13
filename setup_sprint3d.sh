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

mkdir -p "$students"
"$python" - "$students" <<'PY'
import hashlib, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

dest = Path(sys.argv[1])
repo = "AlayaLab/sprint3d"
for name in ("students.json", "structure_student.safetensors", "coarse_shape_student.safetensors",
             "fine_shape_student.safetensors", "texture_student.safetensors", "README.md"):
    path = Path(hf_hub_download(repo, name, local_dir=dest, local_dir_use_symlinks=False))
    expected = None
    if name == "students.json":
        import json
        expected = json.loads(path.read_text())["students"]
    if expected:
        for key, meta in expected.items():
            target = dest / meta["file"]
            digest = hashlib.sha256()
            with target.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    digest.update(chunk)
            if digest.hexdigest() != meta["sha256"]:
                sys.exit(f"sha256 mismatch for {target}")
            print(f"verified {target.name}")
PY
echo "Sprint3D ready: $repo + $students"
