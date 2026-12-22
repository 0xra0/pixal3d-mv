#!/usr/bin/env bash
# Use the existing ComfyUI Pixal3D environment, including its ROCm extensions.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_WORLDSCULPT_ROOT:-"$here/dev/worldsculpt"}
repo="$root/WorldSculpt"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=fac6b83282368063a34e648a07c6cff169e05152
patch="$here/dev/patches/worldsculpt-geometry.patch"
demo=0
prepare=0
for arg in "$@"; do
    case "$arg" in
        --demo) demo=1 ;;
        --prepare-only) prepare=1 ;;
        *) echo "Usage: $0 [--demo] [--prepare-only]" >&2; exit 2 ;;
    esac
done

if [[ ! -d "$repo/.git" ]]; then
    mkdir -p "$repo"
    git -C "$repo" init -q
    git -C "$repo" remote add origin https://github.com/AlayaLab/WorldSculpt.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected WorldSculpt $revision. Set PA_WORLDSCULPT_ROOT to a fresh directory." >&2
    exit 1
fi
if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi

PYTHONPATH="$here:$repo${PYTHONPATH:+:$PYTHONPATH}" ATTN_BACKEND=flash_attn "$python" - "$root" "$demo" "$prepare" <<'PY'
from pathlib import Path
import sys
import tarfile

import cv2, numpy, PIL, tqdm
from worldsculpt import BASE_MODELS, checkpoint_args

root = Path(sys.argv[1]).resolve()
repo = root / "WorldSculpt"
if int(sys.argv[2]):
    from huggingface_hub import hf_hub_download
    archive = hf_hub_download("AlayaLab/WorldSculpt_data", "Marble/Marble.tar.gz", repo_type="dataset",
                              revision="b92964d5782d83fe47963eec82434816d3befbb4", local_dir=root / "input")
    with tarfile.open(archive) as data:
        data.extractall(Path(archive).parent, filter="data")
    print("Demo scenes:", Path(archive).parent)
if not int(sys.argv[3]):
    import reconstruct_batch, inference, mv_inference_common
    import cumesh, flex_gemm, natten, peft, torch
    from flash_attn import flash_attn_qkvpacked_func, flash_attn_varlen_qkvpacked_func
    from huggingface_hub import snapshot_download
    folder = repo / "pretrained"
    snapshot_download("AlayaLab/WorldSculpt", revision="8cb81056d803c61371dd84ef18a14142a738610e",
                      local_dir=folder, max_workers=3)
    snapshot_download("TencentARC/Pixal3D", revision="b0cb2e1b794cab9aa0ac38a95d794a4d9337437f",
                      allow_patterns=["pipeline.json", *(f"ckpts/{m}.*" for m in BASE_MODELS)],
                      local_dir=folder / "Pixal3D", max_workers=3)
    checkpoint_args(repo)
print("WorldSculpt ready:", repo)
PY
