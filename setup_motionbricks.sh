#!/bin/bash
# Pin NVlabs/motionbricks and apply the open AMD/ONNX support PR #4 locally.
# Upstream main requires NVIDIA TensorRT; PR #4 decouples TensorRT and adds
# ONNX Runtime (CPU on Linux, DirectML on Windows). The patch is stored in
# patches/motionbricks-amd-pr4.patch so setup is reproducible.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$ROOT/dev/motionbricks"
PIN=54fc563aeaaf819a753d72cc9fdc6713989cdd43
PR_SHA=52915ae6ad0c8d31c079c54ccec9ac07c3ec70cb
PATCH="$ROOT/patches/motionbricks-amd-pr4.patch"

if [ ! -f "$PATCH" ]; then
    echo "ERROR: missing $PATCH" >&2
    exit 1
fi

mkdir -p "$DEST"
if [ ! -d "$DEST/src/.git" ]; then
    echo "Fetching motionbricks source (pinned $PIN, ~2 GB with LFS) ..."
    rm -rf "$DEST/src.tmp"
    git clone --quiet https://github.com/NVlabs/motionbricks.git "$DEST/src.tmp"
    git -C "$DEST/src.tmp" checkout --quiet "$PIN"
    echo "Fetching LFS assets (ONNX models) ..."
    git -C "$DEST/src.tmp" lfs pull --quiet
    mv "$DEST/src.tmp" "$DEST/src"
else
    echo "motionbricks source already present at $DEST/src"
fi

actual="$(git -C "$DEST/src" rev-parse HEAD)"
if [ "$actual" != "$PIN" ]; then
    echo "ERROR: pinned $PIN but checkout is $actual" >&2
    exit 1
fi

# Apply PR #4 exactly once. A marker file records the applied PR head.
MARKER="$DEST/.pr4-applied"
if [ ! -f "$MARKER" ]; then
    echo "Applying AMD/ONNX support PR #4 ($PR_SHA) ..."
    if ! git -C "$DEST/src" apply --check "$PATCH"; then
        echo "ERROR: PR #4 patch does not apply cleanly to $PIN" >&2
        exit 1
    fi
    git -C "$DEST/src" apply "$PATCH"
    echo "$PR_SHA" > "$MARKER"
else
    echo "PR #4 already applied ($(cat "$MARKER"))"
fi

echo "Creating uv venv with ONNX Runtime (CPU) backend ..."
(cd "$DEST/src" && uv sync --quiet)
echo "motionbricks ready: $DEST/src (backend=cpu, ONNX Runtime)"
"$DEST/src/.venv/bin/python" -c "import onnxruntime, warp, numpy; print('onnxruntime', onnxruntime.__version__, 'warp', warp.__version__)"
