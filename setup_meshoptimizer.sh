#!/bin/bash
# Pin zeux/meshoptimizer and build the gltfpack CLI from source.
# No GPU, model weights or Python venv are needed: gltfpack is a native binary.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$ROOT/dev/meshoptimizer"
PIN=67a14bf4845963b35b67f857234ab3baf62260d9

mkdir -p "$DEST"
if [ ! -d "$DEST/src/.git" ]; then
    echo "Fetching meshoptimizer (pinned $PIN) ..."
    rm -rf "$DEST/src.tmp"
    git clone --quiet https://github.com/zeux/meshoptimizer.git "$DEST/src.tmp"
    git -C "$DEST/src.tmp" checkout --quiet "$PIN"
    mv "$DEST/src.tmp" "$DEST/src"
else
    echo "meshoptimizer source already present at $DEST/src"
fi

actual="$(git -C "$DEST/src" rev-parse HEAD)"
if [ "$actual" != "$PIN" ]; then
    echo "ERROR: pinned $PIN but checkout is $actual" >&2
    exit 1
fi

echo "Building gltfpack ..."
BUILD="$DEST/build"
cmake -S "$DEST/src" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DMESHOPT_BUILD_GLTFPACK=ON \
    -DMESHOPT_BUILD_DEMO=OFF \
    -DMESHOPT_INSTALL=OFF >/dev/null
cmake --build "$BUILD" --target gltfpack -j"$(nproc)" >/dev/null
cp "$BUILD/gltfpack" "$DEST/gltfpack"
chmod +x "$DEST/gltfpack"

"$DEST/gltfpack" -h >/dev/null 2>&1 || true
echo "meshoptimizer ready: $DEST/gltfpack"
"$DEST/gltfpack" -h 2>&1 | head -3 || true
