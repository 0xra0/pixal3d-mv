#!/bin/bash
# Pin Khronos glTF-Validator and install its published npm validator into an
# isolated prefix. No Dart SDK is needed: the npm package is compiled to JS.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$ROOT/dev/gltfvalidator"
PIN=40a561dad1bfaee4f1adbcb3d0fb0718fdf6b200
NPM_VERSION=2.0.0-dev.3.10

mkdir -p "$DEST"
if [ ! -d "$DEST/src/.git" ]; then
    echo "Fetching glTF-Validator source (pinned $PIN) ..."
    rm -rf "$DEST/src.tmp"
    git clone --quiet https://github.com/KhronosGroup/glTF-Validator.git "$DEST/src.tmp"
    git -C "$DEST/src.tmp" checkout --quiet "$PIN"
    mv "$DEST/src.tmp" "$DEST/src"
else
    echo "glTF-Validator source already present at $DEST/src"
fi

actual="$(git -C "$DEST/src" rev-parse HEAD)"
if [ "$actual" != "$PIN" ]; then
    echo "ERROR: pinned $PIN but checkout is $actual" >&2
    exit 1
fi

echo "Installing gltf-validator npm package $NPM_VERSION ..."
PREFIX="$DEST/npm"
mkdir -p "$PREFIX"
npm install --prefix "$PREFIX" --no-audit --no-fund --silent "gltf-validator@$NPM_VERSION"

# The npm package ships a CommonJS module (index.js); Node itself is already
# on PATH on this host. We install a local copy of the node binary into a
# predictable location so the runner never depends on ambient PATH.
NODE_BIN="$(command -v node)"
mkdir -p "$DEST/node/bin"
cp "$NODE_BIN" "$DEST/node/bin/node"
chmod +x "$DEST/node/bin/node"

cat > "$DEST/validate.js" <<'JS'
// Thin stdin->stdout adapter around the npm glTF-Validator package.
// Reads {asset, uri, maxIssues, ignoredIssues} from stdin; writes the report JSON.
const fs = require('fs');
const path = require('path');
const validator = require(path.join(__dirname, 'npm', 'node_modules', 'gltf-validator'));

let payload = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => { payload += chunk; });
process.stdin.on('end', () => {
    try {
        const opts = JSON.parse(payload);
        const data = new Uint8Array(fs.readFileSync(opts.asset));
        validator.validateBytes(data, {
            uri: opts.uri,
            maxIssues: opts.maxIssues,
            ignoredIssues: opts.ignoredIssues,
            writeTimestamp: false,
        }).then((report) => {
            process.stdout.write(JSON.stringify(report));
        }, (error) => {
            process.stderr.write(String(error));
            process.exit(2);
        });
    } catch (e) {
        process.stderr.write(String(e));
        process.exit(2);
    }
});
JS

echo "glTF-Validator ready: $DEST/validate.js"
"$DEST/node/bin/node" -e "console.log('validator ' + require('$PREFIX/node_modules/gltf-validator').version())"
