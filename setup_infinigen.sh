#!/usr/bin/env bash
# Install Infinigen V2 for local procedural asset generation (CPU, no GPU needed).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_INFINIGEN_ROOT:-$here/dev/infinigen}")
repo="$root/Infinigen"
revision=3a33ea7191a9cece395eb572ee6136643b3c2a80

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required (curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2
    exit 1
fi
if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/princeton-vl/infinigen.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected revision in $repo. Set PA_INFINIGEN_ROOT to a fresh directory." >&2
    exit 1
fi

if [[ ! -x "$root/.venv/bin/python" ]]; then
    uv venv --python 3.11 "$root/.venv"
fi
python="$root/.venv/bin/python"
if [[ $("$python" -c 'import sys; print(sys.version_info[:2])') != "(3, 11)" ]]; then
    uv venv --clear --python 3.11 "$root/.venv"
fi
uv pip install --python "$python" -e "$repo"

# bpy's interpreter teardown can segfault after a successful import, so end
# deliberately with _exit(0).
"$python" - <<'PY'
import os
import bpy
import infinigen2
from procfunc.util.manifest import import_item
names = list(infinigen2.GENERATORS_MANIFEST['name'])
for name in ('export_obj', 'export_usd'):
    full = next((n for n in names if n.endswith('.' + name)), None)
    if full is None:
        raise SystemExit(f'missing generator {name}')
    import_item(full)
print('Infinigen imports OK,', len(names), 'generators, Blender', bpy.app.version_string)
os._exit(0)
PY
echo "Infinigen ready. Run pa.py infinigen --help for usage."
