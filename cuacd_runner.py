"""Decompose a mesh into convex collision hulls with cuacd."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_CUACD_ROOT", HERE / "dev/cuacd")).expanduser().resolve()


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py cuacd", allow_abbrev=False,
        description="cuacd: mesh -> convex-decomposed GLB for physics and collision.")
    parser.add_argument("name")
    parser.add_argument("mesh", type=Path, help="input mesh (.glb/.obj/.ply/.stl)")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="concavity tolerance per part (default 0.05)")
    parser.add_argument("--preprocess", choices=("auto", "on", "off"), default="auto",
                        help="remesh to watertight manifold (default auto)")
    parser.add_argument("--preprocess-resolution", type=int, default=64,
                        help="remesh grid resolution, power of two >= 8 (default 64)")
    parser.add_argument("--device", type=int, default=-1,
                        help="GPU ordinal; -1 reuses an existing CUDA context (default -1)")
    parser.add_argument("--parts", action="store_true",
                        help="save cut fragments instead of their convex hulls")
    parser.add_argument("--no-merge-hulls", action="store_true",
                        help="disable the greedy hull-merge post-pass")
    parser.add_argument("--width", type=int, default=30, help="candidate cuts per level")
    parser.add_argument("--width2", type=int, default=5, help="cuts at deeper levels")
    parser.add_argument("--depth", type=int, default=2, help="full expansion depth")
    parser.add_argument("--quick-depth", type=int, default=0, help="cheap midpoint levels")
    parser.add_argument("--max-iters", type=int, default=100, help="maximum outer iterations")
    a = parser.parse_args(argv)
    if not 0 < a.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if a.preprocess_resolution < 8 or a.preprocess_resolution & (a.preprocess_resolution - 1):
        parser.error("--preprocess-resolution must be a power of two >= 8")
    if not a.mesh.is_file():
        parser.error("--mesh must be an existing file")
    a.mesh = a.mesh.resolve()
    return a


def _cuacd_installed(python):
    """Whether the venv can import cuacd (its extension needs libcuda at import)."""
    return subprocess.run([str(python), "-c", "import cuacd.cli"],
                          capture_output=True).returncode == 0


def check_install():
    python = ROOT / ".venv/bin/python"
    repo = ROOT / "cuacd-src"
    if not python.is_file() or not (repo / "README.md").is_file() or not any(
            (ROOT / ".venv/lib").glob("python*/site-packages/cuacd/__init__.py")):
        raise RuntimeError("run ./setup_cuacd.sh first")
    if not _cuacd_installed(python):
        raise RuntimeError("cuacd needs an NVIDIA driver (libcuda.so.1); run on an NVIDIA GPU host")
    return python


def command(args, out):
    """Build the upstream CLI command (python executable excluded)."""
    cmd = ["-m", "cuacd.cli", str(args.mesh), str(out),
           "--threshold", str(args.threshold),
           "--preprocess", args.preprocess,
           "--preprocess-resolution", str(args.preprocess_resolution),
           "--device", str(args.device),
           "--width", str(args.width), "--width2", str(args.width2),
           "--depth", str(args.depth), "--quick-depth", str(args.quick_depth),
           "--max-iters", str(args.max_iters)]
    if args.parts:
        cmd.append("--parts")
    if args.no_merge_hulls:
        cmd.append("--no-merge-hulls")
    return cmd


def generate(args, work, python=None):
    python = python or check_install()
    out = work / "out"
    out.mkdir(exist_ok=True)
    subprocess.run([str(python), *command(args, out)], cwd=ROOT / "cuacd-src", check=True)


def collect(work):
    """Validate the produced GLB and count its convex parts."""
    glbs = sorted((work / "out").rglob("*.glb"))
    if not glbs:
        raise RuntimeError("cuacd produced no GLB")
    best, parts = None, 0
    for glb in glbs:
        scene = trimesh.load(glb, force="scene", process=False)
        count = len(scene.geometry)
        if count > parts:
            best, parts = glb, count
    if parts < 2:
        raise RuntimeError("cuacd produced fewer than 2 convex parts")
    return best, parts


def publish(args, work):
    source, parts = collect(work)
    folder = work / "result"
    folder.mkdir()
    target = folder / f"{args.name}.glb"
    shutil.copy2(source, target)
    report = dict(name=args.name, mesh=str(args.mesh), threshold=args.threshold,
                  preprocess=args.preprocess, device=args.device, parts=args.parts,
                  merge_hulls=not args.no_merge_hulls, convex_parts=parts)
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"cuacd output: {target}", flush=True)
    return folder


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_cuacd_", dir=output.parent))
    try:
        generate(args, work, python)
        result = publish(args, work)
        result.rename(output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/CuACD" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"cuacd: {exc}") from exc
