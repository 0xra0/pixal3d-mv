"""Optimize a GLB with the pinned meshoptimizer/gltfpack CLI."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import trimesh

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_MESHOPT_ROOT", HERE / "dev/meshoptimizer")).expanduser().resolve()
BINARY = ROOT / "gltfpack"


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py meshopt", allow_abbrev=False,
        description="meshoptimizer: optimize a GLB (vertex cache/fetch + quantization).")
    parser.add_argument("name")
    parser.add_argument("mesh", type=Path, help="input GLB")
    parser.add_argument("--compress", action="store_true",
                        help="apply meshopt compression (-cc); needs a decoder downstream")
    parser.add_argument("--simplify", type=float, default=1.0,
                        help="triangle/point ratio 0..1 (default 1.0, no simplification)")
    parser.add_argument("--keep-nodes", action="store_true", help="keep named nodes (-kn)")
    parser.add_argument("--precision", type=int, default=16, choices=range(8, 17),
                        help="vertex position precision in bits (default 16)")
    parser.add_argument("--no-quantize", action="store_true",
                        help="disable quantization (-noq)")
    a = parser.parse_args(argv)
    if not 0 < a.simplify <= 1:
        parser.error("--simplify must be between 0 (exclusive) and 1")
    if not a.mesh.is_file():
        parser.error("--mesh must be an existing file")
    a.mesh = a.mesh.resolve()
    return a


def check_install():
    binary = ROOT / "gltfpack"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError("run ./setup_meshoptimizer.sh first")
    return binary


def command(args, mesh, out, binary=None):
    binary = binary or ROOT / "gltfpack"
    cmd = [str(binary), "-i", str(mesh), "-o", str(out)]
    if args.compress:
        cmd.append("-cc")
    if args.simplify < 1.0:
        cmd.extend(["-si", str(args.simplify)])
    if args.keep_nodes:
        cmd.append("-kn")
    if args.no_quantize:
        cmd.append("-noq")
    else:
        cmd.extend(["-vp", str(args.precision)])
    return cmd


def generate(args, mesh, out, binary=None):
    binary = binary or check_install()
    subprocess.run(command(args, mesh, out, binary), check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def collect(work):
    glbs = sorted((work).rglob("*.glb"))
    if not glbs:
        raise RuntimeError("gltfpack produced no GLB")
    glb = glbs[0]
    try:
        scene = trimesh.load(glb, force="scene", process=False)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"gltfpack produced an invalid GLB: {exc}") from exc
    if not scene.geometry:
        raise RuntimeError("gltfpack produced an empty GLB")
    return glb


def publish(args, work, mesh):
    source = collect(work)
    folder = work.parent / "result"
    folder.mkdir(exist_ok=True)
    target = folder / f"{args.name}.glb"
    shutil.copy2(source, target)
    report = dict(name=args.name, mesh=str(mesh), tool="meshoptimizer",
                  compress=args.compress, simplify=args.simplify,
                  keep_nodes=args.keep_nodes, precision=args.precision,
                  no_quantize=args.no_quantize)
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"meshoptimizer output: {target}", flush=True)
    return folder


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    binary = check_install()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_meshopt_", dir=output.parent))
    try:
        out = work / "out.glb"
        generate(args, args.mesh, out, binary)
        result = publish(args, work, args.mesh)
        result.rename(output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/MeshOptimizer" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"meshoptimizer: {exc}") from exc
