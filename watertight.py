"""WTiVo reconstruction of separate scene geometries using the Linux HIP build."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import trimesh


# Input and final resolution, proxy point budget, component selection.
PRESETS = {
    "default": (512, 1_000_000, "keep_all"),
    "pixel": (1536, 12_000_000, "largest"),
    "pixel-2k": (2048, 25_000_000, "largest"),
}


def arguments(argv):
    parser = argparse.ArgumentParser(prog="pa.py watertight", allow_abbrev=False,
                                     description="Reconstruct geometry only. UVs, colors, materials and rigs are lost.")
    parser.add_argument("name")
    parser.add_argument("mesh", nargs="?", type=Path, help="default: newest raw GLB for name")
    parser.add_argument("--preset", choices=PRESETS, default="default",
                        help="512 by default, PixelArtistry 1536 or 2048 (high memory)")
    parser.add_argument("--resolution", type=int, help="override input and final resolution (256..8192)")
    parser.add_argument("--proxy-points", type=int, help="maximum points for the graph solver")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--components", choices=("keep_all", "auto", "largest"))
    args = parser.parse_args(argv)
    resolution, points, components = PRESETS[args.preset]
    if args.resolution is not None:
        resolution = args.resolution
    if args.proxy_points is not None:
        points = args.proxy_points
    if not 256 <= resolution <= 8192:
        parser.error("--resolution must be between 256 and 8192")
    if not 4 <= points <= 100_000_000:
        parser.error("--proxy-points must be between 4 and 100000000")
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args.name, args.mesh, dict(input_res=resolution, final_res=resolution, proxy_points=points,
                                      threads=args.threads, faithc_component_mode=args.components or components)


def reconstruct(source, target, process_arrays, options):
    if source.resolve() == target.resolve():
        raise ValueError("choose a different name to keep the source mesh intact")
    scene = trimesh.load_scene(source, process=False)
    if not scene.geometry:
        raise ValueError("no geometry in source")
    print("WTiVo rebuilds geometry only. UVs, colors, materials and rigs will be discarded.")
    for key, mesh in list(scene.geometry.items()):
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not len(mesh.faces):
            raise ValueError(f"{key} must be a triangle mesh")
        if not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
            raise ValueError(f"{key} has invalid coordinates or face indices")
        print(f"WTiVo {key} | {len(mesh.faces):,} input triangles")
        v, f, closed, bad_edges, elapsed = process_arrays(mesh.vertices, mesh.faces, **options)
        result = trimesh.Trimesh(v, f, process=False)
        if bad_edges or not closed or not result.is_volume:
            raise ValueError(f"{key} failed the watertight/volume audit ({bad_edges} bad edge groups)")
        print(f"WTiVo {key} | {len(f):,} closed triangles in {elapsed:.1f}s")
        result._cache.clear()
        scene.geometry[key] = result

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        staged = Path(work) / "mesh.glb"
        scene.export(staged)
        staged.replace(target)
    print(target)


def main():
    from pa import COMFY, newest_mesh

    name, source, options = arguments(sys.argv[1:])
    source = source or Path(newest_mesh(name))
    if not source.is_file():
        sys.exit(f"no such mesh: {source}")
    root = Path(os.environ.get("PA_WTIVO_ROOT", Path(__file__).resolve().parent / "dev/wtivo"))
    if not (root / "WTiVo/inprocess.py").is_file():
        sys.exit("missing WTiVo installation - run ./setup_wtivo.sh first")
    sys.path.insert(0, str(root / "WTiVo"))
    from inprocess import process_arrays

    target = Path(COMFY) / "output/3D" / f"{name}_watertight.glb"
    try:
        reconstruct(source, target, process_arrays, options)
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
