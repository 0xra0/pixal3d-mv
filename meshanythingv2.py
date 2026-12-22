"""Turn a dense mesh into an artist-style low-poly mesh with MeshAnythingV2."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_MESHANYTHINGV2_ROOT", HERE / "dev/meshanythingv2")).expanduser().resolve()
SOURCE_SUFFIXES = (".glb", ".obj", ".ply", ".stl")


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py meshanythingv2", allow_abbrev=False,
        description="MeshAnythingV2: dense mesh -> artist-created low-poly GLB.")
    parser.add_argument("name")
    parser.add_argument("mesh", type=Path, help="dense GLB, OBJ, PLY or STL mesh")
    parser.add_argument("--mc", action="store_true",
                        help="preprocess with Marching Cubes to match the training domain")
    parser.add_argument("--mc-level", type=int, default=7, choices=(7, 8),
                        help="Marching Cubes level: 7 = 128^3, 8 = 256^3 (default 7)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampling", action="store_true", help="sample tokens instead of greedy decoding")
    a = parser.parse_args(argv)
    if not a.mesh.is_file() or a.mesh.suffix.lower() not in SOURCE_SUFFIXES:
        parser.error("mesh must be an existing GLB, OBJ, PLY or STL file")
    if not 0 <= a.seed < 2**32:
        parser.error("seed must be in the range 0..4294967295")
    a.mesh = a.mesh.resolve()
    return a


def check_install(root=ROOT):
    python = root / ".venv/bin/python"
    if not python.is_file() or not (root / "MeshAnythingV2/main.py").is_file():
        raise RuntimeError("run ./setup_meshanythingv2.sh first")
    for name in ("config.json", "model.safetensors"):
        if not (root / "weights" / name).is_file():
            raise RuntimeError(f"missing weights/{name}, run ./setup_meshanythingv2.sh")
    return python


def stage_mesh(mesh, work):
    """Upstream reads a flat mesh and derives the output name from its stem."""
    import numpy as np
    import trimesh

    source = trimesh.load(mesh, force="mesh", process=False)
    if not isinstance(source, trimesh.Trimesh) or source.is_empty or not np.isfinite(source.vertices).all():
        raise ValueError("input must contain a finite triangle mesh")
    if not source.area > 0:
        raise ValueError("input has no surface area")
    path = work / "input.obj"
    source.export(path)
    return path


def generate(args, work, repo, weights):
    """Invoke the pinned upstream inference script on the staged mesh."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("MeshAnythingV2 requires a CUDA or ROCm GPU")
    env = dict(os.environ, HF_HUB_OFFLINE="1",
               PA_MESHANYTHINGV2_WEIGHTS=str(weights))
    old_env, old_argv, old_cwd = os.environ, sys.argv, Path.cwd()
    try:
        os.environ = env
        sys.argv = [str(repo / "main.py"), "--input_path", str(work / "input.obj"),
                    "--out_dir", str(work / "out"), "--input_type", "mesh",
                    "--batchsize_per_gpu", "1", "--seed", str(args.seed)]
        if args.mc:
            sys.argv += ["--mc", "--mc_level", str(args.mc_level)]
        if args.sampling:
            sys.argv += ["--sampling"]
        os.chdir(repo)  # upstream loads MeshAnything/miche/*.yaml relative to the repo root
        runpy.run_path(str(repo / "main.py"), run_name="__main__")
    finally:
        os.environ, sys.argv = old_env, old_argv
        os.chdir(old_cwd)


def collect(work):
    """Load the generated OBJ and check that it is usable geometry."""
    import numpy as np
    import trimesh

    candidates = sorted((work / "out").glob("**/*_gen.obj"))
    if not candidates:
        raise RuntimeError("MeshAnythingV2 produced no mesh")
    mesh = trimesh.load(candidates[-1], force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise RuntimeError("MeshAnythingV2 produced an empty mesh")
    if not np.isfinite(mesh.vertices).all() or not len(mesh.faces):
        raise RuntimeError("MeshAnythingV2 produced degenerate geometry")
    return mesh, candidates[-1]


def run(args, output, root=ROOT):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install(root)
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])
    repo, weights = root / "MeshAnythingV2", root / "weights"
    # The re-exec'd interpreter needs the pinned source on its import path.
    sys.path[:0] = [str(HERE), str(repo)]
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_ma2_", dir=output.parent))
    try:
        stage_mesh(args.mesh, work)
        (work / "out").mkdir()
        generate(args, work, repo, weights)
        mesh, generated = collect(work)
        folder = work / "result"
        folder.mkdir()
        mesh.export(folder / f"{args.name}.glb")
        shutil.copy2(generated, folder / f"{args.name}.obj")
        report = dict(name=args.name, source=str(args.mesh), mc=args.mc,
                      mc_level=args.mc_level, seed=args.seed, sampling=args.sampling,
                      generated_obj=generated.name, vertices=len(mesh.vertices),
                      faces=len(mesh.faces), bounds=mesh.bounds.tolist(),
                      glb=f"{args.name}.glb", obj=f"{args.name}.obj")
        (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        folder.rename(output)
        print(f"MeshAnythingV2 GLB: {output / (args.name + '.glb')}", flush=True)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    root = ROOT
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/MeshAnythingV2" / args.name
    run(args, output, root)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"MeshAnythingV2: {exc}") from exc
