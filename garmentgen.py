"""Generate a 3D garment from text and/or an image with Qualcomm SwiftTailor."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_GARMENTGEN_ROOT", HERE / "dev/garmentgen")).expanduser().resolve()
REPO = ROOT / "garment-gen"
GC = ROOT / "GarmentCode"


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py garmentgen", allow_abbrev=False,
        description="SwiftTailor: text and/or image -> sewing pattern -> 3D garment GLB.")
    parser.add_argument("name")
    parser.add_argument("--image", type=Path, help="front-view garment image")
    parser.add_argument("--text", help="garment description")
    parser.add_argument("--prompt", dest="text", help="alias for --text")
    parser.add_argument("--resolution", type=float, help="boxmesh resolution; larger is coarser/faster")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    a = parser.parse_args(argv)
    if a.image is None and not a.text:
        parser.error("provide --image and/or --text")
    if a.image is not None:
        if not a.image.is_file():
            parser.error("--image must be an existing file")
        a.image = a.image.resolve()
    if a.resolution is not None and not 0 < a.resolution < 100:
        parser.error("--resolution must be positive and below 100")
    return a


def check_install():
    python = ROOT / ".venv/bin/python"
    if not python.is_file() or not (REPO / "scripts/run_e2e.py").is_file():
        raise RuntimeError("run ./setup_garmentgen.sh first")
    for name in ("weights/patternmaker/model.safetensors", "weights/patternmaker/config.json",
                 "weights/garmentsewer/dpt.pt", "cache/InternVL3-2B-Instruct/tokenizer_config.json"):
        if not (REPO / name).is_file():
            raise RuntimeError(f"missing {name}, run ./setup_garmentgen.sh")
    return python


def generate(args, work):
    """Invoke the pinned upstream end-to-end script with staged inputs."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SwiftTailor requires a CUDA or ROCm GPU")
    overrides = [f"output_dir={work / 'e2e'}", f"hydra.run.dir={work / 'hydra'}",
                 f"precision={args.precision}"]
    if args.image is not None:
        overrides.append(f"input_image={work / args.image.name}")
    if args.text:
        overrides.append(f"input_text={args.text}")
    if args.resolution is not None:
        overrides.append(f"resolution={args.resolution}")
    preload = os.environ.get("LD_PRELOAD", "")
    env = dict(os.environ, SWIFTTAILOR_ROOT=str(REPO), HF_HUB_OFFLINE="1",
               LD_PRELOAD=(preload + ":" if preload else "") + "/usr/lib/libexpat.so.1",
               PYTHONPATH=os.pathsep.join([str(HERE), str(REPO / "src"), str(GC)]))
    old_env, old_argv, old_cwd = os.environ, sys.argv, Path.cwd()
    try:
        os.environ = env
        sys.argv = [str(REPO / "scripts/run_e2e.py"), *overrides]
        os.chdir(REPO)  # GLOBAL_CONFIG and several defaults are repo-relative
        runpy.run_path(str(REPO / "scripts/run_e2e.py"), run_name="__main__")
    finally:
        os.environ, sys.argv = old_env, old_argv
        os.chdir(old_cwd)


def collect(work):
    """Load the first generated garment mesh and check that it is usable."""
    import numpy as np
    import trimesh

    candidates = sorted((work / "e2e/mesh").glob("*.obj"))
    if not candidates:
        raise RuntimeError("SwiftTailor produced no garment mesh")
    mesh = trimesh.load(candidates[0], force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not len(mesh.faces):
        raise RuntimeError("SwiftTailor produced an empty garment mesh")
    if not np.isfinite(mesh.vertices).all():
        raise RuntimeError("SwiftTailor produced non-finite vertices")
    return mesh, candidates[0], [p.relative_to(work) for p in (work / "e2e/patternmaker").rglob("*_specification.json")]


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install()
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])
    sys.path[:0] = [str(HERE), str(REPO / "src"), str(GC)]
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_garment_", dir=output.parent))
    try:
        if args.image is not None:
            shutil.copy2(args.image, work / args.image.name)
        generate(args, work)
        mesh, generated, specs = collect(work)
        folder = work / "result"
        folder.mkdir()
        mesh.export(folder / f"{args.name}.glb")
        shutil.copy2(generated, folder / f"{args.name}.obj")
        if specs:
            for spec in specs:
                target = folder / spec
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(work / spec, target)
        report = dict(name=args.name, image=str(args.image) if args.image else None,
                      text=args.text, precision=args.precision, resolution=args.resolution,
                      generated_obj=generated.name, patterns=[str(s) for s in specs],
                      vertices=len(mesh.vertices), faces=len(mesh.faces),
                      bounds=mesh.bounds.tolist(), glb=f"{args.name}.glb", obj=f"{args.name}.obj")
        (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        folder.rename(output)
        print(f"SwiftTailor GLB: {output / (args.name + '.glb')}", flush=True)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    # CairoSVG needs a newer expat than Conda exposes globally. LD_PRELOAD only
    # applies at process start, so restart once with the marker set.
    if os.environ.get("PA_GARMENTGEN_PRELOAD") != "1":
        os.environ["PA_GARMENTGEN_PRELOAD"] = "1"
        preload = os.environ.get("LD_PRELOAD", "")
        os.environ["LD_PRELOAD"] = (preload + ":" if preload else "") + "/usr/lib/libexpat.so.1"
        os.execv(sys.executable, [sys.executable, "-u", __file__, *sys.argv[1:]])
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/GarmentGen" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"garment-gen: {exc}") from exc
