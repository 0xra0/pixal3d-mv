"""Generate procedural 3D assets from generators and a seed with Infinigen V2."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_INFINIGEN_ROOT", HERE / "dev/infinigen")).expanduser().resolve()
REPO = ROOT / "Infinigen"


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py infinigen", allow_abbrev=False,
        description="Infinigen: generator chain + seed -> procedural PBR-textured GLB.")
    parser.add_argument("name")
    parser.add_argument("generators", nargs="+",
                        help="generator chain, e.g. sofa_rand object_demo (export_obj is added if absent)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--threads", type=int, default=8, help="Blender CPU threads (default 8)")
    parser.add_argument("--keep-obj", action="store_true",
                        help="keep the baked OBJ, MTL and textures alongside the GLB")
    a = parser.parse_args(argv)
    if a.seed < 0 or a.threads < 1:
        parser.error("--seed must be non-negative and --threads positive")
    if any(not g.replace("_", "").isalnum() for g in a.generators):
        parser.error("generator names must be letters, digits or _")
    return a


def generators(args):
    """Always end the chain with a mesh exporter."""
    chain = list(args.generators)
    if not any(g.startswith("export_") for g in chain):
        chain.append("export_obj")
    return chain


def check_install():
    python = ROOT / ".venv/bin/python"
    required = [REPO / "src/infinigen2/generate.py", REPO / "src/infinigen2/manifest.json",
                HERE / "infinigen_export_glb.py"]
    if not python.is_file() or not all(p.is_file() for p in required):
        raise RuntimeError("run ./setup_infinigen.sh first")
    return python


def generate(args, work, python=None):
    """Run the pinned Infinigen CLI, then convert its baked OBJ to GLB."""
    python = python or check_install()
    chain = generators(args)
    env = dict(os.environ, OPENCV_IO_ENABLE_OPENEXR="1",
               PYTHONPATH=os.pathsep.join([str(HERE), str(REPO / "src"),
                                           os.environ.get("PYTHONPATH", "")]))
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(python), "-m", "infinigen2.generate", *chain,
                    "--output", str(raw), "--seed", str(args.seed),
                    "--cpu_threads", str(args.threads), "--quiet"],
                   cwd=REPO, env=env, check=True)
    obj = raw / "scene.obj"
    if not obj.is_file():
        raise RuntimeError("Infinigen produced no baked OBJ")
    glb = work / "scene.glb"
    subprocess.run([str(python), str(HERE / "infinigen_export_glb.py"), "--",
                    str(obj), str(glb)], cwd=REPO, env=env, check=True)
    if not glb.is_file():
        raise RuntimeError("Infinigen OBJ to GLB conversion produced no file")
    return glb


def collect(work):
    """Validate the converted GLB and describe its geometry."""
    import numpy as np
    import trimesh

    glb = work / "scene.glb"
    if not glb.is_file():
        raise RuntimeError("Infinigen produced no GLB")
    try:
        scene = trimesh.load(glb, force="scene", process=False)
    except Exception as exc:
        raise RuntimeError(f"Infinigen produced an unreadable GLB: {exc}") from exc
    parts = []
    for name, mesh in scene.geometry.items():
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not len(mesh.faces):
            continue
        if not np.isfinite(mesh.vertices).all():
            raise RuntimeError(f"Infinigen produced non-finite vertices in {name}")
        material = getattr(mesh.visual, "material", None)
        parts.append(dict(name=name, vertices=len(mesh.vertices), faces=len(mesh.faces),
                          textured=getattr(material, "baseColorTexture", None) is not None))
    if not parts:
        raise RuntimeError("Infinigen produced an empty GLB")
    return glb, parts


def publish(args, work):
    """Copy the generated asset into a stable output folder."""
    glb, parts = collect(work)
    raw = work / "raw"
    folder = work / "result"
    folder.mkdir()
    shutil.copy2(glb, folder / f"{args.name}.glb")
    if args.keep_obj:
        for path in raw.rglob("*"):
            if not path.is_file():
                continue
            target = folder / path.relative_to(raw)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    report = dict(name=args.name, generators=generators(args), seed=args.seed,
                  threads=args.threads, glb=f"{args.name}.glb", parts=parts,
                  vertices=sum(p["vertices"] for p in parts),
                  faces=sum(p["faces"] for p in parts),
                  metadata=(raw / "metadata.json").is_file())
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Infinigen GLB: {folder / (args.name + '.glb')}", flush=True)
    return folder


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_infinigen_", dir=output.parent))
    try:
        generate(args, work, python)
        result = publish(args, work)
        result.rename(output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/Infinigen" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Infinigen: {exc}") from exc
