"""Run LATO.2 mesh-to-mesh generation standalone on the rig's ROCm GPU.

LATO.2 factorizes generation into V-Flow (vertex positions) and T-Flow
(connectivity). Upstream's CLI reads a directory of meshes and writes OBJ/PLY
files; this runner stages one mesh, invokes the pinned upstream script, and
publishes the generated mesh as a GLB plus its conditioning render preview.

Setup: ./setup_lato2.sh (pinned source, HIP spconv, checkpoints, DINOv2).
"""
from __future__ import annotations

import argparse
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "dev" / "lato2"
CKPT = SRC / "ckpt"
WEIGHTS = ("vflow.pt", "vvae.pt", "offset_head.pt", "tflow.pt", "tvae.pt", "voxel_encoder.pt")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def check_install(image: bool = False) -> None:
    if not (SRC / "scripts" / "e2e_inference.py").is_file():
        raise RuntimeError(f"missing LATO.2 source in {SRC} - run setup_lato2.sh first")
    missing = [name for name in WEIGHTS if not (CKPT / name).is_file()]
    if image:
        missing += [name for name in (
            "trellis/ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors",
            "trellis/ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
            "rembg/BiRefNet/model.safetensors",
        ) if not (CKPT / name).is_file()]
    if missing:
        raise RuntimeError(f"missing LATO.2 checkpoints: {', '.join(missing)} in {CKPT}")


def run(mesh, output, *, vert_num=2000, seed=42, vflow_steps=24, tflow_steps=50,
        render_azimuth=45.0, render_elevation=30.0, preview=True):
    """Generate one mesh; return the published GLB path."""
    mesh, output = Path(mesh), Path(output)
    if not mesh.is_file():
        raise RuntimeError(f"no such input: {mesh}")
    if output.exists():
        raise RuntimeError(f"refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    image = mesh.suffix.lower() in IMAGE_SUFFIXES
    check_install(image=image)

    work = Path(tempfile.mkdtemp(prefix=f".{output.stem}_lato2_", dir=output.parent))
    try:
        input_dir, out_dir = work / ("image" if image else "mesh"), work / "out"
        input_dir.mkdir()
        out_dir.mkdir()
        shutil.copy2(mesh, input_dir / mesh.name)

        # Upstream imports spconv at model construction; its HIP JIT needs the
        # include paths from this shim (see lato2_compat.py).
        from lato2_compat import install
        install()

        script = SRC / "scripts" / ("image_e2e_inference.py" if image else "e2e_inference.py")
        argv = [str(script),
                "--image_dir" if image else "--mesh_dir", str(input_dir),
                "--out_dir", str(out_dir),
                "--vert_num", str(vert_num), "--seed", str(seed),
                "--vflow_steps", str(vflow_steps), "--tflow_steps", str(tflow_steps),
                "--dino_hub_dir", str(CKPT / "dinov2")]
        if image:
            argv += ["--trellis_dir", str(CKPT / "trellis"),
                     "--rembg_dir", str(CKPT / "rembg")]
        else:
            argv += ["--render_azimuth", str(render_azimuth),
                     "--render_elevation", str(render_elevation),
                     "--num_workers", "0"]
        old_argv = sys.argv
        sys.argv = argv
        try:
            runpy.run_path(str(script), run_name="__main__")
        finally:
            sys.argv = old_argv

        name = mesh.stem
        predicted = out_dir / f"{name}_pred.obj"
        if not predicted.is_file():
            raise RuntimeError(f"LATO.2 produced no mesh ({name}_pred.obj missing)")
        generated = trimesh.load(predicted, force="mesh")
        if len(generated.vertices) < 3 or len(generated.faces) < 1:
            raise RuntimeError("LATO.2 produced a degenerate mesh")
        generated.export(output)
        render = out_dir / f"{name}_{'cond' if image else 'render'}.png"
        if preview and render.is_file():
            shutil.copy2(render, output.with_suffix(".png"))
        print("LATO.2 GLB:", output, flush=True)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="lato2_runner.py", allow_abbrev=False)
    p.add_argument("mesh", help="input mesh (.glb/.obj/.ply) or image (.png/.jpg/.webp)")
    p.add_argument("output", help="output .glb")
    p.add_argument("--vert-num", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vflow-steps", type=int, default=24)
    p.add_argument("--tflow-steps", type=int, default=50)
    p.add_argument("--azimuth", type=float, default=45.0)
    p.add_argument("--elevation", type=float, default=30.0)
    p.add_argument("--no-preview", action="store_true")
    a = p.parse_args(argv)
    run(a.mesh, a.output, vert_num=a.vert_num, seed=a.seed,
        vflow_steps=a.vflow_steps, tflow_steps=a.tflow_steps,
        render_azimuth=a.azimuth, render_elevation=a.elevation,
        preview=not a.no_preview)


if __name__ == "__main__":
    main()
