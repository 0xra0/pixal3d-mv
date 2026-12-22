"""Generate layout-guided indoor scenes with SpatialGen."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_SPATIALGEN_ROOT", HERE / "dev/spatialgen")).expanduser().resolve()
REPO = ROOT / "SpatialGen"
CKPTS = ROOT / "spatialgen_ckpts"
DATA = ROOT / "SpatialGen-Testset"
CONFIG = "configs/test_spatialgen_sd21.yaml"


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py spatialgen", allow_abbrev=False,
        description="SpatialGen: 3D layout + image/text -> multi-view scene and point clouds.")
    parser.add_argument("name")
    parser.add_argument("--scene", default="scene_00000", help="scene id in the test set")
    parser.add_argument("--scene-dir", type=Path, help="override the staged scene directory")
    parser.add_argument("--mode", choices=("i2s", "t2s"), default="i2s",
                        help="image-to-scene (default) or text-to-scene via FLUX controlnet")
    parser.add_argument("--prompt", help="style prompt for --mode t2s")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--steps", type=int, default=20, help="diffusion steps")
    parser.add_argument("--views", type=int, default=16, help="number of output views")
    parser.add_argument("--guidance", type=float, default=3.5, help="classifier-free guidance scale")
    a = parser.parse_args(argv)
    if a.steps < 1 or a.views < 1 or a.guidance <= 0:
        parser.error("--steps and --views must be positive and --guidance positive")
    if a.mode == "t2s" and not a.prompt:
        parser.error("--prompt is required for --mode t2s")
    return a


def scene_dir(args):
    return (args.scene_dir or DATA / args.scene).resolve()


def check_install():
    python = ROOT / ".venv/bin/python"
    required = [REPO / "src/inference_sd.py", REPO / CONFIG,
                CKPTS / "unet/diffusion_pytorch_model.safetensors",
                CKPTS / "scm_vae/diffusion_pytorch_model.safetensors",
                DATA / "scene_00000/cameras.json"]
    if not python.is_file() or not all(p.is_file() for p in required):
        raise RuntimeError("run ./setup_spatialgen.sh first")
    return python


def command(args, work):
    """Build the pinned upstream inference command (python executable excluded)."""
    scene = scene_dir(args)
    cmd = ["src/inference_sd.py", "--config_file", CONFIG,
           "--tag", args.name, "--allow_tf32", "--seed", str(args.seed),
           "--infer_tag", f"{args.name}_{args.mode}", "--guidance_scale", str(args.guidance),
           "--scene_id", args.scene, "--output_dir", str(work / "out"),
           "--num_inference_steps", str(args.steps),
           f"opt.pretrained_model_name_or_path={CKPTS}",
           f"opt.test_data_dir={scene_dir(args).parent}",
           f"opt.test_split_file={work / 'split.txt'}",
           "opt.input_res=512", "opt.num_input_views=1", f"opt.num_views={args.views}",
           "opt.prediction_type=v_prediction", "opt.use_layout_prior=true",
           "opt.use_scene_coord_map=true", "opt.use_metric_depth=false",
           "opt.input_concat_binary_mask=true", "opt.input_concat_warpped_image=true",
           "opt.spatiallm_data_dir=./none", "opt.structured3d_data_dir=./none",
           "opt.trajectory_sampler_type=spiral"]
    if args.mode == "t2s":
        cmd += ["--use_controlnet", "--style_prompt", args.prompt]
    return cmd


def generate(args, work, python=None):
    python = python or check_install()
    if not scene_dir(args).is_dir():
        raise RuntimeError(f"scene directory not found: {scene_dir(args)}")
    (work / "split.txt").write_text(scene_dir(args).name + "\n")
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1",
               PYTHONPATH=os.pathsep.join([str(REPO), str(HERE),
                                           os.environ.get("PYTHONPATH", "")]))
    subprocess.run([str(python), *command(args, work)], cwd=REPO, env=env, check=True)


def collect(work):
    """Find and validate the generated per-room outputs."""
    import numpy as np
    import trimesh

    rooms = sorted(p for p in (work / "out").rglob("val/*")
                   if p.is_dir() and (p / "inference_results.npz").is_file())
    if not rooms:
        raise RuntimeError("SpatialGen produced no room outputs")
    clouds = []
    for room in rooms:
        for cloud in sorted(room.rglob("*.ply")):
            try:
                pcd = trimesh.load(cloud, process=False)
            except Exception as exc:
                raise RuntimeError(f"invalid generated point cloud {cloud.name} ({exc})") from exc
            vertices = np.asarray(pcd.vertices)
            if not len(vertices) or not np.isfinite(vertices).all():
                raise RuntimeError(f"invalid generated point cloud {cloud.name}")
            clouds.append((cloud, len(vertices)))
    if not clouds:
        raise RuntimeError("SpatialGen produced no point clouds")
    return rooms, clouds


def publish(args, work):
    """Copy generated rooms into a stable output folder."""
    rooms, clouds = collect(work)
    source = work / "out"
    folder = work / "result"
    folder.mkdir()
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        target = folder / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    report = dict(name=args.name, mode=args.mode, scene=args.scene, seed=args.seed,
                  steps=args.steps, views=args.views, guidance=args.guidance,
                  prompt=args.prompt if args.mode == "t2s" else None,
                  rooms=[str(r.relative_to(source)) for r in rooms],
                  clouds=[{"file": str(p.relative_to(source)), "points": n} for p, n in clouds])
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"SpatialGen outputs: {folder}", flush=True)
    return folder


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_sg_", dir=output.parent))
    try:
        generate(args, work, python)
        result = publish(args, work)
        result.rename(output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/SpatialGen" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"SpatialGen: {exc}") from exc
