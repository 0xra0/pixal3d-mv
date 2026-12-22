"""Generate garment particles and sewing patterns with GarmentParticles."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_GARMENTPARTICLES_ROOT", HERE / "dev/garmentparticles")).expanduser().resolve()
REPO = ROOT / "GarmentParticles"
DATA = ROOT / "data"
SOURCE = REPO / "src"
CONFIG = "sparselightningdit_xl_garment_particle_inference"


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py garmentparticles", allow_abbrev=False,
        description="GarmentParticles: text/unconditional -> 3D particles + sewing pattern.")
    parser.add_argument("name")
    parser.add_argument("--text", help="caption override (otherwise use the dataset caption)")
    parser.add_argument("--mode", choices=("text", "uncond"), default="text")
    parser.add_argument("--samples", type=int, default=1, help="number of samples (default 1)")
    parser.add_argument("--steps", type=int, default=100, help="ODE sampling steps (default 100)")
    parser.add_argument("--gcd-dir", type=Path, help="GarmentCodeData-v2 root (optional for text mode)")
    parser.add_argument("--backend", choices=("torch", "flash-attn"), default="torch",
                        help="attention backend (default torch; flash-attn is faster)")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="fp16",
                        help="autocast dtype (default fp16; bf16 can overflow on RDNA2)")
    parser.add_argument("--naive-attn", action="store_true",
                        help="use pure-PyTorch varlen attention (needed on gfx1030)")
    parser.add_argument("--tokens", type=int, help="point-cloud tokens per sample (smoke tests)")
    a = parser.parse_args(argv)
    if a.samples < 1 or a.steps < 1:
        parser.error("--samples and --steps must be positive")
    if a.gcd_dir is not None and not a.gcd_dir.is_dir():
        parser.error("--gcd-dir must be an existing directory")
    return a


def check_install():
    python = ROOT / ".venv/bin/python"
    required = [SOURCE / "inference/infer_twostage.py",
                SOURCE / "checkpoints/pgf_text/.metadata",
                SOURCE / "checkpoints/edge/.metadata",
                DATA / "short_captions_v2.json",
                DATA / "panel_edge_vecs",
                SOURCE / "assets/gp_local_split.txt"]
    if not python.is_file() or not all(p.exists() for p in required):
        raise RuntimeError("run ./setup_garmentparticles.sh first")
    return python


def overrides(args, work):
    gcd = args.gcd_dir or work / "gcdv2"
    gcd.mkdir(parents=True, exist_ok=True)
    text_drop = 1 if args.mode == "uncond" else 0
    return [
        f"hydra.run.dir={work / 'hydra'}", f"train.exp_name={args.name}",
        "eval.sample_per_batch=1", f"eval.n_samples={args.samples}",
        "eval.evaluate=False", f"sample.num_sampling_steps={args.steps}",
        "gpf_ckpt=null", f"dataset.garment_particle_dir={DATA}",
        f"dataset.garment_edge_dir={DATA / 'panel_edge_vecs'}",
        f"dataset.text_path={DATA / 'short_captions_v2.json'}",
        f"dataset.gcd_dir={gcd}", f"data.val_split={SOURCE / 'assets/gp_local_split.txt'}",
        *([f"dataset.n_points={args.tokens}"] if args.tokens else []),
        "dataset.front_only=True", "dataset.use_all_captions=True",
        "dataset.img_drop_prob=1", f"dataset.text_drop_prob={text_drop}",
        "model.use_qknorm=True", "edge_model.use_qknorm=True",
        f"model.backend={args.backend}", f"edge_model.backend={args.backend}",
        "edge_model_ckpt=checkpoints/edge",
        "model=sparse_lightningdit_v3_xl1_w_text_fsdp2",
        "pgf_weight_init=checkpoints/pgf_text",
        "--config-name", CONFIG,
    ]


def generate(args, work):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GarmentParticles requires a CUDA or ROCm GPU")
    env = dict(os.environ, TORCHDYNAMO_DISABLE="1", WANDB_MODE="disabled",
               PA_GP_AUTOCAST={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.dtype],
               PA_GP_ATTN_DTYPE="bfloat16" if args.dtype == "bf16" else "float16",
               PA_GP_NAIVE_ATTN="1" if args.naive_attn else "0")
    if args.text:
        env["PA_GP_PROMPT"] = args.text
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(SOURCE),
                                         os.environ.get("PYTHONPATH", "")])
    sys.path[:0] = [str(HERE), str(SOURCE)]
    old_env, old_argv, old_cwd = os.environ, sys.argv, Path.cwd()
    try:
        os.environ = env
        sys.argv = [str(SOURCE / "inference/infer_twostage.py"), *overrides(args, work)]
        os.chdir(SOURCE)  # Hydra config paths and asset defaults are source-relative
        runpy.run_path(str(SOURCE / "inference/infer_twostage.py"), run_name="__main__")
    finally:
        os.environ, sys.argv = old_env, old_argv
        os.chdir(old_cwd)


def collect(work):
    """Gather the generated particle clouds, patterns and previews."""
    samples = sorted(work.glob("hydra/samples_*/rank_*"))
    if not samples:
        raise RuntimeError("GarmentParticles produced no samples")
    latest = samples[-1]
    produced = sorted(p for p in latest.rglob("*") if p.is_file())
    clouds = sorted(latest.rglob("pcd_*.ply"))
    if not clouds:
        raise RuntimeError("GarmentParticles produced no particle clouds")
    return latest, produced, clouds


def publish(args, output, work):
    """Validate and copy the generated samples into a stable output folder."""
    import numpy as np
    import trimesh

    source, files, clouds = collect(work)
    folder = work / "result"
    folder.mkdir()
    for path in files:
        target = folder / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    points = []
    for cloud in clouds:
        pcd = trimesh.load(cloud, process=False)
        vertices = np.asarray(pcd.vertices)
        if not len(vertices) or not np.isfinite(vertices).all():
            raise RuntimeError(f"invalid particle cloud {cloud.name}: "
                               f"{type(pcd).__name__}, {len(vertices)} vertices, "
                               f"nonfinite={int((~np.isfinite(vertices)).sum())}")
        points.append(len(vertices))
    report = dict(name=args.name, mode=args.mode, text=args.text, samples=len(clouds),
                  steps=args.steps, particle_counts=points,
                  files=[str(p.relative_to(source)) for p in files])
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    folder.rename(output)
    print(f"GarmentParticles samples: {output}", flush=True)
    return output


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install()
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])
    sys.path.insert(0, str(HERE))
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_gp_", dir=output.parent))
    try:
        generate(args, work)
        publish(args, output, work)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    # CairoSVG needs a newer expat than Conda exposes; LD_PRELOAD only applies
    # at process start, so restart once with the marker set.
    if os.environ.get("PA_GP_PRELOAD") != "1":
        os.environ["PA_GP_PRELOAD"] = "1"
        preload = os.environ.get("LD_PRELOAD", "")
        os.environ["LD_PRELOAD"] = (preload + ":" if preload else "") + "/usr/lib/libexpat.so.1"
        os.execv(sys.executable, [sys.executable, "-u", __file__, *sys.argv[1:]])
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/GarmentParticles" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"GarmentParticles: {exc}") from exc
