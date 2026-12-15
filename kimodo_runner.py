"""Run NVIDIA Kimodo text-to-motion on this rig's ROCm GPU.

Upstream is invoked as a subprocess from its own venv (its transformers 5.1.0
pin conflicts with the ComfyUI env). Outputs are written to a private staging
directory and only validated NPZ/BVH/CSV files are published to the run folder.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

DEFAULT_MODEL = "kimodo-soma-rp-v1.2"
STAGED_NAME = "motion"
# Superset of the Kimodo NPZ channels; SOMA=77 joints, G1=34, SMPL-X=22.
NPZ_CHANNELS = ("posed_joints", "global_rot_mats", "local_rot_mats", "foot_contacts",
                "smooth_root_pos", "root_positions", "global_root_heading")


def check_install(root):
    python = Path(root) / ".venv" / "bin" / "python"
    generate = Path(root) / "kimodo" / "scripts" / "generate.py"
    if not python.is_file() or not generate.is_file():
        raise RuntimeError("Kimodo is not set up - run setup_kimodo.sh first")
    return str(python)


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="pa.py kimodo", allow_abbrev=False,
                                     description="Generate motion from text or constraints with NVIDIA Kimodo.")
    parser.add_argument("name")
    parser.add_argument("motion", nargs="?", help="English prompt. Omit for constraints alone.")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"checkpoint short key or full name (default {DEFAULT_MODEL})")
    parser.add_argument("--duration", default="5.0",
                        help="seconds; space-separated values match period-separated prompts")
    parser.add_argument("--samples", type=int, default=1, help="motion variants, 1..4 (default 1)")
    parser.add_argument("--steps", type=int, default=100, help="diffusion steps, 1..1000 (default 100)")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: nondeterministic)")
    parser.add_argument("--constraints", help="Kimodo constraints JSON file")
    parser.add_argument("--rig", type=Path, help="bake SOMA motion onto a Mixamo humanoid GLB with Blender")
    parser.add_argument("--bvh", action="store_true", help="also export BVH (SOMA models only)")
    parser.add_argument("--bvh-standard-tpose", action="store_true",
                        help="BVH rest pose: standard T-pose instead of the BONES-SEED pose")
    parser.add_argument("--cpu-text", action="store_true",
                        help="force the text encoder onto CPU (the default already does this)")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="disable foot-skate cleanup and constraint optimization")
    args = parser.parse_args(argv)
    if args.motion is None:
        if not args.constraints:
            parser.error("provide a motion description or --constraints")
    else:
        args.motion = args.motion.strip()
        if not args.motion.strip(". "):
            parser.error("motion description must not be empty")
    if not 1 <= args.samples <= 4:
        parser.error("--samples must be between 1 and 4")
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be between 1 and 1000")
    if args.seed is not None and not 0 <= args.seed <= 0x7fffffff:
        parser.error("--seed must be between 0 and 2147483647")
    try:
        durations = [float(value) for value in args.duration.split()]
    except ValueError:
        parser.error("--duration must be seconds, optionally space-separated")
    if not durations or any(not 0.5 <= value <= 30 for value in durations):
        parser.error("each --duration must be between 0.5 and 30 seconds")
    args.duration = " ".join(args.duration.split())
    segments = [part for part in (args.motion or "").split(".") if part.strip()]
    if len(durations) > 1 and len(durations) != len(segments):
        parser.error("space-separated --duration values must match period-separated prompts")
    if args.constraints:
        try:
            constraints = json.loads(Path(args.constraints).read_text())
        except (OSError, ValueError) as error:
            parser.error(f"invalid constraints file: {error}")
        if not isinstance(constraints, list) or not constraints:
            parser.error("expected a nonempty Kimodo constraint list")
    if args.rig:
        args.bvh = args.bvh_standard_tpose = True
    if args.bvh and any(key in args.model.lower() for key in ("g1", "smplx")):
        parser.error("--bvh requires a SOMA model")
    if args.bvh_standard_tpose and not args.bvh:
        parser.error("--bvh-standard-tpose requires --bvh")
    return args


def command(args, staging, root):
    """Upstream CLI arguments. The output stem lives inside the staging directory."""
    cmd = [check_install(root), "-u", "-m", "kimodo.scripts.generate",
           *([args.motion] if args.motion else []),
           "--model", args.model, "--duration", args.duration,
           "--num_samples", str(args.samples), "--diffusion_steps", str(args.steps),
           "--output", str(staging / STAGED_NAME)]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if args.constraints:
        cmd += ["--constraints", str(Path(args.constraints).resolve())]
    if args.bvh:
        cmd.append("--bvh")
    if args.bvh_standard_tpose:
        cmd.append("--bvh_standard_tpose")
    if args.no_postprocess:
        cmd.append("--no-postprocess")
    return cmd


def run_env(args, root):
    """CPU text encoding by default: the 8B encoder does not fit with the diffusion model."""
    env = os.environ.copy()
    env.setdefault("TEXT_ENCODER_DEVICE", "cpu")
    if args.cpu_text:
        env["TEXT_ENCODER_DEVICE"] = "cpu"
    env.setdefault("LOCAL_CACHE", "true")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env["PYTHONPATH"] = str(Path(root).resolve())
    return env


def validate_npz(path):
    """Check the motion arrays saved by the upstream diffusion model."""
    with np.load(path, allow_pickle=False) as data:
        missing = set(NPZ_CHANNELS).difference(data.files)
        if missing:
            raise ValueError(f"{path.name} is missing Kimodo channels: {', '.join(sorted(missing))}")
        positions = data["posed_joints"]
        if positions.ndim != 3 or positions.shape[2] != 3 or min(positions.shape) < 1:
            raise ValueError(f"{path.name} has invalid posed_joints shape {positions.shape}")
        frames, joints = positions.shape[:2]
        for key in NPZ_CHANNELS:
            array = data[key]
            if not array.ndim or len(array) != frames or not np.isfinite(array).all():
                raise ValueError(f"{path.name} has inconsistent or non-finite {key}")
            if key.endswith("_rot_mats") and array.shape != (frames, joints, 3, 3):
                raise ValueError(f"{path.name} has invalid {key} shape {array.shape}")
    return frames, joints


def collect(staging, args):
    """Upstream saves single clips next to the stem, batches inside the stem."""
    single = args.samples == 1
    folder = staging if single else staging / STAGED_NAME
    suffixes = [""] if single else [f"_{i:02d}" for i in range(args.samples)]
    files = []
    dimensions = set()
    for suffix in suffixes:
        stem = STAGED_NAME + suffix
        npz = folder / (stem + ".npz")
        if not npz.is_file():
            raise RuntimeError(f"Kimodo produced no {npz.name}")
        frames, joints = validate_npz(npz)
        dimensions.add((frames, joints))
        files.append(npz.name)
        if args.bvh:
            bvh = folder / (stem + ".bvh")
            if not bvh.is_file() or not bvh.stat().st_size:
                raise RuntimeError(f"Kimodo produced no {bvh.name}")
            lines = bvh.read_text().splitlines()
            if (len(lines) < frames + 4 or lines[0] != "HIERARCHY" or
                    lines[-frames - 2] != f"Frames: {frames}" or not lines[-frames - 1].startswith("Frame Time:")):
                raise ValueError(f"Invalid BVH or mismatched frame count in {bvh.name}")
            files.append(bvh.name)
        if joints == 34:  # Unitree G1
            csv = folder / (stem + ".csv")
            qpos = np.loadtxt(csv, delimiter=",", ndmin=2)
            if len(qpos) != frames or not np.isfinite(qpos).all():
                raise ValueError(f"Invalid joint data in {csv.name}")
            files.append(csv.name)
        if joints == 22:  # SMPL-X
            amass = folder / ("motion_amass.npz" if single else f"amass{suffix}.npz")
            with np.load(amass, allow_pickle=False) as data:
                if "trans" not in data or len(data["trans"]) != frames:
                    raise ValueError(f"Invalid AMASS data in {amass.name}")
            files.append(amass.name)
    if len(dimensions) != 1:
        raise RuntimeError("Kimodo samples have different frame or joint counts")
    return folder, {"samples": args.samples, "frames": frames, "joints": joints, "files": files}


def run(args, root, out_dir):
    """Stage every export and publish the directory only after validation."""
    check_install(root)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise RuntimeError(f"refusing to overwrite: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kimodo_", dir=out_dir.parent) as tmp:
        staging = Path(tmp) / "staging"
        staging.mkdir()
        env = run_env(args, root)
        print(f"  Kimodo: {args.model}, {args.duration}s, {args.samples} sample(s)", flush=True)
        result = subprocess.run(command(args, staging, root), env=env)
        if result.returncode:
            raise RuntimeError("generation failed - see the log above")
        folder, report = collect(staging, args)
        report.update(model=args.model, prompt=args.motion, duration=args.duration,
                      steps=args.steps, seed=args.seed, constraints=args.constraints,
                      postprocess=not args.no_postprocess and report["joints"] != 34,
                      bvh_standard_tpose=args.bvh_standard_tpose,
                      text_encoder_device=env["TEXT_ENCODER_DEVICE"] if args.motion else None)
        (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        folder.rename(out_dir)
    print("  Motion:", out_dir)
    return out_dir


if __name__ == "__main__":
    args = arguments()
    root = os.environ.get("PA_KIMODO_ROOT", Path(__file__).resolve().parent / "dev/kimodo")
    comfy = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI"))
    out = comfy / "output/Kimodo" / args.name
    try:
        if args.rig:
            from retarget import check_rig, retarget
            check_rig(args.rig)
        run(args, root, out)
        if args.rig:
            for bvh in sorted(out.glob("motion*.bvh")):
                retarget(args.name + bvh.stem[len(STAGED_NAME):], args.rig, bvh, comfy)
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f"Kimodo: {error}") from error
