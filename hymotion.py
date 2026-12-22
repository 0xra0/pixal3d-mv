"""Text-to-motion through the installed ComfyUI-HY-Motion1 nodes.

The upstream Tencent reference ships a CLI, but this rig runs the community
ComfyUI wrapper (already installed with GGUF weights), so the runner submits an
API workflow and collects NPZ/FBX/GLB from a private staging directory.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np

WORKFLOW = "hymotion.json"
PREFIX = "motion"
STAGE = "hymotion"


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="pa.py hymotion", allow_abbrev=False,
                                     description="Generate humanoid motion from text. Humanoid only; no animals, props or cameras.")
    parser.add_argument("name")
    parser.add_argument("motion", help="short English action description")
    parser.add_argument("--rig", help="Mixamo-rigged GLB to animate; without it the FBX uses the wooden boy")
    parser.add_argument("--model", choices=("lite", "standard"), default="lite",
                        help="HY-Motion-1.0-Lite (default) or the larger HY-Motion-1.0")
    parser.add_argument("--llm", choices=("gguf", "int8"), default="gguf",
                        help="Qwen3 text encoder: local GGUF (default) or int8 weights")
    parser.add_argument("--llm-cpu", action="store_true", help="force the text encoder onto CPU (GGUF default)")
    parser.add_argument("--llm-gpu", action="store_true",
                        help="GGUF balanced GPU+CPU mode; needs far more VRAM and RAM than this rig has")
    parser.add_argument("--duration", type=float, default=3.0, help="seconds, 0.5..12 (default 3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=1, help="motion variants, 1..4 (default 1)")
    parser.add_argument("--cfg", type=float, default=5.0, help="text guidance, 1..15 (default 5)")
    parser.add_argument("--yaw", type=float, default=0.0, help="retarget Y rotation in degrees, -180..180")
    parser.add_argument("--scale", type=float, default=0.0, help="force retarget scale, 0 = automatic height")
    args = parser.parse_args(argv)
    if args.llm_cpu and args.llm_gpu:
        parser.error("--llm-cpu and --llm-gpu are mutually exclusive")
    if not 0.5 <= args.duration <= 12:
        parser.error("--duration must be between 0.5 and 12")
    if not 0 <= args.seed <= 0x7fffffff:
        parser.error("--seed must be between 0 and 2147483647")
    if not 1 <= args.samples <= 4:
        parser.error("--samples must be between 1 and 4")
    if not 1 <= args.cfg <= 15:
        parser.error("--cfg must be between 1 and 15")
    if not -180 <= args.yaw <= 180:
        parser.error("--yaw must be between -180 and 180")
    if not 0 <= args.scale <= 10:
        parser.error("--scale must be between 0 and 10")
    if not args.motion.strip():
        parser.error("motion description must not be empty")
    if len(args.motion.split()) > 60:
        print("Warning: keep prompts under 60 words; HY-Motion may ignore the tail.", file=sys.stderr)
    return args


def build_prompt(args, stage_dir, rig_path=""):
    """Wire the API workflow. A pure function so it can be tested without ComfyUI."""
    with (Path(__file__).resolve().parent / "workflows" / WORKFLOW).open() as stream:
        prompt = json.load(stream)
    prompt["1"]["inputs"]["model_name"] = ("HY-Motion-1.0" if args.model == "standard"
                                           else "HY-Motion-1.0-Lite")
    if args.llm == "int8":
        prompt["2"] = {"class_type": "HYMotionLoadLLM", "inputs": {
            "model_name": "Qwen3-8B", "quantization": "int8", "offload_to_cpu": bool(args.llm_cpu)}}
    else:
        prompt["2"]["inputs"] = {"gguf_file": "Qwen3-8B-Q4_K_M.gguf",
                                 "device_strategy": "balanced" if args.llm_gpu else "cpu"}
    prompt["3"]["inputs"]["text"] = args.motion.strip()
    prompt["4"]["inputs"].update(duration=args.duration, seed=args.seed, cfg_scale=args.cfg,
                                 num_samples=args.samples)
    for node in ("5", "6", "7"):
        prompt[node]["inputs"]["output_dir"] = stage_dir
        prompt[node]["inputs"]["filename_prefix"] = PREFIX
    for node in ("6", "7"):
        prompt[node]["inputs"]["yaw_offset"] = args.yaw
        prompt[node]["inputs"]["scale"] = args.scale
    if rig_path:
        prompt["7"]["inputs"]["target_glb_path"] = rig_path
    else:
        del prompt["7"]  # no Mixamo rig: skip retargeting, keep NPZ + wooden-boy FBX
    return prompt


def check_npz(path):
    """Reject truncated or empty motion data before reporting success."""
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if "keypoints3d" not in keys or "duration" not in keys:
            raise ValueError(f"{path.name}: missing keypoints3d/duration")
        points = np.asarray(data["keypoints3d"])
        duration = float(data["duration"])
        if points.ndim != 3 or points.shape[-1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError(f"{path.name}: invalid keypoints3d")
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"{path.name}: invalid duration")
    return len(points), duration


def collect(stage, output_dir, name):
    """Copy staged files to output/HYMotion/<name>/ and write a small report."""
    found = sorted(p for p in stage.iterdir() if p.name.startswith(PREFIX + "_")
                   and p.suffix.lower() in (".npz", ".fbx", ".glb") and p.stat().st_size)
    if not found:
        raise RuntimeError("HY-Motion produced no NPZ, FBX or GLB")
    output_dir.mkdir(parents=True, exist_ok=True)
    files, frames, duration = [], 0, 0.0
    for path in found:
        target = output_dir / path.name.replace(PREFIX, name, 1)
        shutil.copy2(path, target)
        files.append(str(target))
        if path.suffix.lower() == ".npz":
            frames, duration = check_npz(target)
    report = {"name": name, "files": files, "frames": frames, "duration": duration,
              "bytes": {Path(f).suffix.lstrip("."): Path(f).stat().st_size for f in files}}
    (output_dir / f"{name}.report.json").write_text(json.dumps(report, indent=2) + "\n")
    return files, report, found


def main():
    from pa import COMFY, run

    args = arguments()
    comfy = Path(COMFY)
    pack = comfy / "custom_nodes" / "ComfyUI-HY-Motion1"
    if not (pack / "nodes.py").is_file():
        raise SystemExit("missing ComfyUI-HY-Motion1 node pack - run ./setup_hymotion.sh first")
    model = "HY-Motion-1.0" if args.model == "standard" else "HY-Motion-1.0-Lite"
    ckpt = comfy / "models" / "HY-Motion" / "ckpts" / "tencent" / model
    if not (ckpt / "config.yml").is_file() or not (ckpt / "latest.ckpt").is_file():
        raise SystemExit(f"missing {model} checkpoint - run ./setup_hymotion.sh first ({ckpt})")
    rig = Path(args.rig).resolve() if args.rig else None
    if rig and not rig.is_file():
        raise SystemExit(f"no such rig: {rig}")
    token = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    stage_rel = f"hymotion_stage/{args.name}_{token}"
    stage = comfy / "output" / stage_rel
    stage.mkdir(parents=True, exist_ok=True)
    rig_path = ""
    try:
        if rig:
            rig_path = f"3d/pa_{args.name}_{token}_rig.glb"
            shutil.copy2(rig, comfy / "input" / rig_path)
        prompt = build_prompt(args, stage_rel, rig_path)
        print(f"HY-Motion {model} | {args.duration:g}s, {args.samples} sample(s), seed {args.seed}")
        print("  " + args.motion.strip())
        run(prompt, STAGE)
        output_dir = Path(__file__).resolve().parent / "output" / "HYMotion" / args.name
        files, report, _ = collect(stage, output_dir, args.name)
        for path in files:
            print(" ", path)
        print(f"  {report['frames']} frames / {report['duration']:.1f}s")
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if rig_path:
            (comfy / "input" / rig_path).unlink(missing_ok=True)
    return files


if __name__ == "__main__":
    main()
