"""Run AlayaLab's scene cropper, geometry reconstruction and composition stages."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


STAGES = {"ss": "ss_ft64_mv_lora_ibr_texverse", "shape": "shape_ft1024_mv_lora_ibr_texverse_fixedmem05"}
BASE_MODELS = ("ss_dec_conv3d_16l8_fp16", "shape_dec_next_dc_f16c32_fp16",
               "ss_flow_img_dit_1_3B_64_bf16", "slat_flow_img2shape_dit_1_3B_1024_bf16")


def checkpoint_args(repo):
    pretrained = repo / "pretrained"
    base = pretrained / "Pixal3D"
    required = [base / "pipeline.json"]
    required.extend(base / "ckpts" / f"{model}.{suffix}" for model in BASE_MODELS for suffix in ("json", "safetensors"))
    args = []
    for stage, folder in STAGES.items():
        config = pretrained / folder / "config.json"
        ckpts = config.parent / "ckpts"
        required.extend([config, ckpts / "denoiser_step0015000.pt", ckpts / "mv_aggregator_step0015000.pt"])
        args.extend([f"--{stage}_config", config, f"--{stage}_ckpt_dir", ckpts, f"--{stage}_step", "15000"])
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"Missing {path} - run setup_worldsculpt.sh")
    return args


def run_worldsculpt(name, argv, *, python, comfy):
    parser = argparse.ArgumentParser(prog="pa.py worldsculpt <name>", allow_abbrev=False)
    parser.add_argument("scene", type=Path, help="directory containing transforms.json, RGB frames and masks/")
    parser.add_argument("--instances", help="comma-separated instance IDs, e.g. obj01,obj02 (default all visible)")
    parser.add_argument("--prepare-only", action="store_true", help="inspect calibrated crops without model weights")
    parser.add_argument("--repair", action="store_true", help="close gaps per object with MeshLib after composition")
    parser.add_argument("--max-views", type=int, default=20, help="largest visible views per object (default 20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--face-budget", type=int, default=1000000, help="target triangle cap per object")
    args = parser.parse_args(argv)
    if args.max_views < 1 or args.face_budget < 1 or not 0 <= args.seed < 2**63:
        parser.error("view and face limits must be positive and seed must be in [0, 2^63)")
    scene = args.scene.resolve()
    try:
        data = json.loads((scene / "transforms.json").read_text())
        objects = {f"obj{int(i['pass_index']):02d}" for i in data["instances"] if i.get("aabb_world")}
        frames = [scene / f["file_path"] for f in data["frames"]]
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(f"invalid scene at {scene}/transforms.json ({exc})")
    if not objects or not frames or not (scene / "masks").is_dir():
        parser.error("WorldSculpt requires camera frames, masks/ and instances with aabb_world boxes")
    for frame in frames:
        if not frame.is_file():
            parser.error(f"missing frame {frame}")
    selected = set(args.instances.split(",")) if args.instances is not None else set()
    if selected - objects:
        parser.error(f"unknown or unboxed instances {sorted(selected - objects)}")
    root = Path(os.environ.get("PA_WORLDSCULPT_ROOT", Path(__file__).resolve().parent / "dev/worldsculpt"))
    repo = root.resolve() / "WorldSculpt"
    if not (repo / "prepare_crops_scene.py").is_file():
        parser.error("run setup_worldsculpt.sh first")
    weights = [] if args.prepare_only else checkpoint_args(repo)
    out = Path(comfy).resolve() / "output"
    runs = out / "WorldSculpt" / name
    runs.mkdir(parents=True, exist_ok=True)
    case = Path(tempfile.mkdtemp(dir=runs, prefix="run_"))
    print("WorldSculpt work directory:", case, flush=True)
    env = dict(os.environ, ATTN_BACKEND="flash_attn", SPARSE_ATTN_BACKEND="flash_attn", MIOPEN_FIND_MODE="3")
    dino = out.parent / "models/facebook/dinov3-vitl16-pretrain-lvd1689m"
    if (dino / "model.safetensors").is_file():
        env.setdefault("PA_WORLD_DINO", str(dino))

    def stage(script, *options):
        command = [python, "-u", script, "--case_root", case, *options]
        if subprocess.run(command, cwd=repo, env=env).returncode:
            raise SystemExit(f"WorldSculpt {script} failed - see log above")

    stage("prepare_crops_scene.py", "--scene_dir", scene, "--crop_resolution", "1024",
          "--alpha_erode_kernel", "0", "--alpha_erode_iters", "0", "--min_mask_ratio", "0.001",
          "--max_crop_ratio", "3.0", "--mask_fit_scale", *(["--instances", args.instances] if selected else []))
    visible = {p.parent.name for p in (case / "_crops").glob("obj*/transforms.json") if json.loads(p.read_text())["frames"]}
    if selected - visible:
        raise SystemExit(f"No usable views for {sorted(selected - visible)}")
    if not visible:
        raise SystemExit("No usable views. Check camera calibration, masks and boxes.")
    print(f"Prepared crops for {len(visible)} object{'s' if len(visible) != 1 else ''} in {case / '_crops'}", flush=True)
    if args.prepare_only:
        return case
    instances = ",".join(sorted(selected or visible))
    stage("reconstruct_batch.py", "--instances", instances, "--views", "all", "--max_views", str(args.max_views),
          "--seed", str(args.seed), "--low_vram", "--no-ema", "--sampler", "official", "--no_tex", "--no_glb", *weights)
    # Upstream reports per-object exceptions but exits successfully even when reconstruction fails.
    missing = [i for i in instances.split(",") if not (case / "_recon" / i / "mesh.pt").is_file()]
    if missing:
        raise SystemExit(f"WorldSculpt failed to reconstruct {missing}. See {case}")
    stage("compose_scene.py", "--instances", instances, "--recon_dir", case / "_recon", "--output_dir", case / "_scene",
          "--normal", "--no_render", "--glb_decimation", str(args.face_budget))
    result = case / "_scene/scene.glb"
    if not result.is_file() or not result.stat().st_size:
        raise SystemExit("WorldSculpt produced no scene GLB")
    if args.repair:
        repaired = result.with_name("scene_repaired.glb")
        command = [python, Path(__file__).with_name("worldsculpt_repair.py"), result, repaired, str(args.face_budget)]
        if subprocess.run(command).returncode:
            raise SystemExit(f"WorldSculpt repair failed. Original scene kept at {result}")
        result = repaired
    dest = out / "3D" / f"{name}_worldsculpt.glb"
    dest.parent.mkdir(exist_ok=True)
    shutil.copyfile(result, dest)
    print("WorldSculpt GLB:", dest)
    return dest
