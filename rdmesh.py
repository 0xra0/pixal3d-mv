"""Video-guided 4D mesh animation with Tencent Hunyuan R-DMesh (SIGGRAPH 2026).

Runs the upstream inference script with its bpy rendering path replaced by the
Blender subprocess shims installed by setup_rdmesh.sh.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pygltflib

HERE = Path(__file__).resolve().parent


# Relative to PA_RDMESH_ROOT, matching each Hugging Face repository layout.
CHECKPOINTS = {
    "JarrentWu/R-DMesh": ("", [
        "ckpts/dvae/rdmeshvae/dvae_f.pth", "ckpts/dvae/rdmeshvae/model_config.json",
        "ckpts/dvae_factor/rdmeshvae_f.json", "ckpts/rf_model/rdmeshdit/rf_epoch_f.pth",
        "ckpts/rf_model/rdmeshdit/training_config.json",
    ]),
    "Wan-AI/Wan2.2-TI2V-5B": ("ckpts/Wan2.2-TI2V-5B", [
        "config.json", "Wan2.2_VAE.pth", "diffusion_pytorch_model.safetensors.index.json",
        *[f"diffusion_pytorch_model-{n:05d}-of-00003.safetensors" for n in range(1, 4)],
    ]),
}


def missing_checkpoints(root):
    for repo, (folder, files) in CHECKPOINTS.items():
        for name in files:
            path = root / folder / name
            if not path.is_file() or not path.stat().st_size:
                yield repo, root / folder, name


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="pa.py rdmesh", allow_abbrev=False,
                                     description="R-DMesh: animate a static mesh from a black-background video. No rig or UVs needed.")
    parser.add_argument("name")
    parser.add_argument("mesh", type=Path, help="static .glb or .fbx")
    parser.add_argument("video", type=Path, help="reference .mp4 with a plain black background")
    parser.add_argument("--num-t", type=int, default=64, help="animation frames; the public checkpoint requires 64")
    parser.add_argument("--num-hops", type=int, default=5, help="mesh adjacency hops, 1..8 (default 5)")
    parser.add_argument("--alpha-hops", type=float, default=0.7, help="hop decay, 0..1 (default 0.7)")
    parser.add_argument("--num-traj", type=int, default=4096, help="trajectory sample budget (default 4096)")
    parser.add_argument("--guidance", type=float, default=1.5, help="flow guidance scale (default 1.5)")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--video-width", type=int, default=256, help="conditioning frames, 128..512 (default 256)")
    args = parser.parse_args(argv)
    if args.num_t != 64:
        parser.error("--num-t must be 64: the public R-DMesh VAE is trained for exactly 64 frames")
    if not 1 <= args.num_hops <= 8:
        parser.error("--num-hops must be between 1 and 8")
    if not 0 < args.alpha_hops <= 1:
        parser.error("--alpha-hops must be between 0 and 1")
    if args.num_traj < 64:
        parser.error("--num-traj must be at least 64")
    if not 0.1 <= args.guidance <= 10:
        parser.error("--guidance must be between 0.1 and 10")
    if not 128 <= args.video_width <= 512 or args.video_width % 32:
        parser.error("--video-width must be a multiple of 32 between 128 and 512")
    if args.mesh.suffix.lower() not in (".glb", ".fbx") or not args.mesh.is_file():
        parser.error("mesh must be an existing .glb or .fbx")
    if args.video.suffix.lower() != ".mp4" or not args.video.is_file():
        parser.error("video must be an existing .mp4")
    return args


def check_video(path, frames):
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        for i in range(frames):
            if not video.grab():
                raise ValueError(f"{path.name}: need {frames} decodable frames, found {i}")
    finally:
        video.release()


def check_animation(path):
    """Each mesh must have a full sequence of animated shape keys."""
    gltf = pygltflib.GLTF2().load(str(path))
    animated = set()
    for animation in gltf.animations:
        for channel in animation.channels:
            if channel.target.path != "weights":
                continue
            sampler = animation.samplers[channel.sampler]
            if (gltf.accessors[sampler.input].count == 64
                    and gltf.accessors[sampler.output].count == 64 * 64):
                animated.add(gltf.nodes[channel.target.node].mesh)
    if (not animated or animated != set(range(len(gltf.meshes)))
            or any(len(p.targets or []) != 64 for m in gltf.meshes for p in m.primitives)):
        raise ValueError(f"{path.name}: expected 64 animated morph targets per mesh")
    return len(gltf.animations), len(animated) * 64


def command(args, repo, out_dir):
    ckpts = repo.parent / "ckpts"
    return [sys.executable, "-u", "test_drive.py",
            "--mesh_list", args.mesh.name, "--video_list", args.video.name,
            "--data_dir", str(args.mesh.absolute().parent), "--video_data_dir", str(args.video.absolute().parent),
            "--vae_dir", str(ckpts / "dvae"), "--rf_model_dir", str(ckpts / "rf_model"),
            "--json_dir", str(ckpts / "dvae_factor"), "--wan_model_dir", str(ckpts / "Wan2.2-TI2V-5B"),
            "--video_save_dir", str(out_dir), "--num_t", str(args.num_t),
            "--num_hops", str(args.num_hops), "--alpha_hops", str(args.alpha_hops),
            "--num_traj", str(args.num_traj), "--guidance_scale", str(args.guidance),
            "--seed", str(args.seed), "--video_width", str(args.video_width), "--export"]


def collect(out_dir, name, destination):
    found = list(out_dir.rglob("*.glb"))
    if len(found) != 1 or not found[0].stat().st_size:
        raise RuntimeError("R-DMesh did not produce one animated GLB")
    source = found[0]
    animations, targets = check_animation(source)
    target = destination / f"{name}_{source.name}"
    files = [str(target)]
    report = {"name": name, "files": files, "animations": animations, "frames": 64,
              "fps": 24, "morph_targets": targets, "bytes": {"glb": source.stat().st_size}}
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as work:
        staged = Path(work) / target.name
        shutil.copy2(source, staged)
        metadata = Path(work) / f"{name}.report.json"
        metadata.write_text(json.dumps(report, indent=2) + "\n")
        staged.replace(target)
        metadata.replace(destination / metadata.name)
    return files, report


def main():
    args = arguments()
    root = Path(os.environ.get("PA_RDMESH_ROOT", HERE / "dev/rdmesh")).expanduser().resolve()
    repo = root / "R-DMesh"
    if not (repo / "test_drive.py").is_file() or next(missing_checkpoints(root), None):
        raise SystemExit("R-DMesh setup incomplete - run ./setup_rdmesh.sh first")
    try:
        check_video(args.video, args.num_t)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    comfy = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI"))

    with tempfile.TemporaryDirectory(dir=root) as work:
        out_dir = Path(work)
        # gfx1030 MIOpen's cached conv algos are wrong for some WAN VAE shapes.
        env = dict(os.environ, PA_RDMESH_HELPER=str(HERE / "rdmesh_blender.py"),
                   MIOPEN_FIND_MODE=os.environ.get("MIOPEN_FIND_MODE", "3"))
        cmd = command(args, repo, out_dir)
        print(f"R-DMesh | {args.mesh.name} + {args.video.name} | {args.num_t} frames")
        result = subprocess.run(cmd, cwd=repo, env=env, text=True)
        if result.returncode:
            raise SystemExit(f"R-DMesh inference failed (exit {result.returncode})")
        try:
            files, report = collect(out_dir, args.name, comfy / "output" / "RDMesh" / args.name)
        except (OSError, RuntimeError, ValueError) as error:
            raise SystemExit(str(error)) from error
    for path in files:
        print(" ", path)
    print(f"  {report['animations']} animation(s)")
    return files


if __name__ == "__main__":
    main()
