"""Run VAST-AI AniGen in its isolated environment and publish a rigged GLB."""
import argparse
import json
import os
from pathlib import Path
import math
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
GLB_MAGIC = b"glTF"


def check_install(root):
    """Return the AniGen venv python, or fail with setup guidance."""
    python = Path(root) / ".venv" / "bin" / "python"
    example = Path(root) / "AniGen" / "example.py"
    if not python.is_file() or not example.is_file():
        raise RuntimeError("AniGen is not set up - run setup_anigen.sh first")
    return str(python)


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py anigen", allow_abbrev=False,
        description="Generate a rigged GLB from a single image with AniGen.")
    parser.add_argument("name")
    parser.add_argument("image", help="input image (.png/.jpg/.jpeg/.webp/.bmp/.tif)")
    parser.add_argument("--ss-flow", default="ckpts/anigen/ss_flow_solo",
                        help="sparse-structure flow checkpoint (default ss_flow_solo)")
    parser.add_argument("--slat-flow", default="ckpts/anigen/slat_flow_auto",
                        help="structured-latent flow checkpoint (default slat_flow_auto)")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    parser.add_argument("--cfg-ss", type=float, default=7.5,
                        help="sparse-structure guidance scale (default 7.5)")
    parser.add_argument("--cfg-slat", type=float, default=3.0,
                        help="structured-latent guidance scale (default 3.0)")
    parser.add_argument("--joints-density", type=int, default=1,
                        help="joint density level 0..4 for slat_flow_control (default 1)")
    parser.add_argument("--device", default="cuda", choices=["cuda"], help="PyTorch GPU device (ROCm or CUDA)")
    parser.add_argument("--no-smooth-skin-weights", action="store_true",
                        help="disable skin-weight smoothing")
    parser.add_argument("--no-filter-skin-weights", action="store_true",
                        help="keep geodesic skin weights without filtering")
    parser.add_argument("--use-ema", action="store_true", help="use EMA checkpoints if present")
    args = parser.parse_args(argv)

    image = Path(args.image)
    if not image.is_file():
        parser.error(f"no such input image: {args.image}")
    if image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
        parser.error(f"unsupported image type: {image.suffix}")
    if not 0 <= args.seed <= 0x7fffffff:
        parser.error("--seed must be between 0 and 2147483647")
    for key in ("cfg_ss", "cfg_slat"):
        if not 0 < getattr(args, key) < math.inf:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not 0 <= args.joints_density <= 4:
        parser.error("--joints-density must be between 0 and 4")
    return args


def command(args, staging, root):
    """Upstream ``example.py`` arguments; its output_dir is a fresh staging subdir."""
    cmd = [check_install(root), "-u", str(Path(root) / "AniGen" / "example.py"),
           "--image_path", str(Path(args.image).resolve()),
           "--ss_flow_path", args.ss_flow,
           "--slat_flow_path", args.slat_flow,
           "--output_dir", str(staging),
           "--output_name", "asset",
           "--seed", str(args.seed),
           "--cfg_scale_ss", str(args.cfg_ss),
           "--cfg_scale", str(args.cfg_slat),
           "--joints_density", str(args.joints_density),
           "--device", args.device]
    for flag, enabled in (("--no_smooth_skin_weights", args.no_smooth_skin_weights),
                          ("--no_filter_skin_weights", args.no_filter_skin_weights),
                          ("--use_ema", args.use_ema)):
        if enabled:
            cmd.append(flag)
    return cmd


def run_env(root):
    """Upstream reads checkpoints relative to cwd, so run it from the source root."""
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "AniGen"), str(HERE), env.get("PYTHONPATH")]))
    env["TORCH_HOME"] = str(root / "torch")
    return env


def validate_glb(path, *, rigged=True):
    """Check the GLB container and JSON chunk without a GLB library."""
    with path.open("rb") as fh:
        header = fh.read(12)
        if len(header) < 12 or header[:4] != GLB_MAGIC:
            raise ValueError(f"{path.name} is not a GLB file")
        version, length = struct.unpack("<II", header[4:12])
        if version != 2 or length != path.stat().st_size:
            raise ValueError(f"{path.name} has an invalid GLB header")
        chunk = fh.read(8)
        if len(chunk) < 8:
            raise ValueError(f"{path.name} has no JSON chunk")
        size, kind = struct.unpack("<I4s", chunk)
        if kind != b"JSON":
            raise ValueError(f"{path.name} has no leading JSON chunk")
        gltf = json.loads(fh.read(size))
    for key in ("asset", "scenes", "nodes", "meshes"):
        if not gltf.get(key):
            raise ValueError(f"{path.name} has no {key} in its GLB JSON")
    if not any(mesh.get("primitives") for mesh in gltf["meshes"]):
        raise ValueError(f"{path.name} has no mesh primitives")
    skins = gltf.get("skins", [])
    if rigged:
        for node in gltf["nodes"]:
            if "mesh" not in node or "skin" not in node:
                continue
            joints = skins[node["skin"]]["joints"]
            primitives = gltf["meshes"][node["mesh"]]["primitives"]
            required = {"POSITION", "JOINTS_0", "WEIGHTS_0"}
            if (joints and all(0 <= joint < len(gltf["nodes"]) for joint in joints)
                    and primitives and all(required <= p["attributes"].keys() for p in primitives)):
                for primitive in primitives:
                    position = gltf["accessors"][primitive["attributes"]["POSITION"]]
                    if not any(b > a for a, b in zip(position["min"], position["max"])):
                        raise ValueError(f"{path.name} has collapsed geometry")
                return len(gltf["meshes"]), len(skins), len(joints)
        raise ValueError(f"{path.name} has no mesh bound to a skeleton with skin weights")
    return len(gltf["meshes"]), len(skins), 0


def collect(source):
    """Only mesh.glb is skinned. The skeleton preview is ordinary geometry."""
    from PIL import Image

    names = ("mesh.glb", "skeleton.glb", "processed_image.png")
    for name in names:
        if not (source / name).is_file():
            raise RuntimeError(f"AniGen produced no {name}")
    meshes, skins, joints = validate_glb(source / "mesh.glb")
    validate_glb(source / "skeleton.glb", rigged=False)
    with Image.open(source / "processed_image.png") as image:
        image.verify()
    return {"meshes": meshes, "skins": skins, "joints": joints, "files": list(names)}


def run(args, root, out_dir):
    root = Path(root).expanduser().resolve()
    check_install(root)
    repo = root / "AniGen"
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise RuntimeError(f"refusing to overwrite: {out_dir}")
    for flow in (args.ss_flow, args.slat_flow):
        if not (repo / flow / "config.json").is_file() or not any((repo / flow / "ckpts").glob("*.pt")):
            raise RuntimeError(f"missing {flow} weights - run ./setup_anigen.sh (use --all-flows for optional models)")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".anigen_{args.name}_", dir=out_dir.parent) as work:
        staging = Path(work)
        print(f"AniGen | {Path(args.image).name} -> rigged GLB", flush=True)
        result = subprocess.run(command(args, staging, root), cwd=repo, env=run_env(root))
        if result.returncode:
            raise RuntimeError(f"inference exited with code {result.returncode}")
        source = staging / "asset"
        report = collect(source)
        report.update(vars(args), image=str(Path(args.image).resolve()))
        (source / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        source.rename(out_dir)
    print(f"{out_dir / 'mesh.glb'} ({report['joints']} joints)")
    return out_dir


def main():
    args = arguments()
    root = os.environ.get("PA_ANIGEN_ROOT", HERE / "dev/anigen")
    comfy = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI"))
    try:
        run(args, root, comfy / "output/Anigen" / args.name)
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f"AniGen: {error}") from error


if __name__ == "__main__":
    main()
