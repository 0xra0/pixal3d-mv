"""Run Motion2MixamoRig's CLI and publish its animated GLB + diagnostics.

Upstream drives a Mixamo-rigged character from a single-person video or still.
It needs two licensing-gated inputs the user must supply: SMPL-X
(SMPLX_NEUTRAL.npz) and a Mixamo FBX. Everything else is installed by
setup_motion2mixamo.sh; inference weights (~5 GB) download on the first run.
"""
from __future__ import annotations

import argparse
import os
import ssl
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("PA_M2MR_ROOT", ROOT / "dev" / "motion2mixamo")).resolve()
VENV_PY = SRC / ".venv" / "bin" / "python"
SMPLX = SRC / "assets" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def check_install() -> None:
    if not VENV_PY.is_file() or not (SRC / "motion2mixamorig" / "cli.py").is_file():
        raise RuntimeError("Motion2MixamoRig is not set up - run setup_motion2mixamo.sh first")


def resolve_smplx(path: str | None = None) -> Path:
    candidate = Path(path or os.environ.get("PA_M2MR_SMPLX") or SMPLX).expanduser().resolve()
    if not candidate.is_file():
        raise RuntimeError(
            f"missing SMPL-X model: {candidate}\n"
            "Register at https://smpl-x.is.tue.mpg.de/ and download SMPLX_NEUTRAL.npz, "
            "then pass --smplx /path/to/SMPLX_NEUTRAL.npz"
        )
    if candidate != SMPLX.resolve():
        if SMPLX.exists() or SMPLX.is_symlink():
            raise RuntimeError(f"{SMPLX} already points to a different SMPL-X model")
        SMPLX.parent.mkdir(parents=True, exist_ok=True)
        SMPLX.symlink_to(candidate)
    return candidate


def run_upstream(argv, device):
    # Set asset paths before importing GVHMR, which caches them on import.
    from motion2mixamorig import cli, paths

    # Relocated Conda environments can point urllib at a missing CA bundle.
    if not ssl.get_default_verify_paths().cafile:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("GVHMR_DEVICE", device)
    paths.export_gvhmr_env()
    if device == "cuda":
        os.environ.setdefault("MIOPEN_FIND_MODE", "3")
        import torch

        if torch.version.hip:
            from gvhmr.utils.device import configure_torch_backends

            # GVHMR enables exhaustive convolution search on first device use.
            # Initialize it now so later calls preserve the ROCm override.
            configure_torch_backends()
            torch.backends.cudnn.benchmark = False
            print("[m2mr] ROCm: disabled convolution benchmarking")
    if cli.run(cli.build_parser().parse_args(argv)):
        raise RuntimeError("Motion2MixamoRig extraction or export failed")


def run(source, rig, output_dir, *, smplx=None, device="cuda", image=False, no_preview=False):
    """Generate motion for one video/still; return the output directory."""
    source, rig, output_dir = Path(source), Path(rig), Path(output_dir)
    check_install()
    if not source.is_file():
        raise RuntimeError(f"no such input: {source}")
    suffixes = IMAGE_SUFFIXES if image else VIDEO_SUFFIXES
    if source.suffix.lower() not in suffixes:
        raise RuntimeError(f"{source} is not a supported {'image' if image else 'video'}: {sorted(suffixes)}")
    if not rig.is_file():
        raise RuntimeError(f"no such Mixamo rig FBX: {rig}\nDownload a T-pose character from https://www.mixamo.com/")
    published = output_dir / "mixamo_character.glb"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite: {output_dir}")
    model = resolve_smplx(smplx)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}_") as tmp:
        work = Path(tmp) / "run"
        work.mkdir()
        argv = ["run", "--image" if image else "--video", str(source.resolve()),
                "--rig", str(rig.resolve()), "--device", device, "--output-dir", str(work)]
        if no_preview:
            argv.append("--no-preview")
        print(f"[m2mr] SMPL-X: {model}", flush=True)
        print(f"[m2mr] {'still' if image else 'video'}: {source.name}, rig: {rig.name}", flush=True)
        run_upstream(argv, device)

        generated = work / published.name
        if not generated.is_file() or not generated.stat().st_size:
            raise RuntimeError("Motion2MixamoRig produced no mixamo_character.glb")
        # Keep the native layout so run.json references and diagnose still work.
        if (work / "cache").is_dir():
            (work / "cache").rename(Path(tmp) / "cache")
        work.rename(output_dir)
    print("m2mr GLB:", published)
    report = output_dir / "diagnostics.json"
    if report.is_file():
        print("m2mr quality report:", report)
    else:
        print(f"m2mr warning: no diagnostics.json - run '{VENV_PY} -m motion2mixamorig.cli diagnose {output_dir}'")
    return output_dir


def main(argv=None):
    p = argparse.ArgumentParser(prog="motion2mixamo_runner.py", allow_abbrev=False)
    p.add_argument("source", help="single-person video or still image")
    p.add_argument("rig", help="Mixamo character FBX (Binary, T-pose)")
    p.add_argument("output_dir", help="destination directory")
    p.add_argument("--smplx", help="path to SMPLX_NEUTRAL.npz")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda", "mps"))
    p.add_argument("--image", action="store_true", help="source is a still image")
    p.add_argument("--no-preview", action="store_true")
    a = p.parse_args(argv)
    try:
        run(a.source, a.rig, a.output_dir, smplx=a.smplx, device=a.device,
            image=a.image, no_preview=a.no_preview)
    except RuntimeError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
