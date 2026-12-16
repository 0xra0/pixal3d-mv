"""Generate motion clips with NVlabs motionbricks + the local AMD/ONNX PR #4 patch.

Upstream runs from its own uv venv; generation is delegated to a helper placed
in the source tree by setup_motionbricks.sh. Only validated NPZ/BVH clips and a
run report are published to ComfyUI/output/MotionBricks/<name>/.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_MOTIONBRICKS_ROOT", HERE / "dev/motionbricks")).expanduser().resolve()
MODELS = ("soma", "unitree_g1")
PRECISIONS = ("fp16", "fp32")
BACKENDS = ("auto", "cpu", "directml", "tensorrt")
SAMPLE_RATE = 30.0


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py motionbricks", allow_abbrev=False,
        description="motionbricks: generate motion clips with the ONNX/AMD-patched upstream.")
    parser.add_argument("name")
    parser.add_argument("--model", choices=MODELS, default="soma")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16",
                        help="model precision for provenance (upstream auto path, default fp16)")
    parser.add_argument("--backend", choices=BACKENDS, default="cpu",
                        help="inference backend for provenance (upstream auto selects; default cpu)")
    parser.add_argument("--segments", type=int, default=2,
                        help="number of chained generations, 1..8 (default 2)")
    parser.add_argument("--clip", type=Path,
                        help="override the bundled walk clip name/path (advanced)")
    parser.add_argument("--clip-time", type=float, default=1.0,
                        help="context end time in the source clip (default 1.0)")
    parser.add_argument("--targets", default="1.8,3.4,5.0,6.6,8.2,9.8,11.4,13.0",
                        help="comma-separated target times (default 1.8,3.4,...)")
    a = parser.parse_args(argv)
    if not 1 <= a.segments <= 8:
        parser.error("--segments must be between 1 and 8")
    if a.clip is not None and not a.clip.is_file():
        parser.error("--clip must be an existing file")
    if a.clip is not None:
        a.clip = a.clip.resolve()
    try:
        times = [float(t) for t in a.targets.split(",")]
    except ValueError:
        parser.error("--targets must be comma-separated seconds")
    if len(times) < a.segments:
        parser.error("--targets needs at least --segments values")
    a.target_times = times
    return a


def check_install():
    src = ROOT / "src"
    python = src / ".venv/bin/python"
    helper = src / "docs/examples/motionbricks_gen.py"
    if not python.is_file() or not helper.is_file():
        raise RuntimeError("run ./setup_motionbricks.sh first")
    return python, src


def command(args, python, src):
    """Return (argv, env) for the generation helper."""
    cmd = [str(python), str(src / "docs/examples/motionbricks_gen.py")]
    env = dict(
        PA_MB_MODEL=args.model,
        PA_MB_PRECISION=args.precision,
        PA_MB_BACKEND=args.backend,
        PA_MB_SEGMENTS=str(args.segments),
        PA_MB_CLIP_TIME=str(args.clip_time),
        PA_MB_TARGETS=",".join(str(t) for t in args.target_times),
    )
    if args.clip is not None:
        env["PA_MB_CLIP"] = str(args.clip)
    return cmd, env


def _quat_to_euler_xyz(q):
    """XYZW quaternion to XYZ Euler angles in degrees (BVH order)."""
    x, y, z, w = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    rx = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    ry = math.asin(max(-1.0, min(1.0, sinp)))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    rz = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def build_bvh(names, parents, poses, sample_rate):
    """Build a BVH string from [frames, joints, 7] root+quaternion poses.

    Joint 0 is the root (X/Y/Z position + ZXY rotation); all other joints are
    rotation-only (ZXY), matching the BVH conventions used by the loader.
    """
    parents = [int(p) for p in parents]
    children = {i: [] for i in range(len(names))}
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)

    lines = ["HIERARCHY"]

    def emit(index, depth):
        indent = "  " * depth
        is_root = parents[index] < 0
        label = "ROOT" if is_root else "JOINT"
        lines.append(f"{indent}{label} {names[index]}")
        lines.append(f"{indent}{{")
        offset = poses[0, index, :3] if is_root else (0.0, 0.0, 0.0)
        lines.append(f"{indent}  OFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}")
        if is_root:
            lines.extend([
                f"{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
            ])
        else:
            lines.append(f"{indent}  CHANNELS 3 Zrotation Xrotation Yrotation")
        for child in children[index]:
            emit(child, depth + 1)
        if not children[index]:
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET 0.000000 0.000000 0.000000")
            lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")

    emit(0, 0)
    frames = len(poses)
    lines.extend(["MOTION", f"Frames: {frames}", f"Frame Time: {1.0 / sample_rate:.6f}"])
    for frame in poses:
        values = []
        for index in range(len(names)):
            if parents[index] < 0:
                values.extend(float(v) for v in frame[index, :3])
            rx, ry, rz = _quat_to_euler_xyz(frame[index, 3:7])
            # ZXY channel order: z, x, y
            values.extend((rz, rx, ry))
        lines.append(" ".join(f"{v:.6f}" for v in values))
    return "\n".join(lines) + "\n"


def collect(npz_path):
    """Read a generated NPZ and return (motions, names, parents, layout)."""
    data = np.load(npz_path, allow_pickle=False)
    motions = [data[k] for k in sorted(data.files) if k.startswith("motion_")]
    if not motions:
        raise RuntimeError("motionbricks produced no motion segments")
    names = [str(n) for n in data["joint_names"].tolist()]
    parents = [int(p) for p in data["joint_parents"].tolist()]
    meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
    layout = meta.get("layout", "transforms")
    if layout not in ("transforms", "dof"):
        raise RuntimeError(f"motionbricks produced unknown pose layout {layout!r}")
    if layout == "transforms":
        if len(names) != len(parents) or any(m.ndim != 3 or m.shape[2] != 7
                                             or m.shape[1] != len(names) for m in motions):
            raise RuntimeError("motionbricks produced inconsistent skeleton/motion data")
    elif any(m.ndim != 2 for m in motions):
        raise RuntimeError("motionbricks produced inconsistent DOF motion data")
    return motions, names, parents, layout


def publish(args, out, motions, names, parents, layout="transforms"):
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{args.name}.npz", **{f"motion_{i}": m for i, m in enumerate(motions)})
    if layout == "transforms":
        # BVH holds the concatenated motion; NPZ keeps each segment separate.
        concatenated = np.concatenate(motions, axis=0)
        (out / f"{args.name}.bvh").write_text(build_bvh(names, parents, concatenated, SAMPLE_RATE))
    report = dict(name=args.name, tool="motionbricks", model=args.model,
                  precision=args.precision, backend=args.backend,
                  segments=len(motions), frames=[int(m.shape[0]) for m in motions],
                  sample_rate=SAMPLE_RATE, joints=names, layout=layout,
                  bvh=layout == "transforms",
                  note="upstream auto backend: CPU on Linux, DirectML on Windows, TensorRT on NVIDIA")
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"motionbricks output: {out}", flush=True)
    return out


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python, src = check_install()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_mb_", dir=output.parent))
    try:
        cmd, env = command(args, python, src)
        env["PA_MB_OUTPUT"] = str(work / "generated.npz")
        subprocess.run(cmd, check=True, env=dict(os.environ, **env), cwd=src,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1800)
        motions, names, parents, layout = collect(work / "generated.npz")
        result = publish(args, work / "result", motions, names, parents, layout)
        result.rename(output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/MotionBricks" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"motionbricks: {exc}") from exc
