#!/usr/bin/env python3
"""Run a timed Direct3D-V3 cascade or a replay from cached 1024 geometry."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sysfs_snapshot(device):
    paths = {
        "gpu_busy_pct": "gpu_busy_percent", "vram_used_bytes": "mem_info_vram_used",
        "memory_busy_pct": "mem_busy_percent", "core_clock_table": "pp_dpm_sclk",
        "memory_clock_table": "pp_dpm_mclk",
    }
    result = {"unix_seconds": time.time(), "monotonic_seconds": time.perf_counter()}
    for key, name in paths.items():
        try:
            raw = (device / name).read_text().strip()
            result[key] = int(raw) if raw.isdecimal() else raw
        except OSError:
            continue
    result["io_pressure"] = Path("/proc/pressure/io").read_text().splitlines()
    result["memory_pressure"] = Path("/proc/pressure/memory").read_text().splitlines()
    return result


def process_snapshot(pid):
    proc = Path(f"/proc/{pid}")
    try:
        stat = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
        status = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    except (FileNotFoundError, ProcessLookupError):
        return {}
    return {"state": stat[0], "minor_faults": int(stat[7]), "major_faults": int(stat[9]),
            **{field: int(status[field].split()[0]) for field in ("VmRSS", "VmSwap") if field in status}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cached-1024", action="store_true")
    parser.add_argument("--cached-stage", type=int, choices=(512, 1024))
    parser.add_argument("--resolution", type=int, choices=(512, 1024, 1536), default=1536)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-sysfs", type=Path, default=Path("/sys/class/drm/card0/device"))
    parser.add_argument("--save-sdf", action="store_true")
    parser.add_argument("--trace-steps", type=int)
    parser.add_argument("--trace-prefix", type=int, help="Trace the first N steps at every stage without truncation")
    parser.add_argument("--save-stages", action="store_true")
    parser.add_argument("--telemetry-detail", action="store_true")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.cached_1024 and args.cached_stage is not None:
        parser.error("Use either --cached-1024 or --cached-stage")
    if args.trace_steps is not None and args.trace_prefix is not None:
        parser.error("Use either --trace-steps or --trace-prefix")
    if args.telemetry_detail:
        from phase5_telemetry import detailed_sample
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    command = [sys.executable, str(here / "run_d3dv3_cascade.py"), str(args.image.resolve()),
               str(args.geometry.resolve()), str(output / "mesh.glb"), str(args.resolution), "--seed", str(args.seed)]
    cached_stage = 1024 if args.cached_1024 else args.cached_stage
    if cached_stage is not None:
        command += ["--cached-stage", str(cached_stage)]
    if args.save_sdf:
        command += ["--sdf-output", str(output / "sdf.pt")]
    options = {"PA_D3DV3_PROFILE": "1", "PA_D3DV3_PROFILE_OUT": str(output / "timings.json"),
               "PA_D3DV3_1024_DTYPE": "bf16", "PA_D3DV3_VOXELIZER": "hip",
               "PA_D3DV3_TORCH_PROFILE": "0", "PA_D3DV3_TRACE_DIR": "",
               "PA_D3DV3_SAVE_STAGES": str(int(args.save_stages))}
    if args.trace_prefix is not None:
        options.update(PA_D3DV3_TRACE_DIR=str(output), PA_D3DV3_TRACE_PREFIX_STEPS=str(args.trace_prefix))
    if args.trace_steps is not None:
        options.update(PA_D3DV3_TORCH_PROFILE="1", PA_D3DV3_PROFILE_STAGE=str(args.resolution),
                       PA_D3DV3_PROFILE_STEPS=str(args.trace_steps),
                       PA_D3DV3_TORCH_TRACE=str(output / "torch.json"), ROCBLAS_LAYER="3",
                       ROCBLAS_LOG_BENCH_PATH=str(output / "rocblas.bench"),
                       ROCBLAS_LOG_TRACE_PATH=str(output / "rocblas.trace"))
    env = dict(os.environ, **options)
    manifest = {"command": command, "options": options, "image_sha256": sha256(args.image),
                "geometry_sha256": sha256(args.geometry), "cached_1024": cached_stage == 1024,
                "cached_stage": cached_stage, "resolution": args.resolution, "seed": args.seed,
                "research_options": {k: v for k, v in env.items()
                                     if k.startswith(("PA_D3DV3_", "PYTORCH_TUNABLEOP_"))
                                     or k in {"PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"}}}
    manifest_path = output / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    started = time.perf_counter()
    with (output / "run.log").open("w") as log, (output / "telemetry.jsonl").open("w") as telemetry:
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                sample = sysfs_snapshot(args.gpu_sysfs)
                sample["process"] = process_snapshot(process.pid)
                if args.telemetry_detail:
                    sample.update(detailed_sample(args.gpu_sysfs, process.pid))
                telemetry.write(json.dumps(sample) + "\n")
                telemetry.flush()
                try:
                    process.wait(timeout=args.interval)
                except subprocess.TimeoutExpired:
                    continue
    manifest.update(wall_seconds=time.perf_counter() - started, return_code=process.returncode)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest_path, flush=True)
    return process.returncode


if __name__ == "__main__":
    sys.exit(main())
