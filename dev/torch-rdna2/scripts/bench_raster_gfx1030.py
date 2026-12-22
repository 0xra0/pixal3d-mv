#!/usr/bin/env python3
"""Validate and benchmark the gfx1030 UV rasterizer on a real production mesh.

Writes .benchmarks/phase1_raster_validation.json with CPU/GPU correctness,
per-kernel GPU timings, VRAM, RAM, host-transfer and repeat-stability evidence.
Run with the ComfyUI conda env (PyTorch ROCm + trimesh).
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import torch
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dev" / "torch-rdna2" / "python"))

from supra_hip_raster import _rasterize_cpu  # noqa: E402
from torch_rdna2 import raster  # noqa: E402

MESH = ROOT / "output" / "Miku" / "axe512" / "textured_mesh.glb"
OUT = ROOT / ".benchmarks" / "phase1_raster_validation.json"


def load_production_mesh():
    mesh = trimesh.load(str(MESH), force="mesh")
    uv = mesh.visual.uv
    pos = torch.tensor(uv * 2 - 1, dtype=torch.float32).unsqueeze(0)
    pos = torch.cat([pos, torch.zeros_like(pos[..., :1]),
                     torch.ones_like(pos[..., :1])], dim=-1)
    tri = torch.tensor(mesh.faces, dtype=torch.int32)
    return pos, tri


def main() -> int:
    if not torch.cuda.is_available() or not raster.available():
        print("FAIL: ROCm GPU or librdna2_raster.so unavailable", file=sys.stderr)
        return 2
    pos_cpu, tri_cpu = load_production_mesh()
    pos, tri = pos_cpu.cuda(), tri_cpu.cuda()
    torch.cuda.synchronize()

    report = {
        "schema": 1,
        "gpu": torch.cuda.get_device_name(0),
        "backend": raster.status()["backend"],
        "library": raster.status()["library"],
        "mesh": str(MESH.relative_to(ROOT)),
        "faces": int(tri.shape[0]),
        "vertices": int(pos.shape[1]),
        "stages": [],
        "input_upload_mb": (pos_cpu.numel() + tri_cpu.numel()) * 4 / 1e6,
        "host_copy_calls_in_wrapper": sum(
            needle in Path(raster.__file__).read_text(encoding="utf-8")
            for needle in (".cpu(", ".numpy(", "numpy()")
        ),
    }

    for size in (1024, 2048):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        rast_cpu, _ = _rasterize_cpu(pos_cpu, tri_cpu, (size, size))
        cpu_s = time.perf_counter() - t0

        # Warm up allocation/caches, then time the two HIP kernels separately.
        raster.rasterize(None, pos, tri, [size, size])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        gpu_runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            rast_gpu, db = raster.rasterize(None, pos, tri, [size, size])
            torch.cuda.synchronize()
            gpu_runs.append(time.perf_counter() - t0)
        peak_vram = torch.cuda.max_memory_allocated()
        _, _, stages = raster.rasterize_with_stats(pos, tri, [size, size])

        equal = torch.equal(rast_cpu.cuda(), rast_gpu)
        finite = bool(torch.isfinite(rast_gpu).all())
        row = {
            "resolution": size,
            "cpu_seconds": cpu_s,
            "gpu_wall_seconds_min": min(gpu_runs),
            "gpu_wall_seconds_median": sorted(gpu_runs)[len(gpu_runs) // 2],
            "speedup": cpu_s / min(gpu_runs),
            "depth_kernel_ms": stages["depth_kernel_ms"],
            "decode_kernel_ms": stages["decode_kernel_ms"],
            "total_kernel_ms": stages["total_kernel_ms"],
            "peak_vram_mb": peak_vram / 1e6,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "valid_texels": int((rast_gpu[..., 3] > 0).sum()),
            "bit_exact_cpu_gpu": equal,
            "finite": finite,
            "db_all_zero": int(db.count_nonzero()) == 0,
        }
        report["stages"].append(row)
        print(json.dumps(row, indent=2), flush=True)
        if not (equal and finite and row["db_all_zero"]):
            return 1

    report["gpu_status"] = raster.status()
    report["stable_10_runs"] = all(
        torch.equal(raster.rasterize(None, pos, tri, [256, 256])[0],
                    raster.rasterize(None, pos, tri, [256, 256])[0])
        for _ in range(10)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0 if report["stable_10_runs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
