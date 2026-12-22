#!/usr/bin/env python3
"""Validate the native gfx1030 voxelizer against the pure-PyTorch reference.

Uses the same real production mesh and resolutions as the Phase 1 baseline
(.benchmarks/phase1_voxelizer_profile.json).  Reports occupancy agreement,
missing/extra voxels, patch-coordinate agreement, timings, peak VRAM, host
synchronizations and repeated-run stability.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

import torch
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev" / "d3dv3"))
sys.path.insert(0, str(ROOT / "dev" / "torch-rdna2" / "python"))

from cudavoxelize_reference import voxelize as reference_voxelize  # noqa: E402
from torch_rdna2 import voxelize as hip  # noqa: E402

MESH = ROOT / "output" / "Miku" / "axe512" / "textured_mesh.glb"
PATCH_SIZE = 8
RESOLUTIONS = tuple(int(x) for x in sys.argv[1:]) or (512, 1024, 1536)
SUFFIX = "" if len(sys.argv) == 1 else "_" + "_".join(str(x) for x in sys.argv[1:])
OUT = ROOT / ".benchmarks" / f"phase2_voxelizer_validation{SUFFIX}.json"


def reference_patches(voxel, dim, patch_size):
    grid = dim // patch_size
    occupied = torch.zeros(grid ** 3, device=voxel.device, dtype=torch.bool)
    for start in range(0, dim, 128):
        points = voxel.view(dim, dim, dim)[start:start + 128].nonzero()
        points[:, 0] += start
        lo = points // patch_size
        hi = (points + 1).clamp_max_(dim - 1) // patch_size
        for x, y, z in product((lo, hi), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
    coords = occupied.view(grid, grid, grid).nonzero()
    return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)


def occupancy_counts(ref, got, chunk=1 << 24):
    """Chunked comparison; full-tensor bool ops allocate >16 GB at 1536^3."""
    missing = extra = occupied = 0
    for start in range(0, ref.numel(), chunk):
        a = ref[start:start + chunk]
        b = got[start:start + chunk]
        missing += int(torch.count_nonzero(a & ~b))
        extra += int(torch.count_nonzero(b & ~a))
        occupied += int(torch.count_nonzero(b))
    return missing, extra, occupied


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main() -> int:
    if not torch.cuda.is_available() or not hip.available():
        print("FAIL: ROCm GPU or librdna2_voxelize.so unavailable", file=sys.stderr)
        return 2
    mesh = trimesh.load(str(MESH), force="mesh")
    v = torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda")
    f = torch.tensor(mesh.faces, dtype=torch.int32, device="cuda")
    lo, hi = v.amin(0), v.amax(0)
    v = (v - (lo + hi) / 2) * (1.9 / (hi - lo).max())
    report = {
        "schema": 1,
        "gpu": torch.cuda.get_device_name(0),
        "wavefront_size": hip.status()["wavefront_size"],
        "backend": hip.status()["backend"],
        "mesh": str(MESH.relative_to(ROOT)),
        "faces": int(len(f)),
        "baseline": json.loads((ROOT / ".benchmarks" / "phase1_voxelizer_profile.json").read_text()),
        "stages": [],
    }

    for dim in RESOLUTIONS:
        print(f"[voxel] dim={dim}", flush=True)
        ref_dense = torch.zeros(dim ** 3, dtype=torch.bool, device="cuda")
        _, ref_s = timed(lambda: reference_voxelize(v, f, ref_dense, len(f), dim))
        ref_patches = reference_patches(ref_dense, dim, PATCH_SIZE)

        hip.reset_stats()
        torch.cuda.reset_peak_memory_stats()
        gpu_dense = torch.zeros(dim ** 3, dtype=torch.bool, device="cuda")
        _, gpu_s = timed(lambda: hip.voxelize_dense(v, f, gpu_dense, len(f), dim))
        peak_dense = torch.cuda.max_memory_allocated()
        missing, extra, occupied = occupancy_counts(ref_dense, gpu_dense)

        del gpu_dense, ref_dense  # sparse peak must not include comparison buffers
        torch.cuda.empty_cache()
        allocated_before_sparse = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        gpu_patches, patch_s = timed(lambda: hip.voxelize_patches(v, f, dim, PATCH_SIZE, len(f)))
        peak_sparse = torch.cuda.max_memory_allocated()
        patch_equal = torch.equal(ref_patches, gpu_patches)

        _, stats = hip.voxelize_with_stats(v, f, dim, len(f))
        bitsets = []
        for _ in range(5):
            bitsets.append(hip.voxelize_bitset(v, f, dim, len(f)))
        stable = all(torch.equal(bitsets[0], b) for b in bitsets[1:])
        status = hip.status()
        row = {
            "resolution": dim,
            "reference_seconds": ref_s,
            "gpu_dense_seconds": gpu_s,
            "gpu_sparse_patch_seconds": patch_s,
            "speedup_dense": ref_s / gpu_s,
            "speedup_sparse_patch": ref_s / patch_s,
            "prepare_kernel_ms": stats["prepare_kernel_ms"],
            "sat_kernel_ms": stats["sat_kernel_ms"],
            "total_kernel_ms": stats["total_kernel_ms"],
            "work_items": stats["work_items"],
            "occupied_voxels": occupied,
            "missing_voxels": missing,
            "extra_voxels": extra,
            "occupancy_exact": missing == 0 and extra == 0,
            "patch_coords_exact": patch_equal,
            "reference_patch_count": int(ref_patches.shape[0]),
            "gpu_patch_count": int(gpu_patches.shape[0]),
            "peak_vram_dense_mb": peak_dense / 1e6,
            "allocated_before_sparse_mb": allocated_before_sparse / 1e6,
            "peak_vram_sparse_mb": peak_sparse / 1e6,
            "host_syncs": status["host_syncs"],
            "stable_5_runs": stable,
        }
        report["stages"].append(row)
        print(json.dumps(row, indent=2), flush=True)
        del ref_patches, gpu_patches, bitsets
        torch.cuda.empty_cache()
        if not (row["occupancy_exact"] and row["patch_coords_exact"] and stable):
            return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
