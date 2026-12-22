#!/usr/bin/env python3
"""Measure the production sparse voxelization path without reference buffers."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev" / "torch-rdna2" / "python"))
from torch_rdna2 import voxelize as hip  # noqa: E402

MESH = ROOT / "output" / "Miku" / "axe512" / "textured_mesh.glb"
OUT = ROOT / ".benchmarks" / "phase2_voxelizer_sparse_only.json"


def main() -> int:
    mesh = trimesh.load(str(MESH), force="mesh")
    v = torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda")
    f = torch.tensor(mesh.faces, dtype=torch.int32, device="cuda")
    lo, hi = v.amin(0), v.amax(0)
    v = (v - (lo + hi) / 2) * (1.9 / (hi - lo).max())
    report = {"gpu": torch.cuda.get_device_name(0), "faces": int(len(f)), "stages": []}
    for dim in (512, 1024, 1536):
        hip.voxelize_patches(v, f, dim, 8, len(f))  # warmup
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        coords = hip.voxelize_patches(v, f, dim, 8, len(f))
        torch.cuda.synchronize()
        row = {
            "resolution": dim,
            "seconds": time.perf_counter() - t0,
            "coords": int(coords.shape[0]),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6,
            "host_syncs": hip.status()["host_syncs"],
        }
        report["stages"].append(row)
        print(json.dumps(row), flush=True)
        del coords
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
