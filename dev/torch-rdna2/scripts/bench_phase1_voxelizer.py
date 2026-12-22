#!/usr/bin/env python3
"""Phase 1 audit: profile the remaining pure-PyTorch D3D-V3 voxelizer on GPU.

This is an audit harness, not a GPU port.  It times `cudavoxelize_torch.voxelize`
at production resolutions on a real coarse mesh and records host sync points.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev" / "d3dv3"))
from cudavoxelize_torch import voxelize  # noqa: E402

MESH = ROOT / "output" / "Miku" / "axe512" / "textured_mesh.glb"
OUT = ROOT / ".benchmarks" / "phase1_voxelizer_profile.json"


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: ROCm GPU unavailable", file=sys.stderr)
        return 2
    mesh = trimesh.load(str(MESH), force="mesh")
    v = torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda")
    f = torch.tensor(mesh.faces, dtype=torch.int32, device="cuda")
    lo, hi = v.amin(0), v.amax(0)
    v = (v - (lo + hi) / 2) * (1.9 / (hi - lo).max())
    report = {
        "schema": 1,
        "gpu": torch.cuda.get_device_name(0),
        "mesh": str(MESH.relative_to(ROOT)),
        "faces": int(len(f)),
        "backend": "cudavoxelize_torch (pure PyTorch, not a native HIP kernel)",
        "known_host_syncs": ["i0.cpu()", "i1.cpu()", "tolist()", "nonzero().item()"],
        "stages": [],
    }
    for dim in (512, 1024, 1536):
        voxel = torch.zeros(dim ** 3, device="cuda", dtype=torch.bool)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        voxelize(v, f, voxel, len(f), dim, 8.0)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        # Counting a 1536^3 bool grid allocates another multi-GB temporary;
        # the audit only needs the production resolution timing here.
        row = {"resolution": dim, "seconds": dt, "voxel_bytes": voxel.numel()}
        report["stages"].append(row)
        print(json.dumps(row), flush=True)
        del voxel
        torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
