#!/usr/bin/env python3
"""Profile the Direct3D-V3 CPU hole-filling path on real production meshes."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import trimesh

ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT / "dev" / "d3dv3" / "Direct3D-V3"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "dev" / "d3dv3"))

from direct3d.utils import fill_holes  # noqa: E402
from direct3d.utils import rocm_shim  # noqa: E402

MESHES = [
    Path("/mnt/ssd/ComfyUI/output/3D/lantern_d3dv3.glb"),
    Path("/mnt/ssd/ComfyUI/output/3D/phase2vox_d3dv3.glb"),
]
OUT = ROOT / ".benchmarks" / "phase3_fill_holes_profile.json"


def profile(mesh_path):
    mesh = trimesh.load(str(mesh_path), force="mesh")
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda")
    faces = torch.tensor(mesh.faces, dtype=torch.int64, device="cuda")
    n = len(vertices)
    t0 = time.perf_counter()
    edges, unique, counts, first = fill_holes._group_edges(faces, n)
    face_ids = first[counts == 1] % len(faces)
    ids, number = torch.unique(face_ids, return_counts=True)
    keep = torch.ones(len(faces), device=faces.device, dtype=torch.bool)
    keep[ids[number == 2]] = False
    keep[first[counts > 2] % len(faces)] = False
    if not keep.all():
        faces2 = faces[keep]
        if len(faces2):
            edges, unique, counts, first = fill_holes._group_edges(faces2, n)
        faces = faces2
    boundary = first[counts == 1]
    _, inverse, c2 = torch.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[c2[inverse] < 3]][:, [1, 0]]
    unique_edges = torch.stack((unique // n, unique % n), dim=1)
    torch.cuda.synchronize()
    topology_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    v_cpu = vertices.detach().cpu().double().numpy()
    be_cpu = boundary_edges.detach().cpu().int().numpy()
    ue_cpu = unique_edges.detach().cpu().int().numpy()
    f_cpu = faces.int().cpu().numpy()
    torch.cuda.synchronize()
    transfer_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    loops = rocm_shim._boundary_loops(be_cpu)
    loop_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = []
    sizes = []
    for loop in loops:
        sizes.append(len(loop))
        pts = v_cpu[loop]
        center = pts.mean(axis=0)
        q = pts - center
        _, _, vh = __import__("numpy").linalg.svd(q, full_matrices=False)
        verts2d = q @ vh[:2].T
        out.extend(rocm_shim._triangulate_loop_earclip(loop, verts2d))
    earclip_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    filled = torch.tensor(out, dtype=torch.int32) if out else torch.zeros(0, 3, dtype=torch.int32)
    result = torch.cat((faces, filled.to(device=faces.device, dtype=faces.dtype))) if filled.numel() else faces
    torch.cuda.synchronize()
    cat_s = time.perf_counter() - t0

    return {
        "mesh": str(mesh_path),
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "boundary_edges": int(len(boundary_edges)),
        "loops": len(loops),
        "max_loop_size": max(sizes) if sizes else 0,
        "median_loop_size": sorted(sizes)[len(sizes) // 2] if sizes else 0,
        "triangles_added": len(out),
        "topology_gpu_seconds": topology_s,
        "host_transfer_seconds": transfer_s,
        "loop_id_seconds": loop_s,
        "svd_earclip_seconds": earclip_s,
        "cat_seconds": cat_s,
        "total_seconds": topology_s + transfer_s + loop_s + earclip_s + cat_s,
        "result_faces": int(len(result)),
    }


def main():
    report = {"gpu": torch.cuda.get_device_name(0), "meshes": []}
    for path in MESHES:
        if not path.is_file():
            continue
        row = profile(path)
        report["meshes"].append(row)
        print(json.dumps(row, indent=2), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
