# SPDX-License-Identifier: MIT
"""Native gfx1030 triangle/voxel SAT voxelizer for Direct3D-V3.

Replaces the pure-PyTorch implementation in dev/d3dv3/cudavoxelize_torch.py.
Occupancy is held GPU-resident in a 1-bit-per-voxel bitset; no per-triangle
AABBs or candidate counts are copied to the host.  The only host read is one
small overflow/error flag (and, when patch coordinates are requested, the
final coordinate shape from nonzero(), which is unavoidable in PyTorch).

Build once with ``python dev/torch-rdna2/scripts/build_voxelizer.py``.  Missing
library or non-GPU tensors raise HipVoxelizeError; there is no silent CPU path.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import torch

_LIB: Any = None
_STATUS: dict[str, Any] = {
    "backend": "torch_rdna2.hip_voxelize_gfx1030",
    "library": None,
    "wavefront_size": None,
    "calls": 0,
    "last_dim": None,
    "last_faces": 0,
    "last_work_items": 0,
    "last_device": None,
    "host_syncs": 0,
}


class HipVoxelizeError(RuntimeError):
    """Raised when the native voxelizer cannot be used or fails."""


def _library() -> Any:
    global _LIB
    if _LIB is not None:
        return _LIB
    path = Path(__file__).resolve().parent / "_lib" / "librdna2_voxelize.so"
    if not path.is_file():
        raise HipVoxelizeError(
            f"missing {path}; build with python dev/torch-rdna2/scripts/build_voxelizer.py"
        )
    lib = ctypes.CDLL(str(path))
    p, i = ctypes.c_void_p, ctypes.c_int
    signatures = {
        "rdna2_voxel_prepare_launch": [p, p, i, i, p, i, p, p, p],
        "rdna2_voxel_sat_launch": [p, p, p, p, i, i, p, p],
        "rdna2_voxelize_launch": [p, p, i, i, p, i, p, p, p, p],
        "rdna2_voxel_patch_launch": [p, i, i, p, i, i, p],
        "rdna2_bitset_to_dense_launch": [p, p, i, i, p],
    }
    for name, args in signatures.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = ctypes.c_int
    lib.rdna2_voxelize_version.argtypes = []
    lib.rdna2_voxelize_version.restype = ctypes.c_int
    lib.rdna2_voxelize_wave_size.argtypes = []
    lib.rdna2_voxelize_wave_size.restype = ctypes.c_int
    if lib.rdna2_voxelize_version() != 2:
        raise HipVoxelizeError("rebuild librdna2_voxelize.so with scripts/build_voxelizer.py")
    _STATUS["library"] = str(path)
    _STATUS["wavefront_size"] = lib.rdna2_voxelize_wave_size()
    _LIB = lib
    return lib


def available() -> bool:
    try:
        _library()
        return True
    except (OSError, HipVoxelizeError):
        return False


def status() -> dict[str, Any]:
    return dict(_STATUS)


def reset_stats() -> None:
    for key in ("calls", "last_dim", "last_faces", "last_work_items", "last_device", "host_syncs"):
        _STATUS[key] = 0 if key in ("calls", "last_faces", "last_work_items", "host_syncs") else None


def _prepare(vertices: torch.Tensor, faces: torch.Tensor, dim: int,
             num_triangles: int | None, work_factor: int) -> tuple:
    if vertices.device.type != "cuda":
        raise HipVoxelizeError("HIP voxelizer requires CUDA/ROCm tensors; CPU input rejected")
    if faces.device != vertices.device:
        raise HipVoxelizeError("vertices and faces must be on the same GPU")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype != torch.float32:
        raise ValueError(f"expected vertices [V, 3] float32, got {tuple(vertices.shape)} {vertices.dtype}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"expected faces [F, 3], got {tuple(faces.shape)}")
    if dim < 2:
        raise ValueError("dim must be >= 2")
    ntri = int(faces.shape[0]) if num_triangles is None else min(int(num_triangles), int(faces.shape[0]))
    if ntri < 0:
        raise ValueError("numTriangles must be non-negative")

    verts = vertices.contiguous()
    tris = faces.contiguous().to(torch.int32)
    words = (int(dim) ** 3 + 63) // 64
    bitset = torch.zeros(words, dtype=torch.int64, device=verts.device)
    max_work = max(1, ntri * int(work_factor) + 1024)
    work = torch.empty((max_work, 7), dtype=torch.int32, device=verts.device)
    work_count = torch.zeros(1, dtype=torch.int32, device=verts.device)
    error = torch.zeros(1, dtype=torch.int32, device=verts.device)
    return verts, tris, ntri, words, bitset, work, max_work, work_count, error


def _check(verts: torch.Tensor, error: torch.Tensor, work_count: torch.Tensor) -> int:
    torch.cuda.synchronize(verts.device)
    _STATUS["host_syncs"] += 1
    if int(error[0].item()):
        raise HipVoxelizeError("work-item overflow: increase work_factor or use a smaller mesh")
    return int(work_count[0].item())


def _record(verts: torch.Tensor, dim: int, ntri: int, work_items: int) -> None:
    _STATUS["calls"] += 1
    _STATUS["last_dim"] = int(dim)
    _STATUS["last_faces"] = int(ntri)
    _STATUS["last_work_items"] = int(work_items)
    _STATUS["last_device"] = str(verts.device)


def voxelize_bitset(vertices: torch.Tensor, faces: torch.Tensor, dim: int,
                    num_triangles: int | None = None, *, work_factor: int = 16) -> torch.Tensor:
    """Return the GPU-resident occupancy bitset [ceil(dim^3/64)] int64."""
    verts, tris, ntri, words, bitset, work, max_work, wc, err = _prepare(
        vertices, faces, dim, num_triangles, work_factor)
    stream = ctypes.c_void_p(torch.cuda.current_stream(verts.device).cuda_stream)
    rc = _library().rdna2_voxelize_launch(
        verts.data_ptr(), tris.data_ptr(), ntri, int(dim), work.data_ptr(), max_work,
        wc.data_ptr(), err.data_ptr(), bitset.data_ptr(), stream)
    if rc != 0:
        raise HipVoxelizeError(f"voxelize launch failed with HIP error {rc}")
    used = _check(verts, err, wc)
    _record(verts, dim, ntri, used)
    return bitset


def voxelize_dense(vertices: torch.Tensor, faces: torch.Tensor, voxel: torch.Tensor,
                   num_triangles: int | None = None, dim: int | None = None,
                   threshold: float = 8.0, *, work_factor: int = 16) -> torch.Tensor:
    """Drop-in replacement for cudavoxelize.voxelize (dense bool grid)."""
    if dim is None:
        dim = int(voxel.numel() ** (1 / 3) + 0.5) if voxel.ndim == 1 else int(voxel.shape[-1])
    flat = voxel.view(-1) if voxel.is_contiguous() else voxel.contiguous().view(-1)
    if flat.dtype != torch.bool:
        raise ValueError("voxel output must be bool")
    verts, tris, ntri, words, bitset, work, max_work, wc, err = _prepare(
        vertices, faces, dim, num_triangles, work_factor)
    stream = ctypes.c_void_p(torch.cuda.current_stream(verts.device).cuda_stream)
    lib = _library()
    rc = lib.rdna2_voxelize_launch(
        verts.data_ptr(), tris.data_ptr(), ntri, int(dim), work.data_ptr(), max_work,
        wc.data_ptr(), err.data_ptr(), bitset.data_ptr(), stream)
    if rc != 0:
        raise HipVoxelizeError(f"voxelize launch failed with HIP error {rc}")
    flat.zero_()
    blocks = (words + 255) // 256  # every bit word needs a thread at 1536^3
    rc = lib.rdna2_bitset_to_dense_launch(bitset.data_ptr(), flat.data_ptr(), words, blocks, stream)
    if rc != 0:
        raise HipVoxelizeError(f"bitset expansion failed with HIP error {rc}")
    used = _check(verts, err, wc)
    _record(verts, dim, ntri, used)
    return voxel


def voxelize_patches(vertices: torch.Tensor, faces: torch.Tensor, dim: int, patch_size: int,
                     num_triangles: int | None = None, *, work_factor: int = 16) -> torch.Tensor:
    """Return patch coords [N, 4] with the leading zero column used by D3D-V3.

    Start with one work item per face. When large AABBs need tiling,
    allocate the exact queue size, up to the caller's work factor.
    """
    if dim % patch_size:
        raise ValueError("patch_size must divide dim for Direct3D-V3 patches")
    if work_factor < 1:
        raise ValueError("work_factor must be at least 1")
    grid = int(dim) // int(patch_size)
    verts, tris, ntri, words, bitset, work, max_work, wc, err = _prepare(
        vertices, faces, dim, num_triangles, 1)
    patch_words = (grid ** 3 + 63) // 64
    patch_bits = torch.zeros(patch_words, dtype=torch.int64, device=verts.device)
    patch_dense = torch.zeros(grid ** 3, dtype=torch.bool, device=verts.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream(verts.device).cuda_stream)
    lib = _library()
    def launch(queue, capacity):
        rc = lib.rdna2_voxelize_launch(
            verts.data_ptr(), tris.data_ptr(), ntri, int(dim), queue.data_ptr(), capacity,
            wc.data_ptr(), err.data_ptr(), bitset.data_ptr(), stream)
        if rc != 0:
            raise HipVoxelizeError(f"voxelize launch failed with HIP error {rc}")

    launch(work, max_work)
    used = int(wc.item())
    _STATUS["host_syncs"] += 1
    if used > max_work:
        if used > ntri * int(work_factor) + 1024:
            raise HipVoxelizeError("work-item overflow: increase work_factor or use a smaller mesh")
        del work
        work = torch.empty((used, 7), dtype=torch.int32, device=verts.device)
        wc.zero_()
        err.zero_()
        launch(work, used)
    rc = lib.rdna2_voxel_patch_launch(
        bitset.data_ptr(), int(dim), int(patch_size), patch_bits.data_ptr(),
        patch_words, min(4096, max(256, (words + 255) // 256)), stream)
    if rc != 0:
        raise HipVoxelizeError(f"patch kernel failed with HIP error {rc}")
    rc = lib.rdna2_bitset_to_dense_launch(
        patch_bits.data_ptr(), patch_dense.data_ptr(), patch_words,
        (patch_words + 255) // 256, stream)
    if rc != 0:
        raise HipVoxelizeError(f"patch expansion failed with HIP error {rc}")
    coords = patch_dense.view(grid, grid, grid).nonzero()
    result = torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)
    _record(verts, dim, ntri, used)
    return result


def voxelize_with_stats(vertices: torch.Tensor, faces: torch.Tensor, dim: int,
                        num_triangles: int | None = None, *, work_factor: int = 16) -> tuple:
    """Return bitset plus per-kernel GPU timings for validation/benchmarks."""
    verts, tris, ntri, words, bitset, work, max_work, wc, err = _prepare(
        vertices, faces, dim, num_triangles, work_factor)
    lib = _library()
    stream = ctypes.c_void_p(torch.cuda.current_stream(verts.device).cuda_stream)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    events[0].record()
    rc = lib.rdna2_voxel_prepare_launch(
        verts.data_ptr(), tris.data_ptr(), ntri, int(dim), work.data_ptr(), max_work,
        wc.data_ptr(), err.data_ptr(), stream)
    if rc != 0:
        raise HipVoxelizeError(f"prepare kernel failed with HIP error {rc}")
    events[1].record()
    rc = lib.rdna2_voxel_sat_launch(
        verts.data_ptr(), tris.data_ptr(), work.data_ptr(), wc.data_ptr(),
        int(dim), max_work, bitset.data_ptr(), stream)
    if rc != 0:
        raise HipVoxelizeError(f"SAT kernel failed with HIP error {rc}")
    events[2].record()
    used = _check(verts, err, wc)
    _record(verts, dim, ntri, used)
    stats = {
        "prepare_kernel_ms": events[0].elapsed_time(events[1]),
        "sat_kernel_ms": events[1].elapsed_time(events[2]),
        "total_kernel_ms": events[0].elapsed_time(events[2]),
        "work_items": used,
    }
    return bitset, stats
