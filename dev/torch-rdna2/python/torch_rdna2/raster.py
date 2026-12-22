# SPDX-License-Identifier: MIT
"""GPU UV rasterizer for SUPRA-Tex on AMD RDNA2 (gfx1030).

The local HIP nvdiffrast build writes an all-zero alpha channel, so SUPRA-Tex
texture baking used a Python/NumPy triangle walk.  This module calls the
torch-rdna2 Wave32 HIP kernel directly: vertices, triangles, depth buffer and
raster output all stay on the GPU, with one HIP stream and no host sync.

Build once with ``python dev/torch-rdna2/scripts/build_raster.py``.  Missing
library or a non-CUDA tensor raises an explicit error; there is no silent CPU
fallback here.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import torch

_LIB: Any = None
_STATUS: dict[str, Any] = {
    "backend": "torch_rdna2.hip_raster_gfx1030",
    "library": None,
    "wavefront_size": None,
    "calls": 0,
    "last_faces": 0,
    "last_resolution": None,
    "last_device": None,
}


class HipRasterError(RuntimeError):
    """Raised when the native GPU rasterizer cannot execute."""


def _library() -> Any:
    global _LIB
    if _LIB is not None:
        return _LIB
    path = Path(__file__).resolve().parent / "_lib" / "librdna2_raster.so"
    if not path.is_file():
        raise HipRasterError(
            f"missing {path}; build it with python dev/torch-rdna2/scripts/build_raster.py"
        )
    lib = ctypes.CDLL(str(path))
    depth_args = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    combined_args = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    decode_args = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.rdna2_uv_raster_launch.argtypes = combined_args
    lib.rdna2_uv_raster_depth_launch.argtypes = depth_args
    lib.rdna2_uv_raster_decode_launch.argtypes = decode_args
    for name in ("rdna2_uv_raster_launch", "rdna2_uv_raster_depth_launch",
                 "rdna2_uv_raster_decode_launch"):
        getattr(lib, name).restype = ctypes.c_int
    lib.rdna2_uv_raster_version.argtypes = []
    lib.rdna2_uv_raster_version.restype = ctypes.c_int
    lib.rdna2_uv_raster_wave_size.argtypes = []
    lib.rdna2_uv_raster_wave_size.restype = ctypes.c_int
    if lib.rdna2_uv_raster_version() != 1:
        raise HipRasterError("unexpected librdna2_raster.so ABI version")
    _STATUS["library"] = str(path)
    _STATUS["wavefront_size"] = lib.rdna2_uv_raster_wave_size()
    _LIB = lib
    return lib


def available() -> bool:
    try:
        _library()
        return True
    except (OSError, HipRasterError):
        return False


def status() -> dict[str, Any]:
    return dict(_STATUS)


def reset_stats() -> None:
    _STATUS["calls"] = 0
    _STATUS["last_faces"] = 0
    _STATUS["last_resolution"] = None
    _STATUS["last_device"] = None


def _prepare(pos: torch.Tensor, tri: torch.Tensor, resolution: Any) -> tuple:
    if isinstance(resolution, (list, tuple)):
        height, width = int(resolution[0]), int(resolution[1])
    else:
        height = width = int(resolution)
    if pos.ndim != 3 or pos.shape[0] != 1 or pos.shape[2] != 4:
        raise ValueError(f"HIP rasterizer expects pos [1, V, 4], got {tuple(pos.shape)}")
    if pos.device.type != "cuda":
        raise HipRasterError("HIP rasterizer requires CUDA/ROCm tensors; CPU input rejected")
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError(f"HIP rasterizer expects tri [F, 3], got {tuple(tri.shape)}")
    if tri.device != pos.device:
        raise HipRasterError("tri must be on the same GPU as pos")
    verts = pos.contiguous().float()
    faces = tri.contiguous().to(torch.int32)
    ntri = int(faces.shape[0])
    # -1 is all-ones in two's complement, i.e. UINT64_MAX in the kernel.
    keys = torch.full((height * width,), -1, dtype=torch.int64, device=verts.device)
    rast = torch.empty((1, height, width, 4), dtype=torch.float32, device=verts.device)
    db = torch.zeros((1, height, width, 4), dtype=torch.float32, device=verts.device)
    return verts, faces, ntri, height, width, keys, rast, db


def _record(ntri: int, height: int, width: int, device: torch.device) -> None:
    _STATUS["calls"] += 1
    _STATUS["last_faces"] = ntri
    _STATUS["last_resolution"] = (height, width)
    _STATUS["last_device"] = str(device)


def rasterize(glctx: Any, pos: torch.Tensor, tri: torch.Tensor, resolution: Any,
              ranges: Any = None, grad_db: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """nvdiffrast-compatible rasterize() replacement backed by the HIP kernel.

    Returns ``(rast, db)`` with rast [1, H, W, 4] in nvdiffrast's channel order
    (barycentric w0/w1, z/w, 1-based face id) and a zero db buffer.
    """
    if ranges is not None:
        raise NotImplementedError("ranges are not used by SUPRA-Tex baking")
    verts, faces, ntri, height, width, keys, rast, db = _prepare(pos, tri, resolution)
    stream = torch.cuda.current_stream(verts.device).cuda_stream
    rc = _library().rdna2_uv_raster_launch(
        verts.data_ptr(), faces.data_ptr(), ntri, width, height,
        keys.data_ptr(), rast.data_ptr(), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise HipRasterError(f"librdna2_raster launch failed with HIP error {rc}")
    _record(ntri, height, width, verts.device)
    return rast, db


def rasterize_with_stats(pos: torch.Tensor, tri: torch.Tensor, resolution: Any) -> tuple:
    """Same output as rasterize(), plus per-kernel GPU timings for validation."""
    verts, faces, ntri, height, width, keys, rast, db = _prepare(pos, tri, resolution)
    lib = _library()
    stream = torch.cuda.current_stream(verts.device).cuda_stream
    stream_p = ctypes.c_void_p(stream)
    start = torch.cuda.Event(enable_timing=True)
    mid = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    rc = lib.rdna2_uv_raster_depth_launch(
        verts.data_ptr(), faces.data_ptr(), ntri, width, height,
        keys.data_ptr(), stream_p,
    )
    if rc != 0:
        raise HipRasterError(f"depth kernel failed with HIP error {rc}")
    mid.record()
    rc = lib.rdna2_uv_raster_decode_launch(
        verts.data_ptr(), faces.data_ptr(), width, height,
        keys.data_ptr(), rast.data_ptr(), stream_p,
    )
    if rc != 0:
        raise HipRasterError(f"decode kernel failed with HIP error {rc}")
    end.record()
    torch.cuda.synchronize(verts.device)
    _record(ntri, height, width, verts.device)
    stats = {
        "depth_kernel_ms": start.elapsed_time(mid),
        "decode_kernel_ms": mid.elapsed_time(end),
        "total_kernel_ms": start.elapsed_time(end),
    }
    return rast, db, stats
