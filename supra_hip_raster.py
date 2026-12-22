"""GPU UV rasterization for SUPRA-Tex on AMD RDNA2 (gfx1030).

The nvdiffrast extension installed on this ROCm rig rasterizes nothing: its
``rasterize()`` output has an all-zero alpha channel.  That is invisible to the
flow model (which produces healthy material volumes) but makes texture baking in
``supratex.inference.mesh_export.to_glb`` sample zero pixels, silently exporting
a black atlas.

The primary replacement is the torch-rdna2 Wave32 HIP kernel, which writes the
same four-channel raster buffer entirely on the GPU (no Python triangle walk,
no device->host copies).  A NumPy triangle walk remains only as an explicitly
opt-in fallback for validating the kernel; production runs reject it unless
``PA_SUPRA_CPU_RASTER=1`` is set.
"""
from __future__ import annotations

import os

import numpy as np
import torch


def _rasterize_cpu(pos: torch.Tensor, tri: torch.Tensor, resolution) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterize one batch of clip-space triangles into an nvdiffrast-style buffer."""
    height, width = int(resolution[0]), int(resolution[1])
    if pos.ndim == 3 and pos.shape[0] != 1:
        raise NotImplementedError("CPU fallback handles one image per call")
    rast = np.zeros((1, height, width, 4), dtype=np.float32)
    db = np.zeros((1, height, width, 4), dtype=np.float32)
    p = pos.detach()[0] if pos.ndim == 3 else pos.detach()
    vertices = p.cpu().numpy().astype(np.float64)
    triangles = tri.detach().cpu().numpy().astype(np.int64)
    w = vertices[:, 3:4]
    sx = (vertices[:, 0:1] / w * 0.5 + 0.5) * width - 0.5
    sy = (0.5 - vertices[:, 1:2] / w * 0.5) * height - 0.5
    depth = vertices[:, 2:3] / w

    for face_id, (i0, i1, i2) in enumerate(triangles):
        ax, ay = sx[i0, 0], sy[i0, 0]
        bx, by = sx[i1, 0], sy[i1, 0]
        cx, cy = sx[i2, 0], sy[i2, 0]
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-12:
            continue
        x0 = max(int(np.floor(min(ax, bx, cx))), 0)
        x1 = min(int(np.ceil(max(ax, bx, cx))) + 1, width)
        y0 = max(int(np.floor(min(ay, by, cy))), 0)
        y1 = min(int(np.ceil(max(ay, by, cy))) + 1, height)
        if x0 >= x1 or y0 >= y1:
            continue
        py, px = np.mgrid[y0:y1, x0:x1]
        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denominator
        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denominator
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w0 + w1 <= 1 + 1e-6)
        tile = rast[0, y0:y1, x0:x1]
        z = depth[i0, 0] * w0 + depth[i1, 0] * w1 + depth[i2, 0] * (1 - w0 - w1)
        write = inside & ((tile[..., 3] == 0) | (z < tile[..., 2]))
        np.copyto(tile[..., 0], w0, where=write)
        np.copyto(tile[..., 1], w1, where=write)
        np.copyto(tile[..., 2], z, where=write)
        np.copyto(tile[..., 3], face_id + 1, where=write)

    device = pos.device
    return (torch.from_numpy(rast).to(device), torch.from_numpy(db).to(device))


class SupraRasterBackendError(RuntimeError):
    """Raised when no validated GPU rasterizer is available for production."""


def install_fallback(force: bool = False, *, allow_cpu: bool | None = None) -> bool:
    """Install a working nvdiffrast rasterize() replacement.

    The GPU path is always preferred and is mandatory in production.  CPU
    rasterization is opt-in via ``PA_SUPRA_CPU_RASTER=1`` or allow_cpu=True and
    is reported loudly; it exists only as a documented lightweight fallback for
    numerically comparing the HIP kernel.
    """
    import nvdiffrast.torch as dr

    if getattr(dr, "_supra_gpu_rasterize", False):
        return True

    if not force:
        context = dr.RasterizeCudaContext()
        quad = torch.tensor([[-1., -1., 0., 1.], [1., -1., 0., 1.],
                             [-1., 1., 0., 1.], [1., 1., 0., 1.]], device="cuda")
        tri = torch.tensor([[0, 1, 2], [1, 3, 2]], device="cuda", dtype=torch.int32)
        probe, _ = dr.rasterize(context, quad.unsqueeze(0), tri, resolution=[8, 8])
        if int((probe[..., 3] > 0).sum()) > 0:
            return False

    from torch_rdna2 import raster

    if raster.available():
        dr.rasterize = raster.rasterize
        dr._supra_gpu_rasterize = True
        dr._supra_cpu_rasterize = False
        print("[supra] HIP nvdiffrast rasterizer returns an empty buffer; "
              "using torch-rdna2 Wave32 GPU UV rasterizer on gfx1030", flush=True)
        backend_report()
        return True

    if allow_cpu is None:
        allow_cpu = os.environ.get("PA_SUPRA_CPU_RASTER") == "1"
    if not allow_cpu:
        raise SupraRasterBackendError(
            "no working GPU UV rasterizer: build dev/torch-rdna2 with "
            "scripts/build_raster.py; set PA_SUPRA_CPU_RASTER=1 only for an "
            "explicit CPU fallback"
        )

    def rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True):
        return _rasterize_cpu(pos, tri, resolution)

    dr.rasterize = rasterize
    dr._supra_gpu_rasterize = False
    dr._supra_cpu_rasterize = True
    print("[supra] EXPLICIT CPU fallback: UV rasterization runs on the host", flush=True)
    return True


def backend_report() -> dict:
    """Return and print the active rasterization backend (GPU evidence)."""
    import nvdiffrast.torch as dr

    from torch_rdna2 import raster

    info = {
        "active": "gpu" if getattr(dr, "_supra_gpu_rasterize", False) else
                  ("cpu" if getattr(dr, "_supra_cpu_rasterize", False) else "upstream"),
        "hip": raster.status(),
    }
    print(f"[supra] raster backend={info['active']} "
          f"implementation={info['hip']['backend']} "
          f"calls={info['hip']['calls']} device={info['hip']['last_device']}", flush=True)
    return info
