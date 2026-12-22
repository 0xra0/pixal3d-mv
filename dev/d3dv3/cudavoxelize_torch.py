"""GPU voxelization backend for Direct3D-V3 (replaces the pure-PyTorch port).

The original pure-PyTorch implementation is preserved as
``cudavoxelize_reference.py`` for numerical validation only; production calls
the native gfx1030 HIP operator in ``torch_rdna2.voxelize``.

API matches the cudavoxelize pybind wrapper:
    voxelize(vertices, faces, voxel, numTriangles, DIM, threshold)

``voxelize_patches`` is the sparse GPU-resident path used by the D3D-V3
production runner: it returns occupied patch coordinates without ever
materializing a DIM^3 dense bool grid.
"""
from __future__ import annotations

from torch_rdna2 import voxelize as hip_voxelize


class D3DV3VoxelBackendError(RuntimeError):
    """Raised when the required gfx1030 voxelizer is unavailable."""


if not hip_voxelize.available():
    raise D3DV3VoxelBackendError(
        "librdna2_voxelize.so is missing; run "
        "python dev/torch-rdna2/scripts/build_voxelizer.py"
    )


def voxelize(vertices, faces, voxel, numTriangles, DIM=512, threshold=8.0):
    """Fill the legacy dense bool voxel grid. No CPU fallback."""
    return hip_voxelize.voxelize_dense(vertices, faces, voxel, numTriangles, DIM, threshold)


def voxelize_patches(vertices, faces, resolution, patch_size, numTriangles=None):
    """Return D3D-V3 patch coordinates [N, 4] from the sparse bitset path."""
    return hip_voxelize.voxelize_patches(vertices, faces, resolution, patch_size, numTriangles)


def voxelize_bitset(vertices, faces, DIM, numTriangles=None):
    """Return the GPU-resident 1-bit-per-voxel occupancy bitset."""
    return hip_voxelize.voxelize_bitset(vertices, faces, DIM, numTriangles)


def backend_report() -> dict:
    info = hip_voxelize.status()
    print(f"[d3dv3] voxel backend={info['backend']} device={info['last_device']} "
          f"dim={info['last_dim']} faces={info['last_faces']} "
          f"work_items={info['last_work_items']} wavefront={info['wavefront_size']} "
          f"host_syncs={info['host_syncs']}", flush=True)
    return info
