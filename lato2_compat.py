"""ROCm compatibility shim for LATO.2's sparse-convolution backend.

LATO.2 imports ``spconv.pytorch``. Upstream's CUDA wheels cannot be used on
gfx1030, so setup installs the HIP port from ZJLi2013/spconv_rocm. That port
JIT-compiles its HIP kernels through ``torch.utils.cpp_extension.load()``;
with this rig's torch 2.12 + mixed ROCm 7.2/10.2 install, the default include
paths miss both the torch headers and hipblaslt. Install this shim before any
spconv/LATO.2 import so those JIT builds succeed.

Run as a module to print the paths used (diagnostics only): python lato2_compat.py
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path


def _scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    """Minimal torch_scatter.scatter_mean replacement used by LATO.2's PointNet."""
    import torch

    source = src.movedim(dim, -1)
    indices = index.movedim(dim, -1) if index.ndim == source.ndim else index
    if indices.ndim == source.ndim - 1:
        indices = indices.unsqueeze(-2)
    indices = indices.long().expand_as(source)
    size = int(dim_size or (out.shape[dim] if out is not None else
                            (indices.max().item() + 1 if indices.numel() else 0)))
    shape = (*source.shape[:-1], size)
    totals = source.new_zeros(shape).scatter_add_(-1, indices, source)
    counts = source.new_zeros(shape).scatter_add_(
        -1, indices, torch.ones_like(source)
    ).clamp_min_(1)
    result = (totals / counts).movedim(-1, dim)
    if out is not None:
        out.copy_(result)
        return out
    return result


def install_scatter() -> bool:
    """Register a torch_scatter shim if the real CUDA-only package is absent."""
    try:
        import torch_scatter  # noqa: F401
        return False
    except ImportError:
        pass
    module = types.ModuleType("torch_scatter")
    module.scatter_mean = _scatter_mean
    sys.modules["torch_scatter"] = module
    return True


def install() -> list[str]:
    """Patch cpp_extension include paths and return the added directories."""
    # /opt/rocm is the ROCm install that ships hipcc on this rig.
    os.environ.setdefault("ROCM_HOME", "/opt/rocm")

    import torch  # noqa: F401  (import after ROCM_HOME is set)
    import torch.utils.cpp_extension as ce

    extra = [str(Path(torch.__file__).parent / "include")]
    # /opt/rocm provides hipcc + hip_runtime.h; ROCm 7.2 provides the
    # hipblaslt headers used by this torch build. Both are needed at once.
    for directory in ("/opt/rocm/include", "/opt/rocm-7.2.0/include"):
        if Path(directory).is_dir():
            extra.append(directory)
    if getattr(ce, "_lato2_include_patch", False):
        return extra

    original = ce.include_paths

    def include_paths(device_type: str = "cpu", torch_include_dirs: bool = True):
        paths = list(original(device_type, torch_include_dirs))
        for directory in extra:
            if directory not in paths:
                paths.append(directory)
        return paths

    ce.include_paths = include_paths
    ce._lato2_include_patch = True
    install_scatter()
    return extra


if __name__ == "__main__":
    print("LATO.2 include paths:", install())
