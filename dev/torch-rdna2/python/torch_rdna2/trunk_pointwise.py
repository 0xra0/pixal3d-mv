# SPDX-License-Identifier: MIT
"""BF16 pointwise fusions with the same rounding boundaries as eager PyTorch."""
import ctypes
from functools import cache
from pathlib import Path

import torch


@cache
def load_trunk_pointwise():
    path = Path(__file__).parent / "_lib/librdna2_trunk_pointwise.so"
    if not path.is_file():
        raise RuntimeError("Build the trunk pointwise library using dev/torch-rdna2/scripts/build_trunk_pointwise.py")
    launch = ctypes.CDLL(str(path)).rdna2_trunk_pointwise_launch
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    launch.argtypes = [ptr, ptr, ptr, ptr, integer, integer, integer, ptr]
    launch.restype = integer
    return launch


def trunk_pointwise(x, multiplier, addend, *, residual):
    """Evaluate a broadcast affine or gated residual on contiguous BF16 tensors."""
    operands = (x, multiplier, addend)
    if (not torch.version.hip or not x.is_cuda or not torch.is_inference_mode_enabled()
            or x.ndim != 2 or not x.numel() or x.shape[1] % 2 or x.numel() >= 2**31
            or multiplier.shape != (1, x.shape[1]) or addend.shape != (x.shape if residual else multiplier.shape)
            or any(t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous() for t in operands)):
        raise ValueError("Trunk pointwise expects contiguous BF16 ROCm inference operands and one modulation row")
    launch = load_trunk_pointwise()
    output = torch.empty_like(x)
    with torch.cuda.device(x.device):
        status = launch(x.data_ptr(), multiplier.data_ptr(), addend.data_ptr(), output.data_ptr(),
                        x.numel(), x.shape[1], residual, torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError(f"Trunk pointwise HIP launch failed with status {status}")
    return output
