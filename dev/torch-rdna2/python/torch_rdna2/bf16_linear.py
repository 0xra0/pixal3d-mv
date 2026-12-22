# SPDX-License-Identifier: MIT
"""Experimental packed BF16 linear with FP32 accumulation on gfx1030."""
import ctypes
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F


def widened_bf16_linear(x, weight, bias=None):
    """Use rocBLAS SGEMM for a BF16 projection, with BF16 output.

    Widening exactly represents BF16 operands, including their exponent range.
    Bias is added in FP32 and the result is rounded to BF16 once. The SGEMM
    reduction tree can differ from BF16/FP32 GEMM, so outputs may differ at
    rounding boundaries. This path requires FP32 matmul precision `highest`.
    """
    tensors = (x, weight) if bias is None else (x, weight, bias)
    if not torch.version.hip or not x.is_cuda or not torch.is_inference_mode_enabled():
        raise ValueError("widened_bf16_linear requires ROCm inference mode")
    if any(t.dtype != torch.bfloat16 or t.device != x.device for t in tensors):
        raise ValueError("widened_bf16_linear requires BF16 tensors on one device")
    if torch.get_float32_matmul_precision() != "highest":
        raise ValueError("widened_bf16_linear requires highest FP32 matmul precision")
    with torch.autocast("cuda", enabled=False):
        return F.linear(x.float(), weight.float(), bias.float() if bias is not None else None).bfloat16()


@cache
def _launch():
    path = Path(__file__).parent / "_lib/librdna2_bf16_linear.so"
    library = ctypes.CDLL(str(path))
    fn = library.rdna2_bf16_linear_launch
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [ptr, ptr, ptr, ptr, integer, integer, integer, ptr]
    fn.restype = integer
    return fn


def bf16_linear(x, weight, bias=None):
    """Apply out = x @ weight.T + bias to contiguous BF16 inference tensors.

    K must be divisible by 16. The kernel widens both operands, accumulates
    in FP32, and rounds once to BF16 after bias. Accumulation order can differ
    from rocBLAS. Always benchmark the input shape before selecting this path.
    """
    if (not torch.version.hip or not torch.is_inference_mode_enabled() or not x.is_cuda
            or torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] != "gfx1030"):
        raise ValueError("bf16_linear requires inference mode on gfx1030")
    tensors = (x, weight) if bias is None else (x, weight, bias)
    if any(t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in tensors):
        raise ValueError("bf16_linear requires contiguous BF16 tensors on one device")
    if (x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[-1]
            or x.shape[-1] == 0 or x.shape[-1] % 16 or (x.data_ptr() | weight.data_ptr()) & 15
            or (bias is not None and bias.shape != (weight.shape[0],))):
        raise ValueError("bf16_linear requires aligned inputs, K divisible by 16 and bias shaped [N]")
    n, k = weight.shape
    m = x.numel() // k
    out = x.new_empty((*x.shape[:-1], n))
    if out.numel():
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device)
            rc = _launch()(x.data_ptr(), weight.data_ptr(), bias.data_ptr() if bias is not None else None,
                           out.data_ptr(), m, n, k, stream.cuda_stream)
        if rc:
            raise RuntimeError(f"bf16_linear launch failed with HIP status {rc}")
    return out
