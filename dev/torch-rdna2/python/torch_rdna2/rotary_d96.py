# SPDX-License-Identifier: MIT
"""Fused Q/K rotary application with BF16 inputs and complex64 phases."""
import ctypes
from functools import cache
from pathlib import Path

import torch


@cache
def load_rotary_d96():
    path = Path(__file__).parent / "_lib/librdna2_rotary_d96.so"
    if not path.is_file():
        raise RuntimeError("Build the D96 rotary library using dev/torch-rdna2/scripts/build_rotary_d96.py")
    launch = ctypes.CDLL(str(path)).rdna2_rotary_d96_launch
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def rotary_d96(q, k, phases):
    """Rotate `[tokens, heads, 96]` Q/K with `[tokens, 48]` phases."""
    if (not torch.version.hip or not q.is_cuda or not torch.is_inference_mode_enabled()
            or q.ndim != 3 or q.shape != k.shape or q.shape[-1] != 96 or not q.numel() or q.numel() >= 2**31
            or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or k.device != q.device
            or q.stride(-1) != 1 or k.stride(-1) != 1 or phases.shape != (q.shape[0], 48)
            or phases.dtype != torch.complex64 or phases.device != q.device or not phases.is_contiguous()):
        raise ValueError("D96 rotary expects BF16 ROCm inference heads and contiguous complex64 phases")
    launch = load_rotary_d96()
    q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    k_out = torch.empty_like(q_out)
    with torch.cuda.device(q.device):
        status = launch(q.data_ptr(), k.data_ptr(), q_out.data_ptr(), k_out.data_ptr(), phases.data_ptr(),
                        q.numel() // 2, q.shape[1], *q.stride()[:2], *k.stride()[:2],
                        torch.cuda.current_stream(q.device).cuda_stream)
    if status:
        raise RuntimeError(f"D96 rotary HIP launch failed with status {status}")
    return q_out, k_out
