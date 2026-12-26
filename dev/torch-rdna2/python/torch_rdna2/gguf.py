# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Direct GGUF block-scaled INT8 linear inference, without expanded weights."""
from __future__ import annotations
import torch
from ._loader import load_extension
from .runtime import is_rdna2_device

_TYPES = {"Q4_0": (2, 32, 18), "Q8_0": (8, 32, 34),
          "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176)}
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

def _type(quant_type):
    if isinstance(quant_type, str):
        key = quant_type.upper()
        if key not in _TYPES:
            raise ValueError(f"Unsupported GGUF type: {quant_type}")
        return _TYPES[key]
    for value in _TYPES.values():
        if quant_type == value[0]:
            return value
    raise ValueError(f"Unsupported GGUF type: {quant_type}")

def _input(x):
    if not isinstance(x, torch.Tensor) or x.ndim < 2:
        raise ValueError("Expected a tensor with shape [..., K]")
    if x.dtype not in _DTYPES:
        raise TypeError("GGUF activations require FP32, FP16 or BF16")
    if not x.is_cuda or not is_rdna2_device(x.device):
        raise RuntimeError("GGUF kernels require an RDNA2 ROCm device")
    if x.numel() == 0 or x.shape[-1] % 32:
        raise ValueError("K must be a positive multiple of 32 and input nonempty")
    if x.requires_grad:
        raise ValueError("GGUF W4A8 is an inference-only operator")
    return x.reshape(-1, x.shape[-1]).contiguous()

def quantize_q8_1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int8 [M,K] and FP32 [M,K/32,2] containing (d, d*sum(q)).

    The arithmetic uses round-to-nearest-even and per-32-element absmax.
    Finite FP32 spikes beyond FP16 range remain finite in the metadata.
    """
    xc = _input(x)
    m, k = xc.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    ds = torch.empty((m, k // 32, 2), dtype=torch.float32, device=x.device)
    load_extension()
    rc = int(torch.ops.torch_rdna2.q8_1_quant_v03(xc, q, ds))
    if rc:
        raise RuntimeError(f"q8_1_quant_v03 failed: {rc}")
    return q, ds

def gguf_linear(x: torch.Tensor, raw: torch.Tensor, quant_type,
                shape: tuple[int, int], bias: torch.Tensor | None = None,
                out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Compute x @ W.T directly from contiguous GGUF bytes.

    GGUF weights retain their original codes and scales. Only activations are
    quantized. Q4_K/Q5_K affine minima use FP32 Q8_1 sums. No expanded weight
    tensor is cached or allocated. Tiny gates may use the caller's eager path.
    """
    xc = _input(x)
    if len(shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("shape must contain positive integers (N,K)")
    n, k = shape
    qt, block, size = _type(quant_type)
    if k != xc.shape[1] or k % block:
        raise ValueError("GGUF logical K or block alignment mismatch")
    if not isinstance(raw, torch.Tensor) or raw.dtype != torch.uint8:
        raise TypeError("raw must be an original uint8 GGUF tensor")
    if raw.device != x.device or not raw.is_contiguous():
        raise ValueError("GGUF bytes must be contiguous on the activation device")
    if raw.numel() != n * (k // block) * size:
        raise ValueError("GGUF byte count does not match type and logical shape")
    dtype = x.dtype if out_dtype is None else out_dtype
    if dtype not in _DTYPES:
        raise TypeError("Output requires FP32, FP16 or BF16")
    if bias is not None:
        if bias.shape != (n,) or bias.device != x.device or bias.dtype not in _DTYPES:
            raise ValueError("bias must be a floating point vector N on the same device")
        if bias.requires_grad:
            raise ValueError("GGUF W4A8 is inference-only")
        bias = bias.to(torch.float32).contiguous()
    q, ds = quantize_q8_1(xc)
    out = torch.empty((xc.shape[0], n), dtype=dtype, device=x.device)
    rc = int(torch.ops.torch_rdna2.gguf_gemm_v03(q, ds, raw, out, bias, qt))
    if rc:
        raise RuntimeError(f"gguf_gemm_v03 failed: {rc}")
    return out.reshape(*x.shape[:-1], n)


def repack_q8_0(raw: torch.Tensor, n: int, k: int, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Repack contiguous Q8_0 GGUF bytes into the tiled v1 GPU layout.

    Total byte count is unchanged: int8 data [N/32][K/32][8][32] followed by
    fp16 block scales [N/32][K/32][32].
    """
    if not isinstance(raw, torch.Tensor) or raw.dtype != torch.uint8:
        raise TypeError("raw must be an original uint8 GGUF tensor")
    if not raw.is_cuda or not raw.is_contiguous():
        raise ValueError("raw must be a contiguous CUDA uint8 tensor")
    if raw.ndim != 1:
        raw = raw.reshape(-1)
        if not raw.is_contiguous():
            raise ValueError("raw must flatten to contiguous bytes")
    if n <= 0 or k <= 0 or k % 32 or n % 32:
        raise ValueError("repack requires positive N,K with N%32==0 and K%32==0")
    if raw.numel() != n * (k // 32) * 34:
        raise ValueError("GGUF byte count does not match type and logical shape")
    load_extension()
    packed = torch.empty_like(raw) if out is None else out
    if packed.shape != raw.shape or packed.dtype != torch.uint8 or not packed.is_contiguous():
        raise ValueError("out must be a contiguous uint8 tensor with the same shape as raw")
    rc = int(torch.ops.torch_rdna2.q8_0_repack_v1(raw, packed, int(n), int(k)))
    if rc:
        raise RuntimeError(f"q8_0_repack_v1 failed: {rc}")
    return packed


def gguf_linear_packed(x: torch.Tensor, packed: torch.Tensor, shape: tuple[int, int],
                       bias: torch.Tensor | None = None,
                       out_dtype: torch.dtype | None = None,
                       candidate: int | None = None,
                       quantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Compute x @ W.T from a repacked Q8_0 v1 tensor (bit-exact Q8_0 decode)."""
    xc = _input(x)
    if len(shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("shape must contain positive integers (N,K)")
    n, k = shape
    if k != xc.shape[1] or k % 64 or n % 32:
        raise ValueError("packed kernel requires K%64==0, N%32==0 and matching K")
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise TypeError("packed must be a repacked uint8 tensor")
    if packed.device != x.device or not packed.is_contiguous():
        raise ValueError("packed bytes must be contiguous on the activation device")
    if packed.numel() != n * (k // 32) * 34:
        raise ValueError("packed byte count does not match logical shape")
    dtype = x.dtype if out_dtype is None else out_dtype
    if dtype not in _DTYPES:
        raise TypeError("Output requires FP32, FP16 or BF16")
    if bias is not None:
        if bias.shape != (n,) or bias.device != x.device or bias.dtype not in _DTYPES:
            raise ValueError("bias must be a floating point vector N on the same device")
        if bias.requires_grad:
            raise ValueError("GGUF W4A8 is inference-only")
        bias = bias.to(torch.float32).contiguous()
    if quantized is None:
        q, ds = quantize_q8_1(xc)
    else:
        q, ds = quantized
        if (q.shape != xc.shape or q.dtype != torch.int8 or not q.is_contiguous()
                or ds.dim() != 3 or ds.shape[0] != xc.shape[0]
                or ds.shape[1] != k // 32 or ds.shape[2] != 2
                or ds.dtype != torch.float32 or not ds.is_contiguous()):
            raise ValueError("invalid prequantized activation tensors")
    out = torch.empty((xc.shape[0], n), dtype=dtype, device=x.device)
    if candidate is None:
        from .gguf_tuned import select_candidate
        dt_name = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]
        candidate = select_candidate(int(xc.shape[0]), int(n), int(k), dt_name, x.device)
    load_extension()
    rc = int(torch.ops.torch_rdna2.gguf_gemm_packed_v1(q, ds, packed, out, bias, int(n), int(k), int(candidate)))
    if rc:
        raise RuntimeError(f"gguf_gemm_packed_v1 failed: {rc}")
    return out.reshape(*x.shape[:-1], n)


def quantize_q8_0_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Experimental per-row activation quantization: int8 [M,K], FP32 scale [M]."""
    xc = _input(x)
    m, k = xc.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    sc = torch.empty((m,), dtype=torch.float32, device=x.device)
    load_extension()
    rc = int(torch.ops.torch_rdna2.q8_0_row_quant_v1(xc, q, sc))
    if rc:
        raise RuntimeError(f"q8_0_row_quant_v1 failed: {rc}")
    return q, sc


def gguf_linear_packed_row(x: torch.Tensor, packed: torch.Tensor, shape: tuple[int, int],
                           bias: torch.Tensor | None = None,
                           out_dtype: torch.dtype | None = None,
                           candidate: int = 0,
                           quantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Experimental per-row-activation GEMM with unchanged Q8_0 packed weights."""
    xc = _input(x)
    if len(shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("shape must contain positive integers (N,K)")
    n, k = shape
    if k != xc.shape[1] or k % 64 or n % 32:
        raise ValueError("packed kernel requires K%64==0, N%32==0 and matching K")
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise TypeError("packed must be a repacked uint8 tensor")
    if packed.device != x.device or not packed.is_contiguous():
        raise ValueError("packed bytes must be contiguous on the activation device")
    if packed.numel() != n * (k // 32) * 34:
        raise ValueError("packed byte count does not match logical shape")
    dtype = x.dtype if out_dtype is None else out_dtype
    if dtype not in _DTYPES:
        raise TypeError("Output requires FP32, FP16 or BF16")
    if bias is not None:
        if bias.shape != (n,) or bias.device != x.device or bias.dtype not in _DTYPES:
            raise ValueError("bias must be a floating point vector N on the same device")
        if bias.requires_grad:
            raise ValueError("GGUF W4A8 is inference-only")
        bias = bias.to(torch.float32).contiguous()
    if quantized is None:
        q, sc = quantize_q8_0_row(xc)
    else:
        q, sc = quantized
        if (q.shape != xc.shape or q.dtype != torch.int8 or not q.is_contiguous()
                or sc.dim() != 1 or sc.shape[0] != xc.shape[0]
                or sc.dtype != torch.float32 or not sc.is_contiguous()):
            raise ValueError("invalid prequantized row activation tensors")
    out = torch.empty((xc.shape[0], n), dtype=dtype, device=x.device)
    load_extension()
    rc = int(torch.ops.torch_rdna2.gguf_gemm_packed_row_v1(q, sc, packed, out, bias, int(n), int(k), int(candidate)))
    if rc:
        raise RuntimeError(f"gguf_gemm_packed_row_v1 failed: {rc}")
    return out.reshape(*x.shape[:-1], n)
