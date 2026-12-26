"""Opt-in FP16-compute attention for Ideogram 4 attention_sub_quad calls.

The stock ComfyUI sub-quadratic path for this model runs Query/Key/Value in
FP32 and chunks over query tokens only (KV chunk = full sequence). This module
installs a drop-in replacement:

* Primary: native fused D=256 RDNA2 kernel (torch_rdna2.sdpa_ideogram_d256)
  with FP16 QK/PV dot2 products, FP32 online softmax/accumulation, no score
  matrix, and a cached prepacked V workspace. Covers mask=None, head_dim=256.
* Fallback: FP16 rocBLAS baddbmm/bmm + FP16 softmax with the original chunking.
* Any explicit mask (or kernel error / unsupported shape) falls back to the
  stock ComfyUI implementation.
"""
from __future__ import annotations

import math
import os

import torch

_ORIG_MASKED = None
_INSTALLED = False
_STATS = {"calls": 0, "fast": 0, "fallback": 0, "native": 0, "native_strided": 0, "ms": 0.0}
_VP_CACHE = {}
_K16_CACHE = {}
_NATIVE_OK = None
_LOG2E = math.log2(math.e)


def _native_op():
    global _NATIVE_OK
    if _NATIVE_OK is None:
        try:
            from torch_rdna2._loader import load_extension
            load_extension()
            _NATIVE_OK = hasattr(torch.ops.torch_rdna2, "sdpa_ideogram_d256")
        except Exception:
            _NATIVE_OK = False
    return _NATIVE_OK


def _native_workspace(device, bh, n):
    npp = ((n + 127) // 128) * 64
    key = (device, bh, npp)
    vp = _VP_CACHE.get(key)
    if vp is None:
        vp = torch.empty(bh * npp * 256, dtype=torch.int32, device=device)
        _VP_CACHE[key] = vp
    return vp


def _strided_workspaces(device, bh, n, h):
    npp = ((n + 127) // 128) * 64
    key = (device, bh, n, h)
    ws = _VP_CACHE.get(key)
    if ws is None:
        vp = torch.empty(bh * npp * 256, dtype=torch.int32, device=device)
        k16 = torch.empty(bh * n * 256, dtype=torch.float16, device=device)
        ws = (vp, k16)
        _VP_CACHE[key] = ws
    return ws


def _try_native_strided(query, key, value, heads, scale):
    """Native D=256 op reading strided FP32 BLHD views directly (no reshape/cast copies)."""
    if not _native_op():
        return None
    if os.environ.get("IDEOGRAM_ATTN_NATIVE", "1") == "0":
        return None
    try:
        if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
            return None
        b, h, n, d = query.shape
        if h != heads or d != 256:
            return None
        if key.shape != query.shape or value.shape != query.shape:
            return None
        if not (query.is_cuda and query.dtype == torch.float32
                and key.dtype == torch.float32 and value.dtype == torch.float32):
            return None
        if query.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1:
            return None
        if any(s < 0 for s in list(query.stride()) + list(key.stride()) + list(value.stride())):
            return None
        vp, k16 = _strided_workspaces(query.device, b * h, n, h)
        out = torch.empty((b, n, h, d), dtype=torch.float32, device=query.device)
        rc = int(torch.ops.torch_rdna2.sdpa_ideogram_d256_strided_f32(
            query, key, value, out, k16, vp, float(scale * _LOG2E)))
        if rc != 0:
            return None
        _STATS["native"] += 1
        _STATS["native_strided"] += 1
        return out.view(b, n, h * d)
    except Exception:
        return None


def _try_native(q, k_bhsd, v, out_dtype, scale):
    """Run the native D=256 fused attention op. Returns out (bh, lq, d) or None."""
    if not _native_op():
        return None
    if os.environ.get("IDEOGRAM_ATTN_NATIVE", "1") == "0":
        return None
    try:
        if q.dim() != 3 or q.shape[-1] != 256:
            return None
        bh, lq, d = q.shape
        if k_bhsd.shape != (bh, lq, d) or v.shape != (bh, lq, d):
            return None
        if not (q.is_cuda and k_bhsd.is_cuda and v.is_cuda):
            return None
        q16 = q.half() if q.dtype != torch.float16 else q
        k16 = k_bhsd.half() if k_bhsd.dtype != torch.float16 else k_bhsd
        v16 = v.half() if v.dtype != torch.float16 else v
        if not q16.is_contiguous():
            q16 = q16.contiguous()
        if not k16.is_contiguous():
            k16 = k16.contiguous()
        if not v16.is_contiguous():
            v16 = v16.contiguous()
        vp = _native_workspace(q.device, bh, lq)
        out = torch.empty((bh, lq, d), dtype=torch.float32, device=q.device)
        # Ops expect [B,H,N,D] contiguous BHSD.
        b = 1
        h = bh
        st = torch.ops.torch_rdna2.sdpa_ideogram_d256(
            q16.view(b, h, lq, d), k16.view(b, h, lq, d), v16.view(b, h, lq, d),
            out.view(b, h, lq, d), vp, float(scale * _LOG2E))
        if st != 0:
            return None
        _STATS["native"] += 1
        return out.to(out_dtype) if out_dtype != torch.float32 else out
    except Exception:
        return None


def _free_bytes(device):
    try:
        import comfy.model_management as mm
        res = mm.get_free_memory(device, True)
        return int(res[0] if isinstance(res, (tuple, list)) else res)
    except Exception:
        try:
            free, _ = torch.cuda.mem_get_info(device)
            return int(free)
        except Exception:
            return 0


def _fast_impl(query, key, value, heads, mask=None, attn_precision=None,
               skip_reshape=False, skip_output_reshape=False, **kwargs):
    global _ORIG_MASKED
    _STATS["calls"] += 1
    # Any explicit mask: only fast-path when it is None. (Observed Ideogram
    # runs pass mask=None; masked calls use the stock implementation.)
    if mask is not None:
        _STATS["fallback"] += 1
        return _ORIG_MASKED(query, key, value, heads, mask=mask,
                            attn_precision=attn_precision, skip_reshape=skip_reshape,
                            skip_output_reshape=skip_output_reshape, **kwargs)

    q4, k4, v4 = query, key, value
    if skip_reshape:
        b, _, _, dim_head = query.shape
    else:
        b, _, dim_head = query.shape
        dim_head //= heads

    scale = dim_head ** -0.5
    if "scale" in kwargs:
        scale = kwargs["scale"]
    out_dtype = query.dtype

    if (skip_reshape and not skip_output_reshape and dim_head == 256
            and not kwargs.get("enable_gqa", False) and "scale" not in kwargs
            and query.dtype == torch.float32):
        nat = _try_native_strided(query, key, value, heads, scale)
        if nat is not None:
            _STATS["fast"] += 1
            return nat

    if skip_reshape:
        if kwargs.get("enable_gqa", False):
            import comfy.ops as _ops
            key, value = _ops.repeat_kv_for_gqa(key, value, query.shape[-3], -3)
        q = query.reshape(b * heads, -1, dim_head)
        v = value.reshape(b * heads, -1, dim_head)
        k_bhsd = key.reshape(b * heads, -1, dim_head)
        # Native D=256 fused kernel (no FP16 score matrix, FP32 softmax/PV accum).
        if dim_head == 256 and "scale" not in kwargs:
            nat = _try_native(q, k_bhsd, v, out_dtype, scale)
            if nat is not None:
                _STATS["fast"] += 1
                if skip_output_reshape:
                    return nat.unflatten(0, (-1, heads))
                return nat.unflatten(0, (-1, heads)).transpose(1, 2).flatten(start_dim=2)
        value = v
        key = k_bhsd.movedim(1, 2)
    else:
        from comfy.ldm.modules.attention import _reshape_qkv_to_heads
        q, k, v = _reshape_qkv_to_heads(query, key, value, b, heads, dim_head,
                                       kwargs.get("enable_gqa", False))
        q = q.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head)
        v = v.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head)
        k_bhsd = k.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head)
        if dim_head == 256 and "scale" not in kwargs:
            nat = _try_native(q, k_bhsd, v, out_dtype, scale)
            if nat is not None:
                _STATS["fast"] += 1
                if skip_output_reshape:
                    return nat.unflatten(0, (-1, heads))
                return nat.unflatten(0, (-1, heads)).transpose(1, 2).flatten(start_dim=2)
        key = k.permute(0, 3, 1, 2).reshape(b * heads, dim_head, -1)
        value = v

    bh, lq, d = q.shape
    lk = key.shape[-1]
    if "scale" in kwargs:
        q = q * (kwargs["scale"] * dim_head ** 0.5)
    q = q

    # FP16 working copies (conversion is cheap for 18x4383x256).
    q16 = q.half() if q.dtype != torch.float16 else q
    k16 = key.half() if key.dtype != torch.float16 else key
    v16 = value.half() if value.dtype != torch.float16 else value

    # Memory-safe query chunk: fp16 score buffer = 2 * bh * qc * lk bytes.
    free = _free_bytes(q.device)
    per_seq = bh * lk * d * 2 * 4  # q16/k16/v16 + output copies
    qc = 256
    for x in (lq, 4096, 2048, 1024, 512, 256):
        x = min(x, lq)
        need = bh * x * lk * 2 + per_seq
        if free == 0 or need <= free - (1536 << 20):
            qc = x
            break
    import os as _os
    qc_env = _os.environ.get("IDEOGRAM_ATTN_QC")
    if qc_env:
        qc = int(qc_env)
    qc = min(qc, lq)
    _STATS["last_qc"] = qc
    _STATS["last_free_mib"] = free >> 20
    out = torch.empty((bh, lq, d), dtype=out_dtype, device=q.device)
    empty = torch.empty(1, 1, 1, dtype=torch.float16, device=q.device)
    for st in range(0, lq, qc):
        en = min(st + qc, lq)
        s = torch.baddbmm(empty, q16[:, st:en, :], k16, alpha=scale, beta=0)
        p16 = torch.softmax(s, dim=-1, dtype=torch.float16)
        del s
        o = torch.bmm(p16, v16)
        del p16
        out[:, st:en, :] = o.to(out_dtype)
    _STATS["fast"] += 1
    if skip_output_reshape:
        return out.unflatten(0, (-1, heads))
    return out.unflatten(0, (-1, heads)).transpose(1, 2).flatten(start_dim=2)


def install(enable=True):
    """Monkeypatch ComfyUI's attention_sub_quad with the opt-in fast path."""
    global _ORIG_MASKED, _INSTALLED
    if not enable or _INSTALLED:
        return _STATS
    import comfy.ldm.modules.attention as att
    from comfy.ldm.modules.attention import wrap_attn, AttentionTensorContainer

    _ORIG_MASKED = att.optimized_attention_masked

    @wrap_attn
    def fast_attention_masked(query, key, value, heads, mask=None, attn_precision=None,
                              skip_reshape=False, skip_output_reshape=False, **kwargs):
        return _fast_impl(query, key, value, heads, mask=mask, attn_precision=attn_precision,
                          skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    att.optimized_attention_masked = fast_attention_masked
    try:
        import comfy.ldm.ideogram4.model as im
        im.optimized_attention_masked = fast_attention_masked
    except Exception:
        pass
    _INSTALLED = True
    return _STATS


def uninstall():
    global _INSTALLED
    if not _INSTALLED:
        return
    import comfy.ldm.modules.attention as att
    att.optimized_attention_masked = _ORIG_MASKED
    try:
        import comfy.ldm.ideogram4.model as im
        im.optimized_attention_masked = _ORIG_MASKED
    except Exception:
        pass
    _INSTALLED = False


def stats():
    return dict(_STATS)
