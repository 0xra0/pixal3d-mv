"""flash_attn.flash_attn_interface — FA-2 argument order, gfx1030 implementation."""
from fable_attn.flash_attn_interface import *          # noqa: F401,F403
from fable_attn.flash_attn_interface import (          # noqa: F401
    _check_supported, _pad_dim, _pad_to, _map_window,
    flash_attn_func, flash_attn_qkvpacked_func, flash_attn_kvpacked_func,
    flash_attn_varlen_func, flash_attn_varlen_qkvpacked_func,
    flash_attn_varlen_kvpacked_func, flash_attn_combine, flash_attn_with_kvcache,
)
from fable_attn import FLASH_ATTN_API_VERSION as __version__   # noqa: F401

import torch
from fable_attn import _C as _fable_C


def _wrapped_flash_attn_forward(
    q, k, v, dropout_p, softmax_scale, is_causal, win_left, win_right,
    softcap, alibi_slopes, deterministic,
):
    """Diffusers' FlashAttention-2 forward contract.

    Inputs and output use model layout ``[B, S, H, D]``. The kernel works on
    ``[B, H, S, D]``. The returned LSE is ``[B, S, H]``, as diffusers expects
    before its own permute. No S_dmask/rng state is produced by the HIP kernel;
    dropout is not used on the inference path.
    """
    if dropout_p:
        raise NotImplementedError("gfx1030 flash attention does not support dropout in this wrapper")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    _check_supported(q, k, (win_left, win_right), softcap)
    cflag, wl, wr = _map_window(bool(is_causal), (win_left, win_right))

    d_real = q.shape[-1]
    d_pad = _pad_dim(d_real)
    if d_pad != d_real:
        q = _pad_to(q, d_pad)
        k = _pad_to(k, d_pad)
        v = _pad_to(v, d_pad)

    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    if kh.stride(1) != kh.shape[2] * kh.shape[3] or kh.stride(2) != kh.shape[3]:
        kh = kh.contiguous()
    if vh.stride(1) != vh.shape[2] * vh.shape[3] or vh.stride(2) != vh.shape[3]:
        vh = vh.contiguous()
    alibi = alibi_slopes.float().contiguous() if alibi_slopes is not None else None

    out_buf = torch.empty(
        (q.shape[0], q.shape[1], q.shape[2], d_pad), dtype=q.dtype, device=q.device
    ).transpose(1, 2)
    out, lse = _fable_C.fwd(
        qh, kh, vh, float(softmax_scale), bool(cflag), int(wl), int(wr),
        float(softcap), alibi, 0.0, 0, 0, out_buf,
    )
    out = out.transpose(1, 2)
    if d_pad != d_real:
        out = out[..., :d_real].contiguous()
    else:
        out = out.contiguous()
    return out, lse.transpose(1, 2).contiguous(), None, None


def _wrapped_flash_attn_backward(
    dout, q, k, v, out, lse, dq, dk, dv, dropout_p, softmax_scale, is_causal,
    win_left, win_right, softcap, alibi_slopes, deterministic, rng_state,
):
    """Diffusers' FlashAttention-2 backward contract; model layout in/out."""
    if dropout_p:
        raise NotImplementedError("gfx1030 flash attention does not support dropout in this wrapper")
    cflag, wl, wr = _map_window(bool(is_causal), (win_left, win_right))
    alibi = alibi_slopes.float().contiguous() if alibi_slopes is not None else None

    dout_h = dout.transpose(1, 2).contiguous()
    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2).contiguous()
    vh = v.transpose(1, 2).contiguous()
    oh = out.transpose(1, 2).contiguous()
    # Diffusers passes LSE in [B, H, S] to backward; keep that layout for the kernel.
    lse_h = lse if lse.shape[1] == q.shape[2] else lse.transpose(1, 2)
    lse_h = lse_h.contiguous()

    gq, gk, gv = _fable_C.bwd(
        dout_h, qh, kh, vh, oh, lse_h, float(softmax_scale), bool(cflag),
        int(wl), int(wr), float(softcap), alibi, 0.0, 0,
    )
    dq.copy_(gq.transpose(1, 2))
    dk.copy_(gk.transpose(1, 2))
    dv.copy_(gv.transpose(1, 2))
    return None


__all__ = [
    "flash_attn_func", "flash_attn_qkvpacked_func", "flash_attn_kvpacked_func",
    "flash_attn_varlen_func", "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func", "flash_attn_combine", "flash_attn_with_kvcache",
    "_wrapped_flash_attn_forward", "_wrapped_flash_attn_backward",
]
