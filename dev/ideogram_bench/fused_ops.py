"""Opt-in fused elementwise ops for Ideogram 4 FFN (SiLU(x1) * x3)."""
from __future__ import annotations

import torch

_INSTALLED = False
_ORIG = None
_ORIG_BLOCK_FWD = None
_STATS = {"calls": 0, "fallback": 0, "norm_calls": 0, "norm_fallback": 0,
          "residual_calls": 0, "residual_fallback": 0,
          "silu_quant_calls": 0, "silu_quant_fallback": 0}


def _silu_mul(x1, x3):
    global _ORIG
    if (x1.dtype == torch.float32 and x3.dtype == torch.float32
            and x1.is_cuda and x3.device == x1.device
            and x1.is_contiguous() and x3.is_contiguous()
            and x1.shape == x3.shape and not torch.is_grad_enabled()):
        import sys
        path = "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python"
        if path not in sys.path:
            sys.path.insert(0, path)
        from torch_rdna2._loader import load_extension
        load_extension()
        out = torch.empty_like(x1)
        rc = int(torch.ops.torch_rdna2.silu_mul_f32_v1(x1, x3, out))
        if rc == 0:
            _STATS["calls"] += 1
            return out
    _STATS["fallback"] += 1
    return _ORIG(x1, x3)


def _gpu_norm_weight(norm, x):
    w = getattr(norm, "weight", None)
    if w is None or w.dtype not in (torch.float32, torch.float16, torch.bfloat16) or not x.is_cuda:
        return None
    if w.is_cuda and w.dtype == torch.float32:
        if w.device != x.device:
            return None
        return w if w.is_contiguous() else w.contiguous()
    try:
        key = (w.data_ptr(), getattr(w, "_version", None), w.numel(), w.dtype,
               w.device, x.device)
        ent = getattr(norm, "_pa_norm_w_gpu", None)
        if ent is not None and ent[0] == key:
            return ent[1]
        wg = w.detach().to(device=x.device, dtype=torch.float32)
        wg = wg if type(wg) is torch.Tensor else wg.as_subclass(torch.Tensor)
        wg = wg.contiguous()
        setattr(norm, "_pa_norm_w_gpu", (key, wg))
        return wg
    except Exception:
        return None


def _norm_scale(norm, x, scale):
    w = _gpu_norm_weight(norm, x)
    eps = float(getattr(norm, "eps", 1e-5))
    if (x.dtype == torch.float32 and x.is_cuda and x.is_contiguous() and x.dim() >= 2
            and x.shape[-1] == 4608 and w is not None and w.numel() == 4608
            and scale.dtype == torch.float32 and scale.is_cuda and scale.device == x.device
            and scale.is_contiguous() and not torch.is_grad_enabled()):
        rows = x.numel() // 4608
        if scale.numel() == 4608:
            scale_rows, rows_per = 1, rows
        elif scale.numel() % 4608 == 0 and rows % (scale.numel() // 4608) == 0:
            scale_rows = scale.numel() // 4608
            rows_per = rows // scale_rows
        else:
            scale_rows = 0
        if scale_rows > 0:
            try:
                import sys
                path = "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python"
                if path not in sys.path:
                    sys.path.insert(0, path)
                from torch_rdna2._loader import load_extension
                load_extension()
                out = torch.empty_like(x)
                rc = int(torch.ops.torch_rdna2.rmsnorm_scale_f32_v1(
                    x.reshape(rows, 4608), w, scale, out.reshape(rows, 4608),
                    eps, int(scale_rows), int(rows_per)))
                if rc == 0:
                    _STATS["norm_calls"] += 1
                    return out
            except Exception:
                pass
    _STATS["norm_fallback"] += 1
    return norm(x) * scale


def _residual_norm_scale(x, y, norm, gate):
    w = _gpu_norm_weight(norm, x)
    eps = float(getattr(norm, "eps", 1e-5))
    if (x.dtype == torch.float32 and x.is_cuda and x.is_contiguous()
            and y.dtype == torch.float32 and y.is_cuda and y.is_contiguous()
            and y.shape == x.shape and x.shape[-1] == 4608
            and w is not None and w.numel() == 4608
            and gate.dtype == torch.float32 and gate.is_cuda and gate.device == x.device
            and gate.is_contiguous() and not torch.is_grad_enabled()):
        rows = x.numel() // 4608
        if gate.numel() == 4608:
            scale_rows, rows_per = 1, rows
        elif gate.numel() % 4608 == 0 and rows % (gate.numel() // 4608) == 0:
            scale_rows = gate.numel() // 4608
            rows_per = rows // scale_rows
        else:
            scale_rows = 0
        if scale_rows > 0:
            try:
                import sys
                path = "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python"
                if path not in sys.path:
                    sys.path.insert(0, path)
                from torch_rdna2._loader import load_extension
                load_extension()
                out = torch.empty_like(x)
                rc = int(torch.ops.torch_rdna2.residual_add_norm_scale_f32_v1(
                    x.reshape(rows, 4608), y.reshape(rows, 4608), w, gate,
                    out.reshape(rows, 4608), eps, int(scale_rows), int(rows_per)))
                if rc == 0:
                    _STATS["residual_calls"] += 1
                    return out
            except Exception:
                pass
    _STATS["residual_fallback"] += 1
    return x + gate * norm(y)


def install(enable=True):
    """Patch FFN SiLU-mul and Ideogram block norm/scale/residual ops."""
    global _INSTALLED, _ORIG, _ORIG_BLOCK_FWD
    if not enable or _INSTALLED:
        return _STATS
    from comfy.ldm.lumina.model import FeedForward

    _ORIG = FeedForward._forward_silu_gating

    def _forward_silu_gating(self, x1, x3):
        return _silu_mul(x1, x3)

    FeedForward._forward_silu_gating = _forward_silu_gating
    _ORIG_FFN_FWD = FeedForward.forward

    def fast_ffn_forward(self, x):
        x1 = self.w1(x)
        x3 = self.w3(x)
        if (x1.dtype == torch.float32 and x3.dtype == torch.float32
                and x1.is_cuda and x3.device == x1.device
                and x1.is_contiguous() and x3.is_contiguous()
                and x1.shape == x3.shape and x1.ndim >= 2
                and x1.shape[-1] % 32 == 0 and not torch.is_grad_enabled()):
            try:
                import sys
                path = "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python"
                eps_dir = "/mnt/sata/projects/pixal3d-mv/dev/ideogram_bench"
                if path not in sys.path:
                    sys.path.insert(0, path)
                if eps_dir not in sys.path:
                    sys.path.insert(0, eps_dir)
                from torch_rdna2._loader import load_extension
                load_extension()
                import fused_q8 as _fq
                if _fq._repack_q8_0 is None:
                    _fq._bind_gguf_linear()
                k = x1.shape[-1]
                rows = x1.numel() // k
                q = torch.empty((rows, k), dtype=torch.int8, device=x1.device)
                ds = torch.empty((rows, k // 32, 2), dtype=torch.float32, device=x1.device)
                rc = int(torch.ops.torch_rdna2.silu_mul_quant_f32_v1(
                    x1.reshape(rows, k), x3.reshape(rows, k), q, ds))
                if rc == 0:
                    out = _fq.linear_prequantized(self.w2, q, ds, rows, x.dtype)
                    if out is not None:
                        _STATS["silu_quant_calls"] += 1
                        return out.reshape(*x.shape[:-1], out.shape[-1])
            except Exception:
                pass
        _STATS["silu_quant_fallback"] += 1
        return self.w2(self._forward_silu_gating(x1, x3))

    FeedForward.forward = fast_ffn_forward
    try:
        from comfy.ldm.ideogram4.model import Ideogram4TransformerBlock
        _ORIG_BLOCK_FWD = Ideogram4TransformerBlock.forward

        def fast_block_forward(self, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
            mod = self.adaln_modulation(adaln_input)
            scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
            gate_msa = torch.tanh(gate_msa)
            gate_mlp = torch.tanh(gate_mlp)
            scale_msa = 1.0 + scale_msa
            scale_mlp = 1.0 + scale_mlp
            attn_in = _norm_scale(self.attention_norm1, x, scale_msa)
            attn_out = self.attention(attn_in, attn_mask, freqs_cis,
                                      transformer_options=transformer_options)
            x = _residual_norm_scale(x, attn_out, self.attention_norm2, gate_msa)
            ffn_in = _norm_scale(self.ffn_norm1, x, scale_mlp)
            f = self.feed_forward(ffn_in)
            x = _residual_norm_scale(x, f, self.ffn_norm2, gate_mlp)
            return x

        Ideogram4TransformerBlock.forward = fast_block_forward
    except Exception:
        pass
    _INSTALLED = True
    return _STATS


def stats():
    return dict(_STATS)
