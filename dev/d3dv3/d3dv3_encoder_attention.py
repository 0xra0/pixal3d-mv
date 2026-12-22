"""FP16 DINOv3 attention using the existing torch-rdna2 D64 operator."""
import torch
from torch_rdna2.sdpa import flash_attention


def dino_rdna2_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None):
    if attn_mask is not None or dropout_p or is_causal:
        raise ValueError("DINOv3 RDNA2 SDPA requires unmasked, noncausal inference without dropout")
    if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 64
            or not q.is_cuda or any(t.device != q.device or t.dtype != torch.float16 or t.requires_grad
                                    for t in (q, k, v))):
        raise ValueError("DINOv3 RDNA2 SDPA requires equal FP16 GPU Q/K/V shapes with 64-wide heads")
    return flash_attention(q, k, v, scale=scale)
