"""Reuse FlashAttention-ready conditioning and rotary phases within a stage."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F
from torch_rdna2.rotary_d96 import load_rotary_d96, rotary_d96


def _cross_forward(attention, flash, budget, offsets, stats, zero_contexts):
    reference = attention.forward
    cache = {}

    def attend(x, y, layout, layout_y=None):
        if (not torch.is_inference_mode_enabled() or x.ndim != 2 or x.dtype != torch.bfloat16
                or y.ndim != 3 or y.shape[0] != 1 or y.dtype != x.dtype or y.device != x.device
                or layout_y is not None or layout != [slice(0, len(x))]
                or (zero_contexts is not None and zero_contexts.get(y, False))):
            return reference(x, y, layout, layout_y)

        pair = cache.get(y)
        if pair is None:
            size = 2 * y.shape[1] * attention.qdim * x.element_size()
            if size > budget - stats["cached_bytes"] or len(cache) >= 2:
                return reference(x, y, layout, layout_y)
            shape = attention.num_heads, attention.head_dim
            k = attention.k_norm(attention.to_k(y).unflatten(-1, shape)).squeeze(0).contiguous()
            v = attention.to_v(y).unflatten(-1, shape).squeeze(0).contiguous()
            pair = cache[y] = k, v
            stats["prepared_pairs"] += 1
            stats["cached_bytes"] += k.nbytes + v.nbytes
        else:
            stats["reused_pairs"] += 1

        k, v = pair
        q = attention.q_norm(attention.to_q(x).view(len(x), attention.num_heads, attention.head_dim))
        cu = []
        for length in (len(q), len(k)):
            key = q.device, length
            if key not in offsets:
                offsets[key] = torch.tensor([0, length], dtype=torch.int32, device=q.device)
            cu.append(offsets[key])
        out = flash.flash_attn_varlen_func(q, k, v, cu[0], cu[1], len(q), len(k))
        return attention.out_proj(out.reshape(len(x), -1))

    return attend


def _rope_forward(rope, phases_by_frequency, stats, native):
    reference = rope.forward
    # The original forward can add padding for other head/coordinate widths.
    if rope.dim * rope.freq_dim != rope.head_dim // 2:
        return reference
    frequency = rope.dim, tuple(rope.freqs.detach().cpu().tolist())

    def rotate(q, k, indices):
        if not torch.is_inference_mode_enabled() or indices.ndim != 2 or indices.shape[-1] != rope.dim:
            return reference(q, k, indices)
        identity = indices.device, indices.dtype, indices.data_ptr(), indices.shape, indices.stride()
        entry = phases_by_frequency.get(frequency)
        if entry is None or entry[0] != identity:
            phases = rope._get_phases(indices.reshape(-1)).reshape(len(indices), -1)
            phases_by_frequency[frequency] = identity, indices, phases
            stats["prepared_phases"] += 1
            stats["phase_bytes"] = sum(item[2].nbytes for item in phases_by_frequency.values())
        else:
            phases = entry[2]
            stats["reused_phases"] += 1
        if (native and q.dtype == k.dtype == torch.bfloat16 and q.shape == k.shape
                and q.ndim == 3 and q.shape[-1] == 96 and q.stride(-1) == k.stride(-1) == 1):
            stats["fused_rotary_calls"] += 1
            return rotary_d96(q, k, phases)
        return rope._rotary_embedding(q, phases), rope._rotary_embedding(k, phases)

    return rotate


def _native_rmsnorm(norm, stats):
    reference = norm.forward

    def normalize(x):
        if (not torch.is_inference_mode_enabled() or x.dtype != torch.bfloat16 or x.shape[-1] != 96
                or norm.weight is None or norm.weight.dtype != x.dtype):
            return reference(x)
        stats["native_norm_calls"] += 1
        with torch.autocast("cuda", enabled=False):
            return F.rms_norm(x, norm.normalized_shape, norm.weight, norm.eps)

    return normalize


@contextmanager
def prepared_attention(denoiser, flash, *, enabled, budget, zero_contexts, native=False):
    stats = {"prepared_pairs": 0, "reused_pairs": 0, "cached_bytes": 0,
             "prepared_phases": 0, "reused_phases": 0, "phase_bytes": 0,
             "fused_rotary_calls": 0, "native_norm_calls": 0}
    if not enabled:
        yield stats
        return

    if native:
        parameter = next(denoiser.parameters())
        if (not torch.version.hip or not parameter.is_cuda or parameter.dtype != torch.bfloat16
                or torch.cuda.get_device_properties(parameter.device).gcnArchName.split(":")[0] != "gfx1030"):
            raise RuntimeError("Prepared native attention requires BF16 weights on gfx1030")
        load_rotary_d96()

    offsets, phases = {}, {}
    previous = []
    try:
        if budget:
            for block in denoiser.blocks:
                attention = block.attn2
                previous.append((attention, vars(attention).get("forward")))
                attention.forward = _cross_forward(attention, flash, budget, offsets, stats, zero_contexts)
        for block in (*denoiser.blocks, *denoiser.decoder.res_blocks):
            rope = block.attn1.rope
            previous.append((rope, vars(rope).get("forward")))
            rope.forward = _rope_forward(rope, phases, stats, native)
        if native:
            attentions = [block.attn1 for block in (*denoiser.blocks, *denoiser.decoder.res_blocks)]
            attentions.extend(block.attn2 for block in denoiser.blocks)
            for attention in attentions:
                for norm in (attention.q_norm, attention.k_norm):
                    if isinstance(norm, torch.nn.RMSNorm):
                        previous.append((norm, vars(norm).get("forward")))
                        norm.forward = _native_rmsnorm(norm, stats)
        yield stats
    finally:
        for module, forward in previous:
            if forward is None:
                del module.forward
            else:
                module.forward = forward
