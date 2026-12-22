"""Gather separate sparse Q, K and V into Fable's contiguous window inputs."""
from contextlib import contextmanager
from itertools import accumulate

import torch


@contextmanager
def packed_window_offsets(sparse_atten, *, enabled):
    """Reuse packed window offsets on the GPU for the duration of sampling."""
    stats = {"uploads": 0, "reused": 0}
    if not enabled:
        yield stats
        return

    reference = sparse_atten.sparse_windowed_scaled_dot_product_self_attention
    offsets = {}

    def attend(qkv, window_size, partition):
        order, inverse, lengths = partition
        if not torch.is_inference_mode_enabled() or all(length == window_size for length in lengths):
            return reference(qkv, window_size, partition)
        key = qkv.device, tuple(lengths)
        entry = offsets.get(key)
        if entry is None:
            cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=qkv.device)
            entry = offsets[key] = cu, max(lengths)
            stats["uploads"] += 1
        else:
            stats["reused"] += 1
        cu, longest = entry
        out = sparse_atten.flash_attn.flash_attn_varlen_qkvpacked_func(qkv[order], cu, longest)
        return out[inverse]

    sparse_atten.sparse_windowed_scaled_dot_product_self_attention = attend
    try:
        yield stats
    finally:
        sparse_atten.sparse_windowed_scaled_dot_product_self_attention = reference


def _window_attention(flash, q, k, v, partition, heads, window_size, offsets, slot):
    order, inverse, lengths = partition
    # Gather each head group directly. The FlashAttention varlen path accepts
    # separate contiguous Q/K/V tensors, so no packed staging tensor is needed.
    q, k, v = (t[order, heads] for t in (q, k, v))
    if all(length == window_size for length in lengths):
        shape = len(lengths), window_size, *q.shape[1:]
        out = flash.flash_attn_func(q.view(shape), k.view(shape), v.view(shape)).reshape(q.shape)
    else:
        entry = offsets.get(slot)
        if entry is None or entry[0] is not lengths or entry[1].device != q.device:
            cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=q.device)
            entry = lengths, cu, max(lengths)
            offsets[slot] = entry
        _, cu, longest = entry
        out = flash.flash_attn_varlen_func(q, k, v, cu, cu, longest, longest)
    return out[inverse]


def _separate_forward(attention, flash, offsets, stats):
    forward = attention.forward

    def attend(x, index, window_size, window_cache):
        if not torch.is_inference_mode_enabled() or x.dtype != torch.bfloat16:
            return forward(x, index, window_size, window_cache)

        width = attention.num_heads
        q, k, v = (project(x).reshape(len(x), width, attention.head_dim)
                   for project in (attention.to_q, attention.to_k, attention.to_v))
        q, k = attention.rope(q, k, index[..., 1:])
        q, k = attention.q_norm(q), attention.k_norm(k)

        half = width // 2
        left = _window_attention(flash, q, k, v, window_cache[0], slice(None, half), window_size, offsets, 0)
        right = _window_attention(flash, q, k, v, window_cache[1], slice(half, None), window_size, offsets, 1)
        stats["calls"] += 1
        return attention.out_proj(torch.cat((left, right), dim=1).flatten(1))

    return attend


@contextmanager
def separate_window_qkv(denoiser, flash, *, enabled):
    """Route the 1536 trunk and decoder attention through the direct gathers."""
    stats = {"calls": 0}
    if not enabled:
        yield stats
        return

    offsets = {}
    previous = []
    try:
        for block in (*denoiser.blocks, *denoiser.decoder.res_blocks):
            attention = block.attn1
            previous.append((attention, vars(attention).get("forward")))
            attention.forward = _separate_forward(attention, flash, offsets, stats)
        yield stats
    finally:
        for attention, forward in previous:
            if forward is None:
                del attention.forward
            else:
                attention.forward = forward
