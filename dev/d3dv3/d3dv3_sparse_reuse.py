"""Reuse deterministic geometry and decoder work within Direct3D-V3 inference."""
from contextlib import contextmanager

import torch


@contextmanager
def sparse_window_cache(sparse_dit, *, enabled):
    """Retain the regular and shifted partitions for the sampler's fixed coordinates."""
    stats = {"built": 0, "reused": 0}
    if not enabled:
        yield stats
        return

    partition = sparse_dit.calc_window_partition
    partitions = {}

    def cached(coords, window_size, shift_window=0):
        if not torch.is_inference_mode_enabled():
            return partition(coords, window_size, shift_window)
        key = (coords, window_size, shift_window)
        if key not in partitions:
            partitions[key] = partition(coords, window_size, shift_window)
            stats["built"] += 1
            return partitions[key]
        stats["reused"] += 1
        return partitions[key]

    sparse_dit.calc_window_partition = cached
    try:
        yield stats
    finally:
        sparse_dit.calc_window_partition = partition


def cached_decoder_forward(block, budget, stats):
    forward = block.forward
    modulation = block.adaLN_modulation

    def decode(*args, **kwargs):
        if not torch.is_inference_mode_enabled():
            return forward(*args, **kwargs)

        # A block first reads shift/scale, then reads the other fields from
        # the same y slices. The upstream forward treats y as read-only.
        project = modulation.forward
        previous = vars(modulation).get("forward")
        outputs = {}
        seen = set()
        used = 0

        def project_once(features):
            nonlocal used
            key = features.data_ptr(), features.shape, features.stride()
            cached = outputs.pop(key, None)
            if cached is not None:
                _, result = cached
                used -= result.nbytes
                stats["reused"] += 1
                return result
            result = project(features)
            if key not in seen and used + result.nbytes <= budget:
                # Keep the view alive so its storage cannot be recycled.
                outputs[key] = features, result
                used += result.nbytes
                stats["peak_cached_bytes"] = max(stats["peak_cached_bytes"], used)
            seen.add(key)
            stats["computed"] += 1
            return result

        modulation.forward = project_once
        try:
            return forward(*args, **kwargs)
        finally:
            if previous is None:
                del modulation.forward
            else:
                modulation.forward = previous

    return decode


@contextmanager
def decoder_modulation_cache(denoiser, budget):
    """Cache only within one decoder block invocation, under a byte budget."""
    stats = {"computed": 0, "reused": 0, "peak_cached_bytes": 0}
    previous = []
    try:
        if budget:
            for block in denoiser.decoder.res_blocks:
                previous.append((block, vars(block).get("forward")))
                block.forward = cached_decoder_forward(block, budget, stats)
        yield stats
    finally:
        for block, forward in previous:
            if forward is None:
                del block.forward
            else:
                block.forward = forward
