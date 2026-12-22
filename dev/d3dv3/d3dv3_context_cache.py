"""Reuse immutable reference-image and CFG K/V projections within sampling."""
from contextlib import contextmanager

import torch


@contextmanager
def context_projection_cache(denoiser, budget, *, zero_contexts=None):
    stats = {"hits": 0, "misses": 0, "cached_bytes": 0}
    replaced = []
    try:
        if budget:
            # SparseDiT passes the same conditional tensor to all trunk
            # blocks. sample_x0 owns the second, immutable CFG tensor.
            for block in denoiser.blocks:
                for projection in (block.attn2.to_k, block.attn2.to_v):
                    forward = projection.forward
                    previous = vars(projection).get("forward")
                    cache = {}

                    def projected(x, _forward=forward, _cache=cache):
                        if (not torch.is_inference_mode_enabled()
                                or (zero_contexts is not None and zero_contexts.get(x, False))):
                            return _forward(x)
                        out = _cache.get(x)
                        if out is not None:
                            stats["hits"] += 1
                            return out
                        out = _forward(x)
                        size = out.numel() * out.element_size()
                        if len(_cache) < 2 and stats["cached_bytes"] + size <= budget:
                            _cache[x] = out
                            stats["cached_bytes"] += size
                        stats["misses"] += 1
                        return out

                    projection.forward = projected
                    replaced.append((projection, previous))
        yield stats
    finally:
        for projection, previous in replaced:
            if previous is None:
                del projection.forward
            else:
                projection.forward = previous


@contextmanager
def zero_context_attention(denoiser, zero_contexts, *, wrap_existing=False, batch_checks=False):
    """Reuse zero-context attention. Batch checks require a replayable eval denoiser."""
    stats = {"verified_layers": 0, "reused_calls": 0}
    if zero_contexts is None:
        yield stats
        return

    patched = []
    pending = None
    try:
        if batch_checks:
            stats.update(batch_readbacks=0, replayed_forwards=0)
            denoiser_forward = denoiser.forward

            def checked_forward(*args, **kwargs):
                nonlocal pending
                if denoiser.training or not torch.is_inference_mode_enabled():
                    return denoiser_forward(*args, **kwargs)
                checks = pending = []
                try:
                    out = denoiser_forward(*args, **kwargs)
                finally:
                    pending = None
                if checks:
                    stats["batch_readbacks"] += 1
                    if not torch.stack(checks).all().item():
                        # Direct3D-V3's eval denoiser consumes no RNG. Replay
                        # before returning any result to the sampler.
                        stats["replayed_forwards"] += 1
                        del out
                        return denoiser_forward(*args, **kwargs)
                    stats["reused_calls"] += len(checks)
                return out

            patched.append((denoiser, vars(denoiser).get("forward")))
            denoiser.forward = checked_forward

        for block in denoiser.blocks:
            attention = block.attn2
            previous = vars(attention).get("forward")
            if attention.to_v.bias is not None or (previous is not None and not wrap_existing):
                continue
            forward = attention.forward
            rows = {}

            def reuse(x, y, layout, layout_y=None, *, _forward=forward, _rows=rows):
                if not torch.is_inference_mode_enabled() or x.ndim != 2 or not x.shape[0]:
                    return _forward(x, y, layout, layout_y)
                if y not in zero_contexts:
                    zero_contexts[y] = y.count_nonzero().item() == 0
                if not zero_contexts[y]:
                    return _forward(x, y, layout, layout_y)

                # A zero value projection makes the output independent of Q and K
                # for finite inputs. Learn the rounded output from the real backend.
                if y not in _rows:
                    out = _forward(x, y, layout, layout_y)
                    row = out[:1]
                    if row.isfinite().all().item() and torch.equal(out, row.expand_as(out)):
                        _rows[y] = row.clone()
                        stats["verified_layers"] += 1
                    else:
                        _rows[y] = None
                    return out

                row = _rows[y]
                if row is not None:
                    lo, hi = torch.aminmax(x)
                    finite = lo.isfinite() & hi.isfinite()
                    if pending is not None:
                        pending.append(finite)
                        return row.expand(x.shape[0], -1)
                    if finite.item():
                        stats["reused_calls"] += 1
                        return row.expand(x.shape[0], -1)
                return _forward(x, y, layout, layout_y)

            attention.forward = reuse
            patched.append((attention, previous))
        yield stats
    finally:
        for attention, previous in patched:
            if previous is None:
                del attention.forward
            else:
                attention.forward = previous
