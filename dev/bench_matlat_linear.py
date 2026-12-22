#!/usr/bin/env python3
"""Run paired MatLat production settings with scoped BF16 linear instrumentation."""
import argparse
import hashlib
import json
import resource
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dev/torch-rdna2/python")]

import matlat  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_rdna2.adaptive_linear import AdaptiveLinear, adapt_linears  # noqa: E402


@contextmanager
def context_projection_cache(model, budget):
    """Exact content-addressed cache for the fixed text-conditioning projections.

    The cache is scoped to one generation. Inputs are copied to host memory for
    an exact byte hash, so a reused entry means identical conditioning bytes and
    unchanged weights. Image-dependent Q/K/V projections are not cached.
    """
    stats = {"hits": 0, "misses": 0, "cached_bytes": 0}
    replaced = []
    try:
        for name, module in model.named_modules():
            if not name.endswith(("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")):
                continue
            if type(module) is not torch.nn.Linear or not module.weight.is_cuda:
                continue
            previous = vars(module).get("forward")
            forward = module.forward
            cache = {}

            def projected(x, _forward=forward, _cache=cache):
                if not torch.is_inference_mode_enabled() or x.requires_grad:
                    return _forward(x)
                raw = x.detach().contiguous().cpu().view(torch.int16).numpy().tobytes()
                key = (tuple(x.shape), hashlib.sha256(raw).digest())
                out = _cache.get(key)
                if out is not None:
                    stats["hits"] += 1
                    return out
                out = _forward(x)
                size = out.numel() * out.element_size()
                if len(_cache) < 30 and stats["cached_bytes"] + size <= budget:
                    _cache[key] = out
                    stats["cached_bytes"] += size
                stats["misses"] += 1
                return out

            module.forward = projected
            replaced.append((module, previous))
        yield stats
    finally:
        for module, previous in replaced:
            if previous is None:
                del module.forward
            else:
                module.forward = previous


def benchmark(args, directory, table, trace, cache_context=False):
    actual_run_path = matlat.runpy.run_path
    stats = {"forward_seconds": [], "setup_transformer_seconds": []}

    def run_path(*positional, **keywords):
        if Path(positional[0]) != matlat.REPO / "inference.py":
            return actual_run_path(*positional, **keywords)
        # matlat.generate has installed the upstream paths and ROCm settings.
        from mcgen.matdiff import latents, model_loader

        setup = model_loader.setup_transformer
        generate_latents = latents.generate_latents

        def setup_transformer(*a, **kw):
            started = time.perf_counter()
            model, scheduler = setup(*a, **kw)
            torch.cuda.synchronize()
            stats["setup_transformer_seconds"].append(time.perf_counter() - started)
            weight = next(model.parameters())
            if not weight.is_cuda or weight.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected BF16 MatLat transformer on ROCm, found {weight.device} {weight.dtype}")
            backend = AdaptiveLinear(weight.device, mode="auto" if table else "reference", table=table)
            stack.enter_context(adapt_linears(model, backend))
            if cache_context:
                stats["context_cache"] = stack.enter_context(context_projection_cache(model, 256 << 20))
            stats["linear_counts"] = backend.stats
            stats["table_match"] = backend.table_status
            stats["hardware"] = backend.hardware
            forward = model.forward

            @torch.inference_mode()
            def timed(*args, **kwargs):
                torch.cuda.synchronize()
                started = time.perf_counter()
                if trace and not stats["forward_seconds"]:
                    with torch.profiler.profile(
                        activities=(torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA),
                        record_shapes=True, profile_memory=True,
                    ) as prof:
                        result = forward(*args, **kwargs)
                    prof.export_chrome_trace(str(directory / "transformer.torch.json.gz"))
                    stats["profiled_forward"] = 1
                else:
                    result = forward(*args, **kwargs)
                torch.cuda.synchronize()
                stats["forward_seconds"].append(time.perf_counter() - started)
                return result

            model.forward = timed
            return model, scheduler

        def save_latents(*a, **kw):
            result = generate_latents(*a, **kw)
            torch.save(result.cpu(), directory / "latents.pt")
            return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(model_loader, "setup_transformer", setup_transformer))
            stack.enter_context(patch.object(latents, "generate_latents", save_latents))
            return actual_run_path(*positional, **keywords)

    directory.mkdir(parents=True)
    with args.mesh.open("rb") as stream:
        stats["input_mesh_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with patch.object(matlat.runpy, "run_path", run_path):
        matlat.generate(args, directory)
    stats.update(wall_seconds=time.perf_counter() - started,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    matlat.publish(args, directory)
    (directory / "profile.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--cache-context", action="store_true")
    if "--" not in sys.argv:
        parser.error("Separate the benchmark and MatLat arguments with --")
    split = sys.argv.index("--")
    opts = parser.parse_args(sys.argv[1:split])
    args = matlat.arguments(sys.argv[split + 1:])
    matlat.check_install()
    benchmark(args, opts.directory.resolve(), opts.table.resolve() if opts.table else None,
              opts.trace, opts.cache_context)


if __name__ == "__main__":
    main()
