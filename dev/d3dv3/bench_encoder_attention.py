#!/usr/bin/env python3
"""Compare Direct3D-V3 DINOv3 SDPA backends with the installed checkpoint."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from d3dv3_encoder_attention import dino_rdna2_sdpa
from direct3d.models.image_encoder import DINOv3FeatureExtractor
from direct3d.utils.image import prepare_image


@torch.inference_mode()
def measure(encoder, pixels, size, backend):
    original = F.scaled_dot_product_attention
    shapes = {}
    attention_events = []

    def sdpa(q, k, v, *, attn_mask, dropout_p, scale, is_causal):
        if attn_mask is not None or dropout_p != 0 or is_causal:
            raise ValueError("The encoder probe requires unmasked, noncausal inference")
        if q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 64:
            raise ValueError("The encoder probe requires equal Q/K/V shapes with 64-wide heads")
        identity = tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in (q, k, v))
        shapes[identity] = shapes.get(identity, 0) + 1
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if backend == "rdna2":
            result = dino_rdna2_sdpa(q, k, v, scale=scale)
        elif q.shape[2] > 2048:
            result = torch.cat([
                original(chunk, k, v, scale=scale)
                for chunk in q.split(2048, dim=2)
            ], dim=2)
        else:
            result = original(q, k, v, scale=scale)
        end.record()
        attention_events.append((start, end))
        return result

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    F.scaled_dot_product_attention = sdpa
    try:
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            context = encoder(pixels, size)
        torch.cuda.synchronize()
        wall = time.perf_counter() - started
    finally:
        F.scaled_dot_product_attention = original
    if not shapes:
        raise RuntimeError("DINOv3 did not call SDPA")
    output = {
        "backend": backend,
        "seconds": wall,
        "attention_seconds": sum(start.elapsed_time(end) for start, end in attention_events) / 1000,
        "peak_extra_allocated_bytes": torch.cuda.max_memory_allocated() - allocated_before,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "inputs": [{"qkv": identity, "calls": calls} for identity, calls in shapes.items()],
    }
    return output, context.cpu()


def compare(reference, candidate):
    a, b = reference.float(), candidate.float()
    report = {
        "output_shape": list(a.shape),
        "nonfinite_reference": int((~a.isfinite()).sum()),
        "nonfinite_candidate": int((~b.isfinite()).sum()),
    }
    if not report["nonfinite_reference"] and not report["nonfinite_candidate"]:
        diff = a - b
        report.update(max_abs=diff.abs().max().item(), rmse=diff.square().mean().sqrt().item(),
                      equal_fraction=(reference == candidate).float().mean().item(),
                      reference_rms=a.square().mean().sqrt().item())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace-dir", type=Path, help="Capture separate 1536 encoder traces after timing")
    args = parser.parse_args()
    encoder = DINOv3FeatureExtractor(
        str(args.checkpoint.resolve(strict=True)), dtype=torch.float16, local_files_only=True,
    ).to("cuda")
    pixels = prepare_image(args.image).to("cuda")
    results = {}
    with args.image.open("rb") as stream:
        image_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "image_sha256": image_hash,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gpu": str(torch.cuda.get_device_properties(0)),
        "resolutions": results,
    }
    for size in (512, 1024, 1536):
        runs = []
        for backend in ("math", "rdna2", "rdna2", "math"):
            row, result = measure(encoder, pixels, size, backend)
            print(f"{size} {backend}: {row['seconds']:.3f}s", flush=True)
            if not runs:
                reference = result
            stage_dtype = torch.float16 if size == 512 else torch.bfloat16
            row["features"] = compare(reference.to(stage_dtype), result.to(stage_dtype))
            runs.append(row)
        results[size] = {
            "runs": runs,
            "median_seconds": {backend: statistics.median(row["seconds"] for row in runs
                                                           if row["backend"] == backend)
                               for backend in ("math", "rdna2")},
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
        for backend in ("math", "rdna2"):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=True, profile_memory=True) as trace:
                measure(encoder, pixels, 1536, backend)
            trace.export_chrome_trace(str(args.trace_dir / f"encoder-{backend}.torch.json.gz"))


if __name__ == "__main__":
    main()
