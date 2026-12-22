#!/usr/bin/env python3
"""Benchmark explicit BF16 linear shapes and emit an opt-in candidate table."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from torch_rdna2.adaptive_linear import AdaptiveLinear, contiguous_key, fingerprint
from torch_rdna2.bf16_linear import bf16_linear


def measure(fn, repeats, reference):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_allocated = torch.cuda.memory_allocated()
    started = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    first = time.perf_counter() - started
    del result
    samples, gpu_ms = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        started = time.perf_counter()
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append((time.perf_counter() - started) * 1e3)
        gpu_ms.append(start.elapsed_time(end))
        del result
    peak = torch.cuda.max_memory_allocated() - base_allocated
    reserved = torch.cuda.max_memory_reserved()
    result = fn().float()
    error = (result - reference).abs()
    return {
        "first_ms": first * 1e3, "samples_ms": samples, "samples_gpu_ms": gpu_ms,
        "median_ms": statistics.median(samples), "peak_extra_allocated_bytes": peak,
        "peak_reserved_bytes": reserved, "max_abs": error.max().item(),
        "rmse": error.square().mean().sqrt().item(),
        "nonfinite": (~result.isfinite()).sum().item(),
    }


@torch.inference_mode()
def run(shapes, repeats, wave32, cached, reuse, min_win, tune, table=None):
    hardware = fingerprint(0)
    results, decisions = {}, {}
    for m, n, k, has_bias in shapes:
        torch.manual_seed(2026)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).mul_(k ** -0.5)
        b = torch.randn(n, device="cuda", dtype=torch.bfloat16) if has_bias else None
        reference = F.linear(x, w, b).float()
        widened = AdaptiveLinear("cuda", mode="widened")
        operations = {
            "reference": lambda: F.linear(x, w, b),
            "widened": lambda: widened(x, w, b),
        }
        if wave32 and k % 16 == 0 and hardware["arch"].split(":")[0] == "gfx1030":
            operations["wave32"] = lambda: bf16_linear(x, w, b)
        if cached:
            cache = AdaptiveLinear("cuda", mode="widened", weight_cache_bytes=cached)
            operations["widened_cached"] = lambda: cache(x, w, b, reuse_weight=True)
        if table is not None:
            adaptive = AdaptiveLinear("cuda", table=table)
            operations["adaptive"] = lambda: adaptive(x, w, b)
        key = contiguous_key(m, n, k, has_bias)
        result = {name: measure(fn, repeats, reference) for name, fn in operations.items()}
        if tune:
            tunable = torch.cuda.tunable
            try:
                tunable.enable(True)
                tunable.tuning_enable(True)
                result["rocblas_tuned"] = measure(operations["reference"], repeats, reference)
            finally:
                tunable.enable(hardware["tunable_op"])
                tunable.tuning_enable(False)
        if cached:
            result["widened_cached"].update(cache_bytes=cache.cache_bytes)
            cache.clear()
        for item in result.values():
            item["amortized_ms"] = (item["first_ms"] + (reuse - 1) * item["median_ms"]) / reuse
        usable = [name for name in operations if name != "widened_cached"
                  and result[name]["nonfinite"] == 0 and math.isfinite(result[name]["rmse"])]
        winner = min(usable, key=lambda name: result[name]["median_ms"])
        native_ms = min(result[name]["median_ms"] for name in ("reference", "rocblas_tuned") if name in result)
        if result[winner]["median_ms"] > (1 - min_win) * native_ms:
            winner = "reference"
        decisions[key] = winner
        results[key] = result
        print(f"{key} -> {winner} " + " ".join(
            f"{name}={item['median_ms']:.2f}ms" for name, item in result.items()), flush=True)
    return {"schema": 1, "hardware": hardware, "decisions": decisions,
            "operator_benchmarks": results, "expected_reuses": reuse,
            "validation": "operator candidate; requires independent model validation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", default=[], help="M,N,K,bias (0 or 1)")
    parser.add_argument("--trace-summary", type=Path, help="BF16 GEMM shapes from summarize_phase4_trace.py")
    parser.add_argument("--trace-min-ms", type=float, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--weight-cache-mib", type=int, default=0)
    parser.add_argument("--expected-reuses", type=int, default=30)
    parser.add_argument("--min-win", type=float, default=0.05)
    parser.add_argument("--wave32", action="store_true")
    parser.add_argument("--tune-rocblas", action="store_true", help="Also test offline PyTorch TunableOp solutions")
    parser.add_argument("--table", type=Path, help="Also measure an AdaptiveLinear instance using this offline table")
    args = parser.parse_args()
    shapes = [tuple(map(int, spec.split(","))) for spec in args.shape]
    if args.trace_summary is not None:
        for row in json.loads(args.trace_summary.read_text())["gemm_shapes"]:
            op, raw = row["name"].split(" ", 1)
            has_bias = op == "aten::addmm"
            if op not in ("aten::mm", "aten::addmm") or row["ms"] < args.trace_min_ms:
                continue
            shape = json.loads(raw)
            inputs = slice(int(has_bias), int(has_bias) + 2)
            if shape["Input type"][:inputs.stop] != ["c10::BFloat16"] * inputs.stop:
                continue
            (m, k), (_, n) = shape["Input Dims"][inputs]
            bias_ok = not has_bias or (shape["Input Dims"][0] == [n] and shape["Input Strides"][0] == [1])
            if bias_ok and shape["Input Strides"][inputs] == [[k, 1], [1, k]]:
                shapes.append((m, n, k, int(has_bias)))
    shapes = list(dict.fromkeys(shapes))
    if (not shapes or args.repeats < 1 or args.expected_reuses < 1 or not 0 <= args.min_win < 1
            or any(len(s) != 4 or min(s[:3]) <= 0 or s[3] not in (0, 1) for s in shapes)):
        parser.error("Expected positive repeats, reuses and M,N,K dimensions, with bias 0 or 1")
    if args.tune_rocblas:
        tunable = torch.cuda.tunable
        tunable.set_max_tuning_duration(4)
        tunable.set_max_tuning_iterations(12)
        tunable.set_filename(str(args.output.with_suffix(".tuning.csv")), insert_device_ordinal=False)
    result = run(shapes, args.repeats, args.wave32, args.weight_cache_mib << 20,
                 args.expected_reuses, args.min_win, args.tune_rocblas, args.table)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
