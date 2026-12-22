#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare BF16 linear implementations, including the rocBLAS solution tuner."""
import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda import tunable

from torch_rdna2.bf16_linear import bf16_linear


def elapsed_ms(fn, repeats):
    for _ in range(2):
        fn()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def check_error(expected, actual):
    actual = actual.float()
    error = (expected - actual).abs()
    return {
        "max_abs": error.max().item(),
        "rmse": error.square().mean().sqrt().item(),
        "equal_fraction": (expected == actual).float().mean().item(),
        "nonfinite": (~actual.isfinite()).sum().item(),
    }


@torch.inference_mode()
def measure(m, n, k, bias, repeats, tune):
    torch.manual_seed(2026)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).mul_(k ** -0.5)
    b = torch.randn(n, device="cuda", dtype=torch.bfloat16) if bias else None
    w_packed = w.t().contiguous()
    w_float = w.float()
    b_float = b.float() if bias else None
    ops = {
        "rocblas_default": lambda: F.linear(x, w, b),
        "rocblas_nn": lambda: torch.addmm(b, x, w_packed) if bias else x @ w_packed,
        "rocblas_fp32_compute": lambda: F.linear(x.float(), w.float(), b_float).bfloat16(),
        "rocblas_fp32_prepacked": lambda: F.linear(x.float(), w_float, b_float).bfloat16(),
        "hip_wave32": lambda: bf16_linear(x, w, b),
    }
    reference = ops["rocblas_default"]().float()
    if tune:
        ops["rocblas_tunable"] = ops["rocblas_default"]
    result = {"m": m, "n": n, "k": k, "bias": bias, "implementations": {}}
    for name, fn in ops.items():
        tunable.enable(name == "rocblas_tunable")
        tunable.tuning_enable(name == "rocblas_tunable")
        samples = elapsed_ms(fn, repeats)
        result["implementations"][name] = {
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "error_vs_rocblas_default": check_error(reference, fn()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", required=True,
                        help="M,N,K,bias (use 0 or 1), repeat for more shapes")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    # gfx1030 does not expose hipBLASLt GEMM solutions for these shapes.
    os.environ.setdefault("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED", "0")
    tunable.set_max_tuning_duration(4)
    tunable.set_max_tuning_iterations(12)
    tunable.set_filename(str(args.output.with_suffix(".tuning.csv")), insert_device_ordinal=False)
    props = torch.cuda.get_device_properties(0)
    report = {"torch": torch.__version__, "hip": torch.version.hip,
              "gpu": str(props), "shapes": []}
    for shape in args.shape:
        result = measure(*map(int, shape.split(",")), args.repeats, args.tune)
        report["shapes"].append(result)
        print(json.dumps(result), flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
