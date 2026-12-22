#!/usr/bin/env python3
"""Summarize Kineto dispatches, allocator traffic and exact rocBLAS calls."""
import argparse
import collections
import gzip
import json
import shlex
from pathlib import Path


def group(events, key):
    totals = collections.defaultdict(lambda: [0, 0.0])
    for event in events:
        counts = totals[key(event)]
        counts[0] += 1
        counts[1] += event.get("dur", 0) / 1e3
    return [{"name": name, "calls": count, "ms": round(ms, 4)}
            for name, (count, ms) in sorted(totals.items(), key=lambda row: -row[1][1])]


def rocblas_calls(path):
    relevant = ("-f", "-m", "-n", "-k", "--transposeA", "--transposeB", "--lda", "--ldb",
                "--ldc", "--ldd", "--stride_a", "--stride_b", "--stride_c", "--stride_d",
                "--a_type", "--b_type", "--c_type", "--d_type", "--compute_type", "--alpha",
                "--beta", "--batch_count", "--algo", "--solution_index", "--flags")
    counts = collections.Counter()
    for line in path.read_text().splitlines():
        parts = shlex.split(line)
        signature = tuple((key.lstrip("-"), parts[i + 1])
                          for i, key in enumerate(parts[:-1]) if key in relevant)
        if signature:
            counts[signature] += 1
    return [{"calls": calls, **dict(signature)} for signature, calls in counts.most_common()]


def merged_ms(events):
    end = -float("inf")
    occupied = 0.0
    for event in sorted(events, key=lambda item: item["ts"]):
        start, finish = event["ts"], event["ts"] + event["dur"]
        occupied += max(0, finish - max(start, end))
        end = max(finish, end)
    return occupied / 1e3


def summarize(events, d3dv3_depth=None, decoder_blocks=2):
    kernels = [e for e in events if e.get("cat") == "kernel" and "dur" in e]
    runtime = [e for e in events if e.get("cat") in ("cuda_runtime", "hip_runtime", "cuda_driver")]
    copies = [e for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset")]
    cpu = {e["args"]["External id"]: e for e in events if e.get("cat") == "cpu_op"
           and "External id" in e["args"]}
    linear_ops = {"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"}

    def linear_signature(event):
        args = cpu[event["args"]["External id"]]["args"]
        op = cpu[event["args"]["External id"]]["name"]
        return op + " " + json.dumps({key: args.get(key) for key in
                                      ("Input Dims", "Input Strides", "Input type")})

    def launcher(event):
        return cpu.get(event["args"].get("External id"), {})

    linked = [e for e in kernels if launcher(e).get("name") in linear_ops]
    gemms = [e for e in linked if e["name"].startswith("Cijk_")]
    attention = sorted((e for e in kernels if "fa_forward" in e["name"]), key=lambda e: e["ts"])
    attention_groups = []
    if d3dv3_depth is not None and attention:
        # Every trunk block calls regular self, shifted self, then cross;
        # every decoder block calls regular and shifted self attention.
        calls_per_forward = 3 * d3dv3_depth + 2 * decoder_blocks
        if len(attention) % calls_per_forward != 0:
            raise ValueError("FlashAttention dispatch count disagrees with the model layout")
        for i, event in enumerate(attention):
            local = i % calls_per_forward
            kind = "cross" if local < 3 * d3dv3_depth and local % 3 == 2 else "self"
            attention_groups.append({**event, "kind": kind})
    rope = [e for e in kernels if launcher(e).get("name") == "aten::polar"
            or (launcher(e).get("name") == "aten::mul" and any(
                "complex" in dtype for dtype in launcher(e)["args"].get("Input type", [])))]
    allocations = collections.defaultdict(lambda: {"calls": 0, "allocated_bytes": 0,
                                                    "largest_bytes": 0, "freed_bytes": 0})
    for event in events:
        if event.get("name") != "[memory]" or "Bytes" not in event.get("args", {}):
            continue
        args = event["args"]
        device = str(args.get("Device Type"))
        size = args["Bytes"]
        stats = allocations[device]
        if size > 0:
            stats["calls"] += 1
            stats["allocated_bytes"] += size
            stats["largest_bytes"] = max(stats["largest_bytes"], size)
        else:
            stats["freed_bytes"] -= size
    return {
        "gpu_kernel_ms_sum": sum(e["dur"] for e in kernels) / 1e3,
        "gpu_kernel_busy_ms_union": merged_ms(kernels),
        "gpu_active_ms_union_with_copies": merged_ms(kernels + [e for e in copies if "dur" in e]),
        "kernels": group(kernels, lambda e: e["name"]),
        "gemm_shapes": group(gemms, linear_signature),
        "gemm_and_epilogue_shapes": group(linked, linear_signature),
        "flash_attention": group(attention_groups, lambda e: e["kind"]),
        "rope_complex_rotation_and_phase": group(rope, lambda e: launcher(e)["name"]),
        "kernel_launchers": group(kernels, lambda e: launcher(e).get("name", "unlinked")),
        "runtime": group(runtime, lambda e: e["name"]),
        "copies": group(copies, lambda e: e["name"]),
        "allocator": dict(allocations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("rocblas", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--d3dv3-depth", type=int, help="Infer cross/self dispatch order for this model depth")
    args = parser.parse_args()
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt") as trace:
        report = summarize(json.load(trace)["traceEvents"], args.d3dv3_depth)
    report["rocblas_calls"] = rocblas_calls(args.rocblas)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
