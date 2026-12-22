#!/usr/bin/env python3
"""Join a MatLat Kineto trace with the 30-step adaptive-linear call counts."""
import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "d3dv3"))
from summarize_phase4_trace import summarize  # noqa: E402


def shape_key(row):
    op, raw = row["name"].split(" ", 1)
    dims = json.loads(raw)["Input Dims"]
    strides = json.loads(raw)["Input Strides"]
    if op == "aten::addmm":
        bias, inputs = dims[:1], dims[1:3]
        bias_stride = strides[:1]
    elif op == "aten::mm":
        inputs = dims[:2]
        bias, bias_stride = [], []
    else:
        return None
    if len(bias) and (bias[0] != [inputs[1][1]] or bias_stride[0] != [1]):
        return None
    m, k = inputs[0]
    k2, n = inputs[1]
    if k != k2 or strides[0 if op == "aten::mm" else 1] != [k, 1] or strides[1 if op == "aten::mm" else 2] != [1, k]:
        return None
    return f"bf16:bf16:bf16:row-major:{m},{n},{k},{int(bool(bias))}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--tuning", type=Path, help="Operator benchmark table with medians")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    profile = json.loads(args.profile.read_text())
    rows = collections.defaultdict(lambda: {"trace_calls": 0, "trace_ms": 0.0})
    other = []
    for row in summarize(events)["gemm_shapes"]:
        key = shape_key(row)
        if key is None:
            other.append({"name": row["name"], "calls": row["calls"], "ms": row["ms"]})
            continue
        rows[key]["trace_calls"] += row["calls"]
        rows[key]["trace_ms"] += row["ms"]
    counts = collections.defaultdict(collections.Counter)
    row_suffixes = {row_key.split(":row-major:", 1)[1]: row_key for row_key in rows}
    for key, count in profile["linear_counts"].items():
        suffix = key.split(":row-major:", 1)[1] if ":row-major:" in key else None
        backend = key.split(":", 1)[0]
        if suffix is not None and suffix in row_suffixes:
            counts[row_suffixes[suffix]][backend] += count
    steps = len(profile["forward_seconds"])
    tuning = json.loads(args.tuning.read_text()) if args.tuning else None
    results = []
    for key, trace in sorted(rows.items(), key=lambda kv: -kv[1]["trace_ms"]):
        item = {"shape": key, "calls_per_forward": trace["trace_calls"],
                "trace_ms_per_forward": trace["trace_ms"],
                "calls_in_full_run": sum(counts[key].values()), "backends": dict(counts[key]),
                "steps": steps}
        repeats = item["calls_in_full_run"] / trace["trace_calls"] if trace["trace_calls"] else 0
        item["inferred_repeats"] = repeats
        item["cumulative_trace_ms"] = trace["trace_ms"] * repeats
        if tuning and key in tuning.get("operator_benchmarks", {}):
            item["operator_medians_ms"] = {name: measurement["median_ms"] for name, measurement
                                           in tuning["operator_benchmarks"][key].items()
                                           if "median_ms" in measurement}
            winner = tuning["decisions"].get(key)
            if winner and winner in item["operator_medians_ms"]:
                item["cumulative_selected_operator_ms"] = (
                    item["operator_medians_ms"][winner] * item["calls_in_full_run"])
        results.append(item)
    report = {"schema": 1, "steps": steps, "trace_source": str(args.trace),
              "counts_source": str(args.profile), "shapes": results,
              "unmapped_gemms": other,
              "trace_gemm_ms_per_forward": sum(r["trace_ms"] for r in rows.values()),
              "cumulative_mapped_trace_ms": sum(r["cumulative_trace_ms"] for r in results)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for item in results:
        print(f"{item['shape']}: {item['calls_per_forward']}/step, "
              f"{item['trace_ms_per_forward']:.1f} ms/step, "
              f"{item['cumulative_trace_ms']:.0f} ms cumulative", flush=True)


if __name__ == "__main__":
    main()
