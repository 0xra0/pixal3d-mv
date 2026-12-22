#!/usr/bin/env python3
"""Summarize cold/warm loading and stage costs for the A-F Phase 5.1 matrix."""
import argparse
import json
import statistics
from pathlib import Path


def read(path):
    timing = json.loads((path / "timings.json").read_text())
    run = json.loads((path / "run.json").read_text())
    events = timing["events"]
    gpu = {key: values[0] / 1000 for key, values in timing["gpu_kernel_ms"].items()}
    stage = timing["stages"][-1]
    stamps = timing["stage_steps"][str(stage["resolution"])]
    steps = [b - a for a, b in zip(stamps, stamps[1:])]
    loading = events["model_load"] + sum(
        value for key, value in events.items() if key.endswith(("denoiser_load", "denoiser_reload")))
    return {
        "variant": run.get("variant", path.name), "wall_seconds": run["wall_seconds"],
        "stage_seconds": stage["wall_seconds"], "model_load_seconds": events["model_load"],
        "denoiser_load_seconds": loading - events["model_load"], "total_loading_seconds": loading,
        "image_encoding_seconds": gpu.get("stage_1024_image_encoding", 0),
        "denoising_seconds": gpu.get("stage_1024_denoising", 0),
        "mesh_extraction_seconds": gpu.get("stage_1024_mesh_extraction", 0),
        "export_seconds": events.get("final_export", 0),
        "first_step_seconds": steps[0], "steady_step_median_seconds": statistics.median(steps[1:] or steps),
        "peak_allocated_bytes": stage["peak_vram_allocated_bytes"],
        "peak_reserved_bytes": stage["peak_vram_reserved_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = {path.name: read(path) for path in args.matrix.iterdir() if path.is_dir() and (path / "timings.json").exists()}
    base = rows.get("A-reference")
    contributions = {}
    if base:
        for name in ("A-repeat", "B-staged", "C-ssd", "C-ssd-cold", "D-adaptive", "E-cache", "F-combined"):
            if name not in rows:
                continue
            row = rows[name]
            contributions[name] = {
                "wall_saved_seconds": base["wall_seconds"] - row["wall_seconds"],
                "loading_saved_seconds": base["total_loading_seconds"] - row["total_loading_seconds"],
                "denoising_saved_seconds": base["denoising_seconds"] - row["denoising_seconds"],
                "steady_step_speedup": base["steady_step_median_seconds"] / row["steady_step_median_seconds"],
            }
    args.output.write_text(json.dumps({"rows": rows, "contributions_vs_A_reference": contributions}, indent=2) + "\n")
    for name, row in rows.items():
        print(f"{name:12} wall={row['wall_seconds']:7.1f} load={row['total_loading_seconds']:6.1f} "
              f"denoise={row['denoising_seconds']:7.1f} step={row['steady_step_median_seconds']:5.2f}", flush=True)


if __name__ == "__main__":
    main()
