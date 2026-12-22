#!/usr/bin/env python3
"""Join cascade timing windows and sampled Linux/ROCm counters."""
import argparse
import json
import statistics
from pathlib import Path


def delta(rows, *keys):
    def value(row):
        for key in keys:
            row = row.get(key, {})
        return row if isinstance(row, int) else None

    readings = [reading for row in rows if (reading := value(row)) is not None]
    return readings[-1] - readings[0] if len(readings) > 1 else 0


def summarize_window(rows):
    if not rows:
        return {"samples": 0}
    gpu = [row["gpu_busy_pct"] for row in rows if isinstance(row.get("gpu_busy_pct"), int)]
    clocks = [clock for row in rows if isinstance(clock := row.get("gpu", {}).get("freq1_input"), int)]
    scheduler_wait = [stats[1] for row in rows
                      if len(stats := row.get("process_detail", {}).get("schedstat", ())) >= 2]
    psi = [float(row["io_pressure"][1].split()[1].split("=")[1])
           for row in rows if len(row.get("io_pressure", ())) > 1]
    disks = {name for row in rows for name in row.get("host", {}).get("disks", {})}
    elapsed = rows[-1]["monotonic_seconds"] - rows[0]["monotonic_seconds"]
    reads = {name: 512 * delta(rows, "host", "disks", name, "read_sectors") for name in sorted(disks)}
    writes = {name: 512 * delta(rows, "host", "disks", name, "write_sectors") for name in sorted(disks)}
    return {
        "samples": len(rows), "covered_seconds": elapsed,
        "max_full_io_pressure_avg10": max(psi, default=None),
        "median_gpu_busy_pct": statistics.median(gpu) if gpu else None,
        "gpu_idle_samples": sum(busy <= 5 for busy in gpu),
        "min_gpu_core_clock_hz": min(clocks, default=None),
        "median_gpu_core_clock_hz": statistics.median(clocks) if clocks else None,
        "max_device_vram_bytes": max(row.get("vram_used_bytes", 0) for row in rows),
        "max_process_rss_kib": max(row.get("process", {}).get("VmRSS", 0) for row in rows),
        "max_process_swap_kib": max(row.get("process", {}).get("VmSwap", 0) for row in rows),
        "min_host_available_kib": min((row["host"]["meminfo_kib"]["MemAvailable"] for row in rows if "host" in row),
                                      default=None),
        "host_swap_in_pages": delta(rows, "host", "vmstat", "pswpin"),
        "host_swap_out_pages": delta(rows, "host", "vmstat", "pswpout"),
        "process_major_faults": delta(rows, "process", "major_faults"),
        "process_disk_read_bytes": delta(rows, "process_detail", "io", "read_bytes"),
        "process_user_ticks": delta(rows, "process_detail", "cpu_user_ticks"),
        "process_system_ticks": delta(rows, "process_detail", "cpu_system_ticks"),
        "main_thread_runqueue_wait_ms": (scheduler_wait[-1] - scheduler_wait[0]) / 1e6
        if len(scheduler_wait) > 1 else None,
        "blocked_main_thread_samples": sum(row.get("process", {}).get("state") == "D" for row in rows),
        "blocked_thread_wait_channels": sorted({
            thread["wait_channel"] for row in rows
            for thread in row.get("process_detail", {}).get("running_or_blocked_threads", {}).values()
            if thread["state"] == "D"
        }),
        "disk_read_bytes": reads,
        "disk_written_bytes": writes,
        "disk_read_bytes_per_second": {name: count / elapsed for name, count in reads.items()} if elapsed else {},
        "disk_write_bytes_per_second": {name: count / elapsed for name, count in writes.items()} if elapsed else {},
    }


def summarize(directory):
    timing = json.loads((directory / "timings.json").read_text())
    run = json.loads((directory / "run.json").read_text())
    with (directory / "telemetry.jsonl").open() as stream:
        telemetry = [json.loads(line) for line in stream]

    def window(start, end):
        return summarize_window([row for row in telemetry if start <= row["monotonic_seconds"] < end])

    by_stage = {}
    step_starts = [stamps[0] for stamps in timing["stage_steps"].values()]
    first = min(step_starts)
    for stage, stamps in timing["stage_steps"].items():
        stream_events = timing.get("gpu_kernel_ms", {}).get(f"stage_{stage}_step", ())
        steps = [{"number": i, "seconds": end - start,
                  "stream_interval_seconds": stream_events[i - 1] / 1e3 if i <= len(stream_events) else None,
                  **window(start, end)}
                 for i, (start, end) in enumerate(zip(stamps, stamps[1:]), 1)]
        median = statistics.median(s["seconds"] for s in steps[1:] or steps)
        by_stage[stage] = {
            "steps": steps, "steady_median_seconds": median,
            "slow_steps": [s["number"] for s in steps[1:] if s["seconds"] > 1.2 * median],
        }
    timeline = [{
        **span, "measurement": window(span["submitted"], span["synchronized"] or span["returned"]),
    } for span in timing.get("timeline", ()) if not span["name"].startswith("mesh_")]
    return {
        "wall_seconds": run["wall_seconds"],
        "before_sampling": window(float("-inf"), first),
        "run_peaks": summarize_window(telemetry),
        "stages": by_stage,
        "timed_spans": timeline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.run), indent=2) + "\n")


if __name__ == "__main__":
    main()
