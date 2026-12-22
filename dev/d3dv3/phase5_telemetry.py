"""Timestamped Linux counters for ROCm benchmark child processes."""
import time
from pathlib import Path


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def fields(path, names, separator=None):
    result = {}
    for line in read(path).splitlines():
        parts = line.split(separator, 1) if separator else line.split(maxsplit=1)
        if len(parts) == 2 and parts[0] in names:
            result[parts[0]] = int(parts[1].split()[0])
    return result


def host_snapshot():
    proc = Path("/proc")
    disks = {}
    for line in read(proc / "diskstats").splitlines():
        columns = line.split()
        if len(columns) >= 14 and (Path("/sys/block") / columns[2]).exists():
            disks[columns[2]] = dict(zip(
                ("read_sectors", "write_sectors", "in_flight", "io_ms", "weighted_io_ms"),
                map(int, (columns[5], columns[9], *columns[11:14])),
            ))
    return {
        "cpu_ticks": read(proc / "stat").splitlines()[0].split()[1:],
        "meminfo_kib": fields(proc / "meminfo", {"MemAvailable", "MemTotal", "SwapFree", "SwapTotal",
                                                  "Cached", "Dirty", "Writeback"}, ":"),
        "vmstat": fields(proc / "vmstat", {"pswpin", "pswpout", "pgmajfault", "pgpgin", "pgpgout"}),
        "disks": disks,
        "cpu_pressure": read(proc / "pressure/cpu").splitlines(),
    }


def process_details(pid):
    proc = Path(f"/proc/{pid}")
    stat = read(proc / "stat").rsplit(") ", 1)[-1].split()
    if len(stat) < 20:
        return {}
    details = {
        "cpu_user_ticks": int(stat[11]), "cpu_system_ticks": int(stat[12]),
        "schedstat": [int(x) for x in read(proc / "schedstat").split()],
        "wait_channel": read(proc / "wchan"),
        "io": fields(proc / "io", {"read_bytes", "write_bytes", "rchar", "wchar"}, ":"),
    }
    threads = {}
    for task in (proc / "task").glob("[0-9]*"):
        state = read(task / "stat").rsplit(") ", 1)[-1].split()
        if state and state[0] in {"D", "R"}:
            threads[task.name] = {"state": state[0], "name": read(task / "comm"),
                                  "wait_channel": read(task / "wchan")}
    details["running_or_blocked_threads"] = threads
    return details


def gpu_details(device):
    result = {}
    hwmon = next((device / "hwmon").glob("hwmon*"), None)
    if hwmon is not None:
        for channel in ("freq1", "freq2", "temp1", "temp2", "temp3", "power1"):
            suffix = "average" if channel == "power1" else "input"
            value = read(hwmon / f"{channel}_{suffix}")
            if value:
                result[f"{channel}_{suffix}"] = int(value)
                result[f"{channel}_label"] = read(hwmon / f"{channel}_label")
    result["power_policy"] = read(device / "power_dpm_force_performance_level")
    result["runtime_status"] = read(device / "power/runtime_status")
    return result


def detailed_sample(device, pid):
    return {
        "monotonic_ns": time.monotonic_ns(),
        "host": host_snapshot(),
        "gpu": gpu_details(device),
        "process_detail": process_details(pid),
    }
