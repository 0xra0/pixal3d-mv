#!/usr/bin/env python3
"""Collect PCI, ROCm and PyTorch hardware evidence for an offline tuning run."""
import argparse
import ctypes
import json
import re
import subprocess
from pathlib import Path

import torch

from torch_rdna2.adaptive_linear import fingerprint


def command(*args):
    return subprocess.check_output(args, text=True, timeout=45).strip()


def blas_version(path):
    lib = ctypes.CDLL(str(path))
    fn = lib.rocblas_get_version_string
    fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(256)
    if fn(buf, len(buf)):
        raise RuntimeError(f"Cannot read rocBLAS version from {path}")
    return buf.value.decode()


def report(rocm, device):
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    sysfs = Path("/sys/bus/pci/devices") / bdf
    smi = json.loads(command(str(rocm / "bin/amd-smi"), "static", "--asic", "--bus", "--vram", "--driver", "--json"))
    gpu = next(row for row in smi["gpu_data"] if row["bus"]["bdf"].lower() == bdf)
    gpu["asic"].pop("asic_serial", None)
    info = command(str(rocm / "bin/rocminfo"))
    agents = [agent for agent in re.split(r"\n\s*Agent \d+\s*\n", info) if "Device Type:             GPU" in agent]
    runtime_free, runtime_total = torch.cuda.mem_get_info(device)
    files = ("vendor", "device", "subsystem_vendor", "subsystem_device", "revision", "vbios_version",
             "mem_info_vram_total", "mem_info_vis_vram_total", "mem_info_vram_used", "mem_info_vram_vendor")
    return {
        "amd_smi": gpu,
        "lspci": command("lspci", "-D", "-s", bdf, "-nnk").splitlines(),
        "sysfs": {name: (sysfs / name).read_text().strip() for name in files if (sysfs / name).exists()},
        "rocminfo_gpu_agents": [
            [line.strip() for line in agent.splitlines() if re.match(
                r"\s*(Name|Marketing Name|Compute Unit|BDFID|Wavefront Size):", line
            )] for agent in agents
        ],
        "hardware_fingerprint": fingerprint(device),
        "torch_runtime_free_bytes_at_probe": runtime_free,
        "torch_runtime_vram_bytes": runtime_total,
        "rocm_install_path": str(rocm.resolve()),
        "rocm_install_version_file": (rocm / ".info/version").read_text().strip(),
        "hip_compiler_version": command(str(rocm / "bin/hipcc"), "--version").splitlines(),
        "system_rocblas": blas_version(rocm / "lib/librocblas.so"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.rocm, args.device), indent=2) + "\n")


if __name__ == "__main__":
    main()
