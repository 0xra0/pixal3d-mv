#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the standalone gfx1030 HIP voxelizer shared library.

Separate from scripts/build.py so adding the operator does not force a rebuild
of the full torch-rdna2 bundle.  Output has no PyTorch ABI dependency.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "csrc" / "hip" / "voxelize_gfx1030.hip"
OUT = ROOT / "python" / "torch_rdna2" / "_lib" / "librdna2_voxelize.so"


def find_hipcc() -> str:
    found = shutil.which("hipcc")
    if found:
        return found
    for candidate in ("/opt/rocm/bin/hipcc", "/opt/rocm-10.2.0/bin/hipcc", "/usr/bin/hipcc"):
        if Path(candidate).is_file():
            return candidate
    raise SystemExit("hipcc not found; add ROCm bin to PATH")


def main() -> int:
    if not SRC.is_file():
        raise SystemExit(f"missing source: {SRC}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_hipcc(), "-O3", "-fno-strict-aliasing", "-ffp-contract=off",
        "-fPIC", "-shared",
        "-Wall", "-Wextra", "-Wno-unused-parameter",
        "-Rpass-analysis=kernel-resource-usage",
        "--offload-arch=gfx1030", str(SRC), "-o", str(OUT),
    ]
    print(" ".join(cmd), flush=True)
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(proc.stdout, end="")
    if proc.returncode:
        return proc.returncode
    if "warning:" in proc.stdout:
        print("WARNING: compiler warnings emitted", file=sys.stderr)
    print(f"built {OUT} ({OUT.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
