#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the standalone Wave32 BF16 linear research kernel."""
import subprocess

from build_voxelizer import ROOT, find_hipcc


def main():
    source = ROOT / "csrc/hip/bf16_linear_gfx1030.hip"
    output = ROOT / "python/torch_rdna2/_lib/librdna2_bf16_linear.so"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        find_hipcc(), "-O3", "-fPIC", "-shared", "--offload-arch=gfx1030",
        "-Rpass-analysis=kernel-resource-usage", str(source), "-o", str(output),
    ], check=True)
    print(output)


if __name__ == "__main__":
    main()
