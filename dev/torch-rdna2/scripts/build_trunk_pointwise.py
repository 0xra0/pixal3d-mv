#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the BF16 affine and gated-residual kernels for gfx1030."""
import subprocess

from build_voxelizer import ROOT, find_hipcc


def main():
    source = ROOT / "csrc/hip/trunk_pointwise_gfx1030.hip"
    output = ROOT / "python/torch_rdna2/_lib/librdna2_trunk_pointwise.so"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        find_hipcc(), "-O3", "-ffp-contract=off", "-fPIC", "-shared", "--offload-arch=gfx1030",
        "-Rpass-analysis=kernel-resource-usage", str(source), "-o", str(output),
    ], check=True)
    print(output)


if __name__ == "__main__":
    main()
