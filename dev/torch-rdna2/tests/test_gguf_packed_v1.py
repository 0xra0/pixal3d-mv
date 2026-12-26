#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Guarded tests for the repacked Q8_0 v1 fast path and fused SiLU-mul."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch_rdna2
from torch_rdna2.gguf import gguf_linear, gguf_linear_packed, repack_q8_0


def synthetic_q8_raw(n: int, k: int, seed: int = 20261223):
    gen = torch.Generator().manual_seed(seed)
    nsub = k // 32
    nb = n * nsub
    scale = (torch.rand(nb, 1, generator=gen) * 0.03 + 0.004).to(torch.float16)
    codes = torch.randint(-127, 128, (nb, 32), dtype=torch.int8, generator=gen)
    raw = torch.empty((nb, 34), dtype=torch.uint8)
    raw[:, :2] = scale.view(torch.uint8).view(nb, 2)
    raw[:, 2:] = codes.view(torch.uint8).view(nb, 32)
    return raw.reshape(-1)


def expected_packed(raw: torch.Tensor, n: int, k: int) -> torch.Tensor:
    nsub = k // 32
    w = raw.reshape(n, nsub, 34)
    scales = w[:, :, 0:2].contiguous().reshape(n // 32, 32, nsub, 2)
    scales = scales.permute(0, 2, 1, 3).contiguous().reshape(-1)
    codes = w[:, :, 2:].reshape(n // 32, 32, nsub, 8, 4)
    codes = codes.permute(0, 2, 3, 1, 4).contiguous().reshape(-1)
    return torch.cat([codes, scales])


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0),
                     "RDNA2 ROCm required")
class TestPackedQ8V1(unittest.TestCase):
    def test_repack_layout_and_oracle_bitwise(self):
        for (n, k) in [(64, 128), (192, 320)]:
            raw_cpu = synthetic_q8_raw(n, k)
            raw = raw_cpu.cuda()
            packed = repack_q8_0(raw, n, k)
            self.assertTrue(torch.equal(packed.cpu(), expected_packed(raw_cpu, n, k)))
            gen = torch.Generator().manual_seed(7)
            x = (torch.randn((2, 37, k), generator=gen) * 1.7)
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                xd = x.to(dtype).cuda()
                old = gguf_linear(xd, raw, "Q8_0", (n, k), out_dtype=dtype)
                new = gguf_linear_packed(xd, packed, (n, k), out_dtype=dtype)
                self.assertTrue(torch.equal(old, new), f"{n}x{k} {dtype} not bitwise equal")

    def test_packed_candidates_and_bias(self):
        n, k, m = 128, 256, 77
        raw = synthetic_q8_raw(n, k, seed=11).cuda()
        packed = repack_q8_0(raw, n, k)
        bias = (torch.randn(n) * 0.1).cuda()
        x = (torch.randn((m, k)) * 1.2).cuda()
        ref = gguf_linear(x, raw, "Q8_0", (n, k), bias=bias, out_dtype=torch.float32)
        for cand in range(4):
            out = gguf_linear_packed(x, packed, (n, k), bias=bias,
                                     out_dtype=torch.float32, candidate=cand)
            self.assertTrue(torch.equal(out, ref), f"candidate {cand} differs")

    def test_packed_invalid_inputs_fail_closed(self):
        n, k = 128, 256
        packed = repack_q8_0(synthetic_q8_raw(n, k).cuda(), n, k)
        x = torch.randn((8, k), device="cuda")
        with self.assertRaises(ValueError):
            repack_q8_0(torch.empty(n * (k // 32) * 34 - 1, dtype=torch.uint8, device="cuda"), n, k)
        with self.assertRaises(ValueError):
            gguf_linear_packed(x, packed, (n, 192))  # K mismatch
        with self.assertRaises(RuntimeError):
            gguf_linear_packed(x.cpu(), packed, (n, k))
        with self.assertRaises(ValueError):
            gguf_linear_packed(x, packed[:-1], (n, k))

    def test_silu_mul_f32_kernel(self):
        from torch_rdna2._loader import load_extension
        load_extension()
        for n in (1, 3, 5, 17, 1023, 4097, 65536):
            x1 = torch.randn(n, dtype=torch.float32, device="cuda")
            x3 = torch.randn(n, dtype=torch.float32, device="cuda")
            out = torch.empty_like(x1)
            rc = int(torch.ops.torch_rdna2.silu_mul_f32_v1(x1, x3, out))
            self.assertEqual(rc, 0)
            ref = torch.nn.functional.silu(x1) * x3
            torch.testing.assert_close(out, ref, rtol=2e-6, atol=2e-6)

    def test_tuned_table_dispatch(self):
        from torch_rdna2.gguf_tuned import select_candidate
        packed = repack_q8_0(synthetic_q8_raw(128, 256).cuda(), 128, 256)
        x = torch.randn((16, 256), device="cuda")
        cand = select_candidate(16, 128, 256, "fp32", x.device)
        self.assertIn(cand, range(4))
        out = gguf_linear_packed(x, packed, (128, 256), out_dtype=torch.float32, candidate=cand)
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
