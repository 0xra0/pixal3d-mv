#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Guarded tests for the native Ideogram D=256 attention and per-row activation kernels."""
from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch_rdna2
from torch_rdna2._loader import load_extension
from torch_rdna2.gguf import (
    gguf_linear_packed, gguf_linear_packed_row, quantize_q8_0_row, quantize_q8_1, repack_q8_0,
)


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


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0),
                     "RDNA2 ROCm required")
class TestIdeogramOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_extension()

    def test_native_attention_d256_reference_and_tail(self):
        for n in (128, 300):
            torch.manual_seed(7 + n)
            b, h, d = 1, 3, 256
            q = (torch.randn(b, h, n, d, device="cuda", dtype=torch.float16) * 0.3)
            k = (torch.randn_like(q) * 0.3)
            v = (torch.randn_like(q) * 0.3)
            npp = ((n + 127) // 128) * 64
            vp = torch.empty(b * h * npp * d, device="cuda", dtype=torch.int32)
            out = torch.empty(b, h, n, d, device="cuda", dtype=torch.float32)
            scale = 1.0 / math.sqrt(d)
            rc = int(torch.ops.torch_rdna2.sdpa_ideogram_d256(
                q, k, v, out, vp, scale * math.log2(math.e)))
            self.assertEqual(rc, 0)
            self.assertTrue(torch.isfinite(out).all())
            s = (q.float() @ k.float().transpose(-1, -2)) * scale
            ref = torch.softmax(s, dim=-1) @ v.float()
            self.assertLess((out - ref).abs().max().item(), 2e-4)
            self.assertLess((out - ref).abs().mean().item(), 2e-5)

    def test_native_attention_hip_graph_capture(self):
        n, b, h, d = 256, 1, 2, 256
        torch.manual_seed(11)
        q = (torch.randn(b, h, n, d, device="cuda", dtype=torch.float16) * 0.3)
        k = torch.randn_like(q) * 0.3
        v = torch.randn_like(q) * 0.3
        npp = ((n + 127) // 128) * 64
        vp = torch.empty(b * h * npp * d, device="cuda", dtype=torch.int32)
        out = torch.empty(b, h, n, d, device="cuda", dtype=torch.float32)
        scale = (1.0 / math.sqrt(d)) * math.log2(math.e)

        def run():
            return torch.ops.torch_rdna2.sdpa_ideogram_d256(q, k, v, out, vp, scale)

        run()
        torch.cuda.synchronize()
        eager = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        torch.cuda.synchronize()
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))

    def test_native_attention_strided_f32_matches_contiguous(self):
        n, b, h, d = 200, 1, 3, 256
        torch.manual_seed(17)
        q = torch.randn(b, h, n, d, device="cuda", dtype=torch.float32) * 0.3
        k = torch.randn_like(q) * 0.3
        qkv = torch.randn(b, n, 3, h, d, device="cuda", dtype=torch.float32) * 0.3
        v = qkv[:, :, 2].transpose(1, 2)  # strided interleaved QKV view
        npp = ((n + 127) // 128) * 64
        k16 = torch.empty(b * n * h * d, device="cuda", dtype=torch.float16)
        vp = torch.empty(b * h * npp * d, device="cuda", dtype=torch.int32)
        out_blhd = torch.empty((b, n, h, d), device="cuda", dtype=torch.float32)
        scale = (1.0 / math.sqrt(d)) * math.log2(math.e)
        rc = int(torch.ops.torch_rdna2.sdpa_ideogram_d256_strided_f32(
            q, k, v, out_blhd, k16, vp, scale))
        self.assertEqual(rc, 0)
        out_old = torch.empty(b, h, n, d, device="cuda", dtype=torch.float32)
        vp2 = torch.empty(b * h * npp * d, device="cuda", dtype=torch.int32)
        rc2 = int(torch.ops.torch_rdna2.sdpa_ideogram_d256(
            q.half(), k.half(), v.half().contiguous(), out_old, vp2, scale))
        self.assertEqual(rc2, 0)
        self.assertTrue(torch.equal(out_blhd.permute(0, 2, 1, 3), out_old))

    def test_fused_silu_mul_quant_bitwise(self):
        from torch_rdna2.gguf import quantize_q8_1
        torch.manual_seed(31)
        for rows, k in ((17, 256), (65, 512)):
            x1 = torch.randn(rows, k, device="cuda", dtype=torch.float32)
            x3 = torch.randn_like(x1)
            q = torch.empty((rows, k), device="cuda", dtype=torch.int8)
            ds = torch.empty((rows, k // 32, 2), device="cuda", dtype=torch.float32)
            rc = int(torch.ops.torch_rdna2.silu_mul_quant_f32_v1(x1, x3, q, ds))
            self.assertEqual(rc, 0)
            out = torch.empty_like(x1)
            rc2 = int(torch.ops.torch_rdna2.silu_mul_f32_v1(x1, x3, out))
            self.assertEqual(rc2, 0)
            qr, dsr = quantize_q8_1(out)
            self.assertTrue(torch.equal(q, qr))
            self.assertTrue(torch.equal(ds, dsr))

    def test_fused_norm_scale_and_residual(self):
        d = 4608
        rows = 32
        torch.manual_seed(23)
        x = torch.randn(1, rows, d, device="cuda", dtype=torch.float32)
        y = torch.randn_like(x)
        w = torch.randn(d, device="cuda", dtype=torch.float32)
        sc = torch.randn(1, 1, d, device="cuda", dtype=torch.float32)
        gate = torch.randn(1, 1, d, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        rc = int(torch.ops.torch_rdna2.rmsnorm_scale_f32_v1(
            x.reshape(rows, d), w, sc, out.reshape(rows, d), 1e-5, 1, rows))
        self.assertEqual(rc, 0)
        ref = torch.nn.functional.rms_norm(x, (d,), w, 1e-5) * sc
        self.assertLess((out - ref).abs().max().item(), 2e-4)
        out2 = torch.empty_like(x)
        rc2 = int(torch.ops.torch_rdna2.residual_add_norm_scale_f32_v1(
            x.reshape(rows, d), y.reshape(rows, d), w, gate,
            out2.reshape(rows, d), 1e-5, 1, rows))
        self.assertEqual(rc2, 0)
        ref2 = x + gate * torch.nn.functional.rms_norm(y, (d,), w, 1e-5)
        self.assertLess((out2 - ref2).abs().max().item(), 2e-4)

    def test_per_row_quant_and_gemm(self):
        n, k, m = 128, 256, 64
        raw_cpu = synthetic_q8_raw(n, k, seed=3)
        raw = raw_cpu.cuda()
        packed = repack_q8_0(raw, n, k)
        torch.manual_seed(5)
        x = torch.randn(m, k, device="cuda", dtype=torch.float32)
        q, sc = quantize_q8_0_row(x)
        self.assertEqual(q.shape, (m, k))
        self.assertEqual(sc.shape, (m,))
        # Oracle per-row int8 quantization.
        a = x.abs().amax(dim=1)
        inv = torch.where(a > 0, 127.0 / a, torch.zeros_like(a))
        qref = torch.clamp(torch.round(x * inv[:, None]), -127, 127).to(torch.int8)
        self.assertTrue(torch.equal(q, qref))
        self.assertTrue(torch.allclose(sc, a / 127.0, atol=1e-7, rtol=1e-6))
        out = gguf_linear_packed_row(x, packed, (n, k), out_dtype=torch.float32,
                                     quantized=(q, sc))
        # Exact reference: weights decoded from the packed layout.
        w = raw_cpu.reshape(n, k // 32, 34)
        scales = w[:, :, :2].contiguous().view(torch.float16).reshape(n, k // 32, 1)
        codes = w[:, :, 2:].contiguous().view(torch.int8).reshape(n, k // 32, 32)
        wd = (codes.float() * scales.float()).reshape(n, k).cuda()
        ref = (q.float() * sc[:, None]) @ wd.T
        self.assertLess((out - ref).abs().max().item(), 2e-4)

    def test_row_vs_exact_accuracy_budget(self):
        n, k, m = 128, 512, 64
        packed = repack_q8_0(synthetic_q8_raw(n, k, seed=9).cuda(), n, k)
        x = torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.5
        q, ds = quantize_q8_1(x)
        qr, sc = quantize_q8_0_row(x)
        o_exact = gguf_linear_packed(x, packed, (n, k), out_dtype=torch.float32, quantized=(q, ds))
        o_row = gguf_linear_packed_row(x, packed, (n, k), out_dtype=torch.float32, quantized=(qr, sc))
        rel = ((o_row - o_exact).pow(2).mean().sqrt() / o_exact.pow(2).mean().sqrt()).item()
        self.assertLess(rel, 0.05)


if __name__ == "__main__":
    unittest.main()
