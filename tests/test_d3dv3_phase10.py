from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dev/d3dv3"), str(ROOT / "dev/torch-rdna2/python")]

from d3dv3_context_cache import zero_context_attention  # noqa: E402
from d3dv3_prepared_attention import prepared_attention  # noqa: E402
from torch_rdna2.rotary_d96 import load_rotary_d96, rotary_d96  # noqa: E402


def flash_varlen(q, k, v, cu_q, cu_k, max_q, max_k):
    assert cu_q.tolist() == [0, max_q] and cu_k.tolist() == [0, max_k]
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    return (q + k.mean(0)) * v.mean(0)


class CrossAttention(nn.Module):
    qdim = 4
    num_heads = head_dim = 2

    def __init__(self):
        super().__init__()
        self.to_q = nn.Identity()
        self.to_k = nn.Identity()
        self.to_v = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        self.to_v.weight.data.copy_(torch.eye(4))
        self.q_norm = self.k_norm = nn.Identity()
        self.out_proj = nn.Identity()

    def forward(self, x, y, layout, layout_y=None):
        q = x.reshape(-1, 2, 2)
        k = y.reshape(-1, 2, 2)
        v = self.to_v(y).reshape(-1, 2, 2)
        return ((q + k.mean(0)) * v.mean(0)).reshape(-1, 4)


class Rotary(nn.Module):
    dim = freq_dim = 1
    head_dim = 2

    def __init__(self):
        super().__init__()
        self.freqs = torch.ones(1)

    def _get_phases(self, positions):
        return positions.view(-1, 1).float()

    def _rotary_embedding(self, x, phases):
        return x + phases[:, None, :]

    def forward(self, q, k, indices):
        phases = self._get_phases(indices.reshape(-1))
        return self._rotary_embedding(q, phases), self._rotary_embedding(k, phases)


@torch.inference_mode()
def test_prepared_attention_respects_budget_and_zero_context_scope():
    attention = CrossAttention()
    first, second = Rotary(), Rotary()
    block = SimpleNamespace(attn2=attention, attn1=SimpleNamespace(rope=first))
    decoder_block = SimpleNamespace(attn1=SimpleNamespace(rope=second))
    denoiser = SimpleNamespace(blocks=[block], decoder=SimpleNamespace(res_blocks=[decoder_block]))
    flash = SimpleNamespace(flash_attn_varlen_func=flash_varlen)
    x = torch.ones(5, 4, dtype=torch.bfloat16)
    positive = torch.ones(1, 3, 4, dtype=torch.bfloat16)
    zero = torch.zeros_like(positive)
    layout = [slice(0, len(x))]
    coords = torch.arange(len(x)).reshape(-1, 1)
    query = torch.ones(5, 1, 2)
    unwrapped = attention(x, positive, layout)
    zero_contexts = {}

    with (prepared_attention(denoiser, flash, enabled=True, budget=48, zero_contexts=zero_contexts) as stats,
          zero_context_attention(denoiser, zero_contexts, wrap_existing=True) as zero_stats):
        torch.testing.assert_close(attention(x, positive, layout), unwrapped)
        torch.testing.assert_close(attention(x, positive, layout), unwrapped)
        torch.testing.assert_close(attention(x, positive.clone(), layout), unwrapped)
        assert attention(x, zero, layout).count_nonzero() == 0
        assert attention(x, zero, layout).count_nonzero() == 0
        assert stats["prepared_pairs"] == stats["reused_pairs"] == 1
        assert stats["cached_bytes"] == 48
        assert zero_stats == {"verified_layers": 1, "reused_calls": 1}

        a, _ = first(query, query, coords[:])
        b, _ = second(query, query, coords[:])
        torch.testing.assert_close(a, b)
        assert stats["prepared_phases"] == stats["reused_phases"] == 1
        second(query, query, coords.clone())
        assert stats["prepared_phases"] == 2

    assert all("forward" not in vars(module) for module in (attention, first, second))


def _gfx1030():
    return (bool(torch.version.hip) and torch.cuda.is_available()
            and torch.cuda.get_device_properties().gcnArchName.split(":")[0] == "gfx1030")


@pytest.mark.skipif(not _gfx1030(), reason="gfx1030 ROCm GPU required")
@torch.inference_mode()
def test_rotary_d96_matches_complex_multiply_for_strided_qk():
    try:
        load_rotary_d96()
    except RuntimeError as error:
        pytest.skip(str(error))
    gen = torch.Generator(device="cuda").manual_seed(2026)
    q, k, _ = torch.randn(257, 3, 16, 96, dtype=torch.bfloat16, device="cuda", generator=gen).unbind(1)
    angles = torch.rand(257, 48, device="cuda", generator=gen)
    phases = torch.polar(torch.ones_like(angles), angles)
    for x, out in zip((q, k), rotary_d96(q, k, phases)):
        ref = torch.view_as_complex(x.float().reshape(257, 16, 48, 2)) * phases[:, None]
        expected = torch.view_as_real(ref).reshape(x.shape).bfloat16()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
