from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dev/d3dv3"))

from d3dv3_attention_layout import separate_window_qkv  # noqa: E402


class WindowAttention(nn.Module):
    num_heads = 4
    head_dim = 2

    def __init__(self):
        super().__init__()
        self.out_proj = nn.Identity()
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()

    def to_q(self, x):
        return x + 1

    def to_k(self, x):
        return x + 2

    def to_v(self, x):
        return x + 3

    def rope(self, q, k, index):
        return q + index[:, :1, None], k

    def forward(self, x, index, window_size, window_cache):
        return x


def test_separate_window_qkv_preserves_geometry_and_offsets():
    def dense(q, k, v):
        return q + k.mean(dim=-3, keepdim=True) + v

    calls = []

    def varlen(q, k, v, cu_q, cu_k, max_q, max_k):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert cu_q is cu_k and max_q == max_k == 3
        calls.append(cu_q)
        bounds = cu_q.tolist()
        return torch.cat([dense(q[a:b], k[a:b], v[a:b]) for a, b in zip(bounds, bounds[1:])])

    flash = SimpleNamespace(flash_attn_func=dense, flash_attn_varlen_func=varlen)
    attention = WindowAttention()
    denoiser = SimpleNamespace(blocks=[SimpleNamespace(attn1=attention)], decoder=SimpleNamespace(res_blocks=[]))
    x = torch.arange(32).reshape(4, 8).bfloat16()
    index = torch.arange(16).reshape(4, 4).bfloat16()
    order0 = torch.tensor([2, 0, 3, 1])
    order1 = torch.tensor([3, 2, 1, 0])
    partitions = (order0, order0.argsort(), [2, 2]), (order1, order1.argsort(), [1, 3])

    expected = torch.empty_like(x)
    for rows, cols in (([2, 0], slice(0, 4)), ([3, 1], slice(0, 4)),
                       ([3], slice(4, 8)), ([2, 1, 0], slice(4, 8))):
        q = (x[rows, cols] + 1) + index[rows, 1:2]
        k = (x[rows, cols] + 2).mean(dim=0, keepdim=True)
        expected[rows, cols] = (q + k) + (x[rows, cols] + 3)

    with pytest.raises(ValueError, match="stage stopped"), separate_window_qkv(denoiser, flash, enabled=True) as stats:
        assert attention(x, index, 2, partitions) is x
        with torch.inference_mode():
            for _ in range(2):
                torch.testing.assert_close(attention(x, index, 2, partitions), expected, rtol=0, atol=0)
        assert stats == {"calls": 2}
        assert calls[0] is calls[1]
        raise ValueError("stage stopped")
    assert "forward" not in vars(attention)
