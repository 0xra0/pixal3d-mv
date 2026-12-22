from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev/d3dv3"))

from d3dv3_context_cache import zero_context_attention  # noqa: E402


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_v = torch.nn.Linear(2, 2, bias=False)
        self.calls = 0

    def forward(self, x, y, layout, layout_y=None):
        self.calls += 1
        return x * y.sum() + 2


class Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for block in self.blocks:
            block.attn2 = Attention()
        self.calls = 0

    def forward(self, first, second, context):
        self.calls += 1
        return tuple(block.attn2(x, context, [slice(0, len(x))])
                     for block, x in zip(self.blocks, (first, second)))


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
@torch.inference_mode()
def test_batched_checks_replay_nonfinite_pass_with_original_guard(value, device):
    model = Denoiser().eval().to(device=device, dtype=torch.bfloat16)
    finite = torch.ones(3, 2, device=device, dtype=torch.bfloat16)
    bad = finite.clone()
    bad[1, 0] = value
    zero = torch.zeros(1, 1, 2, device=device, dtype=finite.dtype)

    with zero_context_attention(model, {}, batch_checks=True) as stats:
        verified = model(finite, finite, zero)
        torch.testing.assert_close(model(finite + 3, finite, zero), verified, rtol=0, atol=0)
        assert model.calls == 2
        assert stats["reused_calls"] == 2
        assert stats["batch_readbacks"] == 1

        expected = bad * zero.sum() + 2
        first, second = model(bad, finite, zero)
        torch.testing.assert_close(first, expected, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(second, verified[1], rtol=0, atol=0)
        assert model.calls == 4
        assert [block.attn2.calls for block in model.blocks] == [2, 1]
        assert stats == {"verified_layers": 2, "reused_calls": 3, "batch_readbacks": 2, "replayed_forwards": 1}

    assert "forward" not in vars(model)
    assert all("forward" not in vars(block.attn2) for block in model.blocks)
