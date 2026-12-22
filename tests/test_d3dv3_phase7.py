from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dev/d3dv3"))

from d3dv3_sparse_reuse import decoder_modulation_cache, sparse_window_cache  # noqa: E402


@torch.inference_mode()
def test_sparse_windows_reuse_only_the_matching_tensor_and_partition():
    def partition(coords, window_size, shift):
        return coords + window_size + shift

    module = SimpleNamespace(calc_window_partition=partition)
    coords = torch.arange(8).view(2, 4)
    with sparse_window_cache(module, enabled=True) as stats:
        regular = module.calc_window_partition(coords, 96)
        assert module.calc_window_partition(coords, 96) is regular
        torch.testing.assert_close(module.calc_window_partition(coords, 96, 48), regular + 48)
        assert module.calc_window_partition(coords.clone(), 96) is not regular
        assert stats == {"built": 3, "reused": 1}
    assert module.calc_window_partition is partition


class ChunkedDecoderBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adaLN_modulation = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(4, 6))

    def forward(self, y, *, fail=False):
        chunks = [slice(i, i + 2) for i in range(0, len(y), 2)]
        first = torch.cat([self.adaLN_modulation(y[part])[:, :2] for part in chunks])
        if fail:
            raise ValueError("decoder failed")
        second = torch.cat([self.adaLN_modulation(y[part])[:, 2:] for part in chunks])
        return torch.cat((first, second), dim=1)


@torch.inference_mode()
def test_decoder_modulation_cache_obeys_budget_and_is_scoped_to_one_call():
    block = ChunkedDecoderBlock()
    model = SimpleNamespace(decoder=SimpleNamespace(res_blocks=[block]))
    y = torch.arange(16).view(4, 4).float()
    baseline = block(y)
    changed = block(y + 1)
    one_chunk_bytes = 2 * 6 * 4
    with decoder_modulation_cache(model, one_chunk_bytes) as stats:
        torch.testing.assert_close(block(y), baseline, rtol=0, atol=0)
        torch.testing.assert_close(block(y + 1), changed, rtol=0, atol=0)
        assert stats == {"computed": 6, "reused": 2, "peak_cached_bytes": one_chunk_bytes}
    assert "forward" not in vars(block)
    assert "forward" not in vars(block.adaLN_modulation)

    with pytest.raises(ValueError, match="decoder failed"), decoder_modulation_cache(model, 96):
        block(y, fail=True)
    assert "forward" not in vars(block)
    assert "forward" not in vars(block.adaLN_modulation)
