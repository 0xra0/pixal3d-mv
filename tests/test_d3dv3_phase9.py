from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dev/d3dv3"), str(ROOT / "dev/torch-rdna2/python")]

from d3dv3_fused_trunk import native_layer_norm  # noqa: E402
from torch_rdna2.trunk_pointwise import load_trunk_pointwise, trunk_pointwise  # noqa: E402


def _gfx1030():
    return (bool(torch.version.hip) and torch.cuda.is_available()
            and torch.cuda.get_device_properties().gcnArchName.split(":")[0] == "gfx1030")


@pytest.mark.skipif(not _gfx1030(), reason="gfx1030 ROCm GPU required")
@torch.inference_mode()
def test_pointwise_and_norm_preserve_bf16_rounding():
    try:
        load_trunk_pointwise()
    except RuntimeError as error:
        pytest.skip(str(error))

    generator = torch.Generator(device="cuda").manual_seed(2026)

    def sample(rows):
        return torch.randn(rows, 1536, generator=generator, device="cuda", dtype=torch.bfloat16)

    x, base, scale, shift, gate = sample(127), sample(127), sample(1), sample(1), sample(1)
    norm = torch.nn.LayerNorm(1536, eps=1e-6, dtype=torch.bfloat16, device="cuda")
    norm.weight.copy_(sample(1)[0])
    norm.bias.copy_(sample(1)[0])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference_norm = F.layer_norm(x.float(), (1536,), norm.weight.float(), norm.bias.float(), norm.eps).bfloat16()
        assert torch.equal(native_layer_norm(norm, x).view(torch.int16), reference_norm.view(torch.int16))
        torch.testing.assert_close(trunk_pointwise(x, scale, shift, residual=False),
                                   x * (1 + scale) + shift, atol=0, rtol=0)
        torch.testing.assert_close(trunk_pointwise(x, gate, base, residual=True),
                                   base + x * gate, atol=0, rtol=0)

        x[0, :2] = torch.tensor([float("inf"), float("nan")], device="cuda", dtype=x.dtype)
        gate[0, 0] = 0
        torch.testing.assert_close(trunk_pointwise(x, gate, base, residual=True),
                                   base + x * gate, atol=0, rtol=0, equal_nan=True)
