import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dev/d3dv3"), str(ROOT / "dev/torch-rdna2/python")]

from d3dv3_linear import denoiser_linears  # noqa: E402
from torch_rdna2.bf16_linear import bf16_linear, widened_bf16_linear  # noqa: E402


def test_reference_mode_preserves_linear_and_checks_mode():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    forward = model[0].forward
    with denoiser_linears(model, 1536, "reference") as calls:
        assert model[0].forward == forward
        torch.testing.assert_close(model(torch.ones(2, 4)), forward(torch.ones(2, 4)))
    assert calls == {}
    with pytest.raises(ValueError, match="Unknown"):
        with denoiser_linears(model, 1536, "other"):
            pass


def gfx1030():
    return (torch.version.hip and torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1030")


@pytest.mark.skipif(not gfx1030(), reason="gfx1030 ROCm required")
@torch.inference_mode()
def test_widened_linear_keeps_bf16_exponent_range_inside_autocast():
    # FP16 would overflow the large activations and round the small ones to
    # zero. BF16 represents both before they are widened to FP32.
    x = torch.tensor([[2.0**22, 2.0**-25], [2.0**19, -2.0**-25]], device="cuda").bfloat16()
    w = torch.tensor([[2.0**-20, 0], [0, 2]], device="cuda").bfloat16()
    b = torch.tensor([0.5, 0], device="cuda").bfloat16()
    expected = torch.tensor([[4.5, 2.0**-24], [1.0, -2.0**-24]], device="cuda").bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = widened_bf16_linear(x, w, b)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not gfx1030(), reason="gfx1030 ROCm required")
@torch.inference_mode()
def test_denoiser_dispatch_only_in_1536_scope_and_restores_after_error():
    layer = torch.nn.Linear(1536, 4096, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(2026)
    x = torch.randn((1024, 1536), device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x, layer.weight, layer.bias)
    forward = layer.forward
    with denoiser_linears(layer, 1024, "widened") as calls:
        assert layer.forward == forward
        assert calls == {}
    with pytest.raises(RuntimeError, match="sentinel"):
        with denoiser_linears(layer, 1536, "widened") as calls:
            actual = layer(x)
            assert actual.dtype == ref.dtype
            assert (actual.float() - ref.float()).square().mean().sqrt().item() < 0.0002
            assert calls == {"1024,4096,1536": 1}
            layer(x[:1])
            assert calls == {"1024,4096,1536": 1}
            raise RuntimeError("sentinel")
    assert layer.forward == forward


@pytest.mark.skipif(not gfx1030(), reason="gfx1030 ROCm required")
@torch.inference_mode()
def test_wave32_kernel_handles_partial_output_tiles():
    module = importlib.util.find_spec("torch_rdna2.bf16_linear")
    if not (Path(module.origin).parent / "_lib/librdna2_bf16_linear.so").is_file():
        pytest.skip("build_bf16_linear.py required for research kernel test")
    x = torch.arange(131 * 16, device="cuda").reshape(131, 16).remainder(7).bfloat16()
    w = torch.arange(69 * 16, device="cuda").reshape(69, 16).remainder(5).bfloat16()
    bias = torch.arange(69, device="cuda").bfloat16()
    expected = F.linear(x.float(), w.float(), bias.float()).bfloat16()
    torch.testing.assert_close(bf16_linear(x, w, bias), expected, atol=0, rtol=0)
