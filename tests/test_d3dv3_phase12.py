import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dev/d3dv3"), str(ROOT / "dev/torch-rdna2/python")]


def test_sdf_comparison_matches_only_shared_patches(tmp_path):
    pytest.importorskip("open3d")
    from compare_phase4 import sdf_comparison

    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save({
        "coords": torch.tensor([[0, 1, 0, 0], [0, 2, 0, 0], [0, 3, 0, 0]], dtype=torch.int32),
        "sdf": torch.tensor([[0.5], [-0.5], [1.0]]),
    }, a)
    torch.save({
        "coords": torch.tensor([[0, 2, 0, 0], [0, 4, 0, 0], [0, 1, 0, 0]], dtype=torch.int32),
        "sdf": torch.tensor([[0.5], [-1.0], [0.5]]),
    }, b)

    result = sdf_comparison(a, b)

    assert not result["coordinates_equal"]
    assert result["patch_counts"] == {"baseline": 3, "candidate": 3, "shared": 2}
    assert "rmse" not in result
    assert result["shared_patch_errors"]["rmse"] == pytest.approx(2 ** -0.5)
    assert result["shared_patch_errors"]["sign_flip_fraction"] == 0.5


@torch.inference_mode()
def test_encoder_attention_matches_fp16_math_with_strided_values():
    if (not torch.cuda.is_available() or not torch.version.hip
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030"):
        pytest.skip("Requires gfx1030")
    from d3dv3_encoder_attention import dino_rdna2_sdpa

    rng = torch.Generator(device="cuda").manual_seed(2026)
    q = torch.randn((1, 20, 519, 64), device="cuda", dtype=torch.float16, generator=rng)
    k = torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=rng)
    v = torch.randn((1, 519, 20, 64), device=q.device, dtype=q.dtype, generator=rng).transpose(1, 2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=0.125)

    actual = dino_rdna2_sdpa(q, k, v, scale=0.125)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=5e-4)
    with pytest.raises(ValueError, match="without dropout"):
        dino_rdna2_sdpa(q, k, v, dropout_p=0.1)


def test_packed_window_offsets_reuse_offsets_and_preserve_order():
    from d3dv3_attention_layout import packed_window_offsets

    uploads = []

    def flash(qkv, cu, longest):
        uploads.append(cu)
        lengths = cu.diff()
        assert longest == max(lengths)
        return qkv[:, 0] + lengths.repeat_interleave(lengths)[:, None, None]

    def reference(qkv, window_size, partition):
        return qkv[:, 0]

    module = SimpleNamespace(
        sparse_windowed_scaled_dot_product_self_attention=reference,
        flash_attn=SimpleNamespace(flash_attn_varlen_qkvpacked_func=flash),
    )
    qkv = torch.arange(12).reshape(4, 3, 1, 1)
    order = torch.tensor([2, 0, 3, 1])
    inverse = order.argsort()
    partition = order, inverse, [1, 3]
    with torch.inference_mode(), packed_window_offsets(module, enabled=True) as stats:
        attend = module.sparse_windowed_scaled_dot_product_self_attention
        for _ in range(2):
            torch.testing.assert_close(attend(qkv, 3, partition).flatten(), torch.tensor([3, 6, 7, 12]))
        torch.testing.assert_close(attend(qkv, 3, (order, inverse, [3, 1])).flatten(),
                                   torch.tensor([3, 4, 9, 12]))
        torch.testing.assert_close(attend(qkv, 2, (order, inverse, [2, 2])), qkv[:, 0])
        assert uploads[0] is uploads[1]
        assert stats == {"uploads": 2, "reused": 1}
    assert module.sparse_windowed_scaled_dot_product_self_attention is reference
