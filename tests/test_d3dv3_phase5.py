import gc
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dev/d3dv3"), str(ROOT / "dev/torch-rdna2/python")]

from d3dv3_context_cache import context_projection_cache, zero_context_attention  # noqa: E402
from rocm_shim import fill_hole_cuda1  # noqa: E402
from stage_model_files import stage_files  # noqa: E402
from torch_rdna2.adaptive_linear import AdaptiveLinear, adapt_linears, contiguous_key, fingerprint  # noqa: E402
from torch_rdna2.bf16_linear import widened_bf16_linear  # noqa: E402


def test_cli_passes_seed_to_cascade(tmp_path, monkeypatch):
    import pa

    repo = tmp_path / "dev/d3dv3/Direct3D-V3-1.1"
    repo.mkdir(parents=True)
    (repo.parent / "run_d3dv3_cascade.py").touch()
    library = tmp_path / "dev/torch-rdna2/python/torch_rdna2/_lib/librdna2_voxelize.so"
    library.parent.mkdir(parents=True)
    library.touch()
    model = tmp_path / "models/direct3d_v3/Direct3D-V3-1.1"
    model.mkdir(parents=True)
    reference = tmp_path / "input/test_views/front.png"
    reference.parent.mkdir(parents=True)
    Image.new("RGBA", (2, 2)).save(reference)
    coarse = tmp_path / "coarse.glb"
    coarse.touch()
    monkeypatch.setattr(pa, "HERE", str(tmp_path))
    monkeypatch.setattr(pa, "COMFY", str(tmp_path))
    monkeypatch.delenv("PA_D3DV3_REPO", raising=False)
    monkeypatch.delenv("PA_D3DV3_MODEL_DIR", raising=False)
    fable = tmp_path / "local_flash"
    (fable / "fable_attn").mkdir(parents=True)
    (fable / "fable_attn/__init__.py").touch()
    monkeypatch.setenv("PA_D3DV3_FABLE_DIR", str(fable))

    def run(command, *, cwd, env):
        assert Path(cwd) == repo
        assert Path(env["PA_D3DV3_MODEL_DIR"]) == model
        assert Path(env["PYTHONPATH"].split(":")[0]) == fable
        assert command[5:] == ["512", "--seed", "12345"]
        output = Path(command[4])
        output.parent.mkdir(parents=True)
        output.touch()
        return pa.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pa.subprocess, "run", run)
    assert Path(pa.d3dv3("test", str(coarse), resolution=512, seed=12345)).is_file()


def test_hole_shim_applies_edge_limit_to_complete_loops():
    square = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    vertices = torch.cat((square, square * 0.25 + 3))
    boundary = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    boundary = torch.cat((boundary, boundary + 4))
    faces = torch.empty((0, 3), dtype=torch.int32)
    assert fill_hole_cuda1(vertices, faces, boundary, boundary).shape == (4, 3)
    capped = fill_hole_cuda1(vertices, faces, boundary, boundary, max_edge_length=1.1)
    assert capped.shape == (2, 3)
    assert set(capped.flatten().tolist()) == {4, 5, 6, 7}
    directed_edges = {edge for a, b, c in capped.tolist() for edge in ((a, b), (b, c), (c, a))}
    assert {(4, 5), (5, 6), (6, 7), (7, 4)} <= directed_edges


def test_context_cache_is_bounded_and_restores_forward_on_error():
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_k = torch.nn.Linear(8, 4)
            self.to_v = torch.nn.Linear(8, 4)

    model = torch.nn.Module()
    block = torch.nn.Module()
    block.attn2 = Attention()
    model.blocks = torch.nn.ModuleList([block])
    k, v = block.attn2.to_k, block.attn2.to_v
    forward = k.forward
    k.forward = forward  # Preserve the enclosing backend's instance override.
    with torch.inference_mode(), pytest.raises(RuntimeError, match="sample failed"):
        x = torch.ones(2, 8)
        alternate = x.clone()
        with context_projection_cache(model, budget=32) as stats:
            first = k(x)
            assert k(x) is first
            torch.testing.assert_close(k(alternate), first)
            assert v(x) is not v(x)
            assert stats == {"hits": 1, "misses": 4, "cached_bytes": 32}
            raise RuntimeError("sample failed")
    assert vars(k)["forward"] is forward
    assert "forward" not in vars(v)


@torch.inference_mode()
def test_zero_context_attention_reuses_only_verified_finite_output():
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_k = torch.nn.Linear(3, 3, bias=False)
            self.to_v = torch.nn.Linear(3, 3, bias=False)
            self.calls = 0

        def forward(self, x, y, layout, layout_y=None):
            self.calls += 1
            self.to_k(y)
            self.to_v(y)
            return x * y.sum() + 2

    model = torch.nn.Module()
    block = torch.nn.Module()
    block.attn2 = Attention()
    model.blocks = torch.nn.ModuleList([block])
    attention = block.attn2
    x = torch.arange(12).view(4, 3).float()
    zero = torch.zeros(1, 2, 3)
    condition = torch.ones_like(zero)
    layout = [slice(0, 4)]

    zero_contexts = {}
    with (pytest.raises(RuntimeError, match="sampling failed"),
          zero_context_attention(model, zero_contexts) as stats,
          context_projection_cache(model, 1024, zero_contexts=zero_contexts) as projections):
        first = attention(x, zero, layout)
        torch.testing.assert_close(attention(x + 10, zero, layout), first)
        torch.testing.assert_close(attention(x, condition, layout), x * 6 + 2)
        nonfinite = x.clone()
        nonfinite[0, 0] = torch.nan
        assert attention(nonfinite, zero, layout)[0, 0].isnan()
        torch.testing.assert_close(attention(x, zero.clone(), layout), first)
        assert stats == {"verified_layers": 2, "reused_calls": 1}
        assert projections == {"hits": 0, "misses": 2, "cached_bytes": 48}
        assert attention.calls == 4
        raise RuntimeError("sampling failed")

    assert "forward" not in vars(attention)
    attention.to_v = torch.nn.Linear(3, 3, bias=True)
    with zero_context_attention(model, {}) as stats:
        attention(x, zero, layout)
        assert stats == {"verified_layers": 0, "reused_calls": 0}


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="ROCm GPU required")
@torch.inference_mode()
def test_context_cache_is_scoped_and_releases_tensors():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn2 = torch.nn.Module()
            self.attn2.to_k = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16, device="cuda")
            self.attn2.to_v = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16, device="cuda")

    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([Block()])
    projection = model.blocks[0].attn2.to_k
    x = torch.randn(2, 8, dtype=torch.bfloat16, device="cuda")
    warmup = projection(x)  # Allocate one-time BLAS workspace before the baseline.
    del warmup
    gc.collect()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    with context_projection_cache(model, 1 << 20) as first:
        cached = projection(x)
        assert projection(x) is cached
        distinct = projection(x.clone())
        assert distinct is not cached
        assert first["hits"] == 1 and first["misses"] == 2
    del cached, distinct
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() <= baseline
    with torch.no_grad():
        projection.weight.copy_(torch.zeros_like(projection.weight))
    with context_projection_cache(model, 1 << 20) as second:
        changed = projection(x)
        assert torch.equal(changed, torch.zeros_like(changed))
        assert second["hits"] == 0 and second["misses"] == 1
    del changed
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() <= baseline

    cpu_model = torch.nn.Module()
    cpu_block = torch.nn.Module()
    cpu_block.attn2 = torch.nn.Module()
    cpu_block.attn2.to_k = torch.nn.Linear(8, 4, dtype=torch.float32)
    cpu_block.attn2.to_v = torch.nn.Linear(8, 4, dtype=torch.float32)
    cpu_model.blocks = torch.nn.ModuleList([cpu_block])
    cpu_x = torch.randn(2, 8)
    with context_projection_cache(cpu_model, 1024) as stats:
        first = cpu_block.attn2.to_k(cpu_x)
        assert cpu_block.attn2.to_k(cpu_x) is first
        assert stats["hits"] == 1 and stats["cached_bytes"] <= 1024


def test_model_files_are_local_verified_copies(tmp_path):
    model, encoder, output = (tmp_path / name for name in ("model", "encoder", "staged"))
    model.mkdir()
    encoder.mkdir()
    index = {}
    for stage in (512, 1024, 1536):
        key = f"shape_transformers_{stage}"
        index[key] = key
        (model / key).mkdir()
        (model / key / "config.json").write_text("{}")
        blob = tmp_path / f"weights-{stage}"
        blob.write_bytes(str(stage).encode())
        (model / key / "model.safetensors").symlink_to(blob)
    (model / "config.json").write_text("{}")
    (model / "model_index.json").write_text(json.dumps(index))
    (encoder / "config.json").write_text("{}")
    (encoder / "model.safetensors").write_bytes(b"dino")
    stage_files(model, encoder, output)
    manifest = json.loads((output / "manifest.json").read_text())
    weight = output / "model/shape_transformers_1024/model.safetensors"
    assert weight.read_bytes() == b"1024" and not weight.is_symlink()
    assert manifest[str(weight.relative_to(output))]["source"] == str(tmp_path / "weights-1024")
    with pytest.raises(FileExistsError):
        stage_files(model, encoder, output)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="ROCm GPU required")
@torch.inference_mode()
def test_offline_dispatch_cache_memory_and_layout(tmp_path):
    model = torch.nn.Linear(32, 64, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(4, 8, 32, dtype=torch.bfloat16, device="cuda")
    key = contiguous_key(32, 64, 32, True)
    device = model.weight.device
    ident = fingerprint(device)
    table = tmp_path / "tuning.json"
    table.write_text(json.dumps({"schema": 1, "hardware": ident, "decisions": {key: "widened"}}))
    expected = widened_bf16_linear(x, model.weight, model.bias)
    original = model.forward
    size = 4 * (model.weight.numel() + model.bias.numel())
    backend = AdaptiveLinear(device, table=table, weight_cache_bytes=size)
    with adapt_linears(model, backend, reuse_weight=True) as stats:
        for _ in range(2):
            torch.testing.assert_close(model(input=x), expected, rtol=0, atol=0)
        noncontiguous = x.transpose(0, 1)
        torch.testing.assert_close(model(noncontiguous), original(noncontiguous), rtol=0, atol=0)
        assert stats[f"widened:offline_table:{key}"] == 2
        assert stats["reference:unsupported_input:unsupported"] == 1
        assert stats["weight_cache_hit"] == stats["weight_cache_insert"] == 1
        assert backend.cache_bytes == size
        with pytest.raises(ValueError, match="expects input on cuda"):
            model(x.cpu())
    assert model.forward == original and backend.cache_bytes == 0
    limited = AdaptiveLinear(device, table=table, workspace_limit_bytes=0)
    torch.testing.assert_close(limited(x, model.weight, model.bias), original(x), rtol=0, atol=0)
    assert limited.stats[f"reference:workspace_budget:{key}"] == 1
    table.write_text(json.dumps({"schema": 1, "hardware": ident, "decisions": {key: "wave32"}}))
    unaligned = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)[1:].view(x.shape)
    unaligned.copy_(x)
    wave32 = AdaptiveLinear(device, table=table)
    torch.testing.assert_close(wave32(unaligned, model.weight, model.bias), original(unaligned), rtol=0, atol=0)
    assert wave32.stats[f"reference:wave32_layout:{key}"] == 1
    table.write_text(json.dumps({"schema": 1, "hardware": dict(ident, torch="other"), "decisions": {key: "widened"}}))
    mismatched = AdaptiveLinear(device, table=table)
    torch.testing.assert_close(mismatched(x, model.weight, model.bias), original(x), rtol=0, atol=0)
    assert mismatched.table_status == "hardware_or_software_mismatch"
    assert mismatched.stats[f"reference:unmeasured_shape:{key}"] == 1
