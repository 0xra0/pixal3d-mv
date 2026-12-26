"""GPU regression coverage for Direct3D-V3's surface-to-voxel extension."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("resolution", (256, 512, 1024, 1536))
def test_texture_cover_emits_exact_triangle_voxel_pairs(resolution):
    if not torch.cuda.is_available():
        pytest.skip("Texture voxelization requires a GPU")
    extension = pytest.importorskip("direct3d_texture_voxelization")

    flat = torch.tensor([
        [5.125, 7.125, 11.5],
        [6.750, 7.125, 11.5],
        [5.125, 8.750, 11.5],
    ])
    sloped = torch.tensor([
        [5.25, 7.25, 11.9],
        [5.75, 7.25, 12.1],
        [5.25, 7.75, 11.9],
    ])
    corner = torch.tensor([
        [0.125, 0.125, 0.5],
        [0.750, 0.125, 0.5],
        [0.125, 0.750, 0.5],
    ]) + resolution - 1
    triangles = torch.stack((flat, sloped, sloped.roll(1, dims=1), corner, flat[:1].expand_as(flat)))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        triangles = (triangles / resolution).to("cuda")
        empty = torch.empty(0, dtype=torch.int64, device=triangles.device)
        counts = extension.cover(triangles, resolution, empty, -1)
        offsets = counts.cumsum(0) - counts
        packed = extension.cover(triangles, resolution, offsets, int(counts.sum()))
    stream.synchronize()

    assert counts.cpu().tolist() == [3, 2, 2, 1, 0]
    expected = [
        (0, (5, 7, 11)), (0, (5, 8, 11)), (0, (6, 7, 11)),
        (1, (5, 7, 11)), (1, (5, 7, 12)),
        (2, (11, 5, 7)), (2, (12, 5, 7)),
        (3, (resolution - 1,) * 3),
    ]
    bits = extension.triangle_bits
    actual = [(key & ((1 << bits) - 1), key >> bits) for key in packed.cpu().tolist()]
    assert sorted(actual) == sorted(
        (face, (x * resolution + y) * resolution + z) for face, (x, y, z) in expected
    )


def test_gfx1030_texture_raster_matches_png_rows_and_reports_overlap(monkeypatch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("Requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030":
        pytest.skip("Requires gfx1030")
    raster = pytest.importorskip("torch_rdna2.raster")
    if not raster.available():
        pytest.skip("Build the torch-rdna2 rasterizer first")
    bake_path = (Path(__file__).resolve().parents[1]
                 / "dev/d3dv3/Direct3D-V3-1.1/direct3d/texture/bake.py")
    if not bake_path.is_file():
        pytest.skip("Direct3D-V3 1.1 source is not installed")
    spec = importlib.util.spec_from_file_location("d3dv3_texture_bake", bake_path)
    bake = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, bake)
    spec.loader.exec_module(bake)

    uv = np.array([[.125, .125], [.875, .125], [.5, .875]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    device = torch.device("cuda:0")
    ids = np.arange(len(uv))
    size = 253  # Also exercise the rasterizer's padded framebuffer.
    rast, conflicts = bake.rasterize(bake.Atlas(ids, faces, uv.copy()), size, device)
    axis = (torch.arange(size, device=device) + .5) / size
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    expected = (y <= .875) & (y >= .125 + 2 * (x - .5).abs())
    assert torch.equal(rast[..., 3] > 0, expected)
    assert conflicts.size == 0
    _, conflicts = bake.rasterize(bake.Atlas(ids, np.repeat(faces, 2, axis=0), uv.copy()), size, device)
    assert set(conflicts.tolist()) == {0, 1}
