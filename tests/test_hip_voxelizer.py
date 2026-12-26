"""Regression tests for the native gfx1030 Direct3D-V3 voxelizer."""
import os
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "dev" / "d3dv3"),
           str(ROOT / "dev" / "torch-rdna2" / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

from cudavoxelize_reference import voxelize as reference_voxelize  # noqa: E402
from torch_rdna2 import voxelize as hip  # noqa: E402

MESH = ROOT / "output" / "Miku" / "axe512" / "textured_mesh.glb"


def reference_patches(voxel, dim, patch_size):
    grid = dim // patch_size
    occupied = torch.zeros(grid ** 3, device=voxel.device, dtype=torch.bool)
    for start in range(0, dim, 128):
        points = voxel.view(dim, dim, dim)[start:start + 128].nonzero()
        points[:, 0] += start
        lo = points // patch_size
        hi = (points + 1).clamp_max_(dim - 1) // patch_size
        for x, y, z in product((lo, hi), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
    coords = occupied.view(grid, grid, grid).nonzero()
    return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)


class HipVoxelizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not hip.available():
            raise unittest.SkipTest("gfx1030 HIP voxelizer unavailable")
        cls.gpu = torch.device("cuda")

    def _mesh(self, limit=None):
        mesh = trimesh.load(str(MESH), force="mesh")
        v = torch.tensor(mesh.vertices, dtype=torch.float32, device=self.gpu)
        f = torch.tensor(mesh.faces, dtype=torch.int32, device=self.gpu)
        lo, hi = v.amin(0), v.amax(0)
        v = (v - (lo + hi) / 2) * (1.9 / (hi - lo).max())
        if limit:
            f = f[:limit]
        return v, f

    def test_synthetic_triangle_occupancy_and_patches_are_exact(self):
        v = torch.tensor([[-0.4, -0.3, 0.05], [0.35, -0.2, -0.1],
                          [-0.1, 0.4, 0.2], [-0.3, 0.1, -0.3]], device=self.gpu)
        f = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=self.gpu)
        dim, patch = 128, 8
        ref = torch.zeros(dim ** 3, dtype=torch.bool, device=self.gpu)
        reference_voxelize(v, f, ref, len(f), dim)
        got = torch.zeros_like(ref)
        hip.voxelize_dense(v, f, got, len(f), dim)
        self.assertTrue(torch.equal(ref, got))
        self.assertTrue(torch.equal(reference_patches(ref, dim, patch),
                                    hip.voxelize_patches(v, f, dim, patch, len(f))))

    def test_real_production_mesh_at_512_is_exact(self):
        v, f = self._mesh()
        dim = 512
        ref = torch.zeros(dim ** 3, dtype=torch.bool, device=self.gpu)
        reference_voxelize(v, f, ref, len(f), dim)
        got = torch.zeros_like(ref)
        hip.voxelize_dense(v, f, got, len(f), dim)
        self.assertEqual(int(torch.count_nonzero(ref ^ got)), 0,
                         "voxel occupancy must match the reference exactly")
        self.assertTrue(torch.equal(reference_patches(ref, dim, 8),
                                    hip.voxelize_patches(v, f, dim, 8, len(f))))

    def test_compact_patch_queue_retries_tiled_triangles_without_losing_hits(self):
        dim, patch = 128, 8
        vertices = torch.tensor([[-0.48, -0.48, -0.02], [0.48, -0.48, 0.02],
                                 [-0.48, 0.48, 0.02]], device=self.gpu)
        faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=self.gpu).repeat(192, 1)
        with self.assertRaises(hip.HipVoxelizeError):
            hip.voxelize_patches(vertices, faces, dim, patch, work_factor=1)

        dense = torch.zeros(dim ** 3, dtype=torch.bool, device=self.gpu)
        hip.voxelize_dense(vertices, faces, dense, dim=dim, work_factor=64)
        patches = hip.voxelize_patches(vertices, faces, dim, patch, work_factor=64)
        self.assertGreater(hip.status()["last_work_items"], len(faces) + 1024)
        self.assertTrue(torch.equal(patches, reference_patches(dense, dim, patch)))

    def test_repeated_runs_are_stable_and_report_wave32_gpu(self):
        v, f = self._mesh(limit=4000)
        hip.reset_stats()
        first = hip.voxelize_bitset(v, f, 512, len(f))
        for _ in range(4):
            self.assertTrue(torch.equal(first, hip.voxelize_bitset(v, f, 512, len(f))))
        info = hip.status()
        self.assertEqual(info["wavefront_size"], 32)
        self.assertEqual(info["calls"], 5)
        self.assertTrue(str(info["last_device"]).startswith("cuda"))
        self.assertEqual(info["last_dim"], 512)

    def test_wrapper_has_no_host_copies_or_cpu_fallback(self):
        src = Path(hip.__file__).read_text(encoding="utf-8")
        self.assertNotIn(".cpu()", src)
        self.assertNotIn(".numpy()", src)
        self.assertNotIn("reference_voxelize", src)

    def test_bad_resolution_and_num_triangles_are_rejected(self):
        v = torch.zeros((3, 3), device=self.gpu)
        f = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=self.gpu)
        with self.assertRaises(ValueError):
            hip.voxelize_bitset(v, f, 1)
        with self.assertRaises(ValueError):
            hip.voxelize_bitset(v, f, 64, -1)

    def test_production_runner_uses_bf16_at_1024_and_explicit_fp32_override(self):
        repo = ROOT / "dev" / "d3dv3" / "Direct3D-V3"
        if not repo.is_dir():
            self.skipTest("Direct3D-V3 source not installed")
        sys.path.insert(0, str(repo))
        import run_d3dv3_cascade as runner

        self.assertEqual(runner.stage_dtype(1024), torch.bfloat16)
        self.assertEqual(runner.stage_dtype(1536), torch.bfloat16)
        self.assertEqual(runner.stage_dtype(512), torch.float16)
        with unittest.mock.patch.dict(os.environ, {"PA_D3DV3_1024_DTYPE": "fp32"}):
            self.assertEqual(runner.stage_dtype(1024), torch.float32)

    def test_reference_mask_uses_alpha_not_brightness(self):
        sys.path.insert(0, str(ROOT / "dev"))
        import silhouette_iou
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dark.png"
            arr = np.zeros((8, 8, 4), dtype=np.uint8)
            arr[2:6, 2:6] = (10, 10, 10, 255)  # dark but opaque foreground
            Image.fromarray(arr).save(path)
            mask = silhouette_iou.ref_mask(str(path))
            self.assertEqual(mask.shape, (4, 4))
            self.assertTrue(bool(mask.all()))

    def test_production_runner_patches_mesh_patches_with_gpu_voxelizer(self):
        repo = ROOT / "dev" / "d3dv3" / "Direct3D-V3"
        if not repo.is_dir():
            self.skipTest("Direct3D-V3 source not installed")
        sys.path.insert(0, str(repo))
        import run_d3dv3_cascade as runner
        import direct3d.utils.voxelization as voxelization

        self.assertIs(voxelization.voxelize, runner.gpu_voxelize)
        runner_src = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertIn("_voxelization.voxelize = gpu_voxelize", runner_src)
        self.assertIn("backend_report()", runner_src)
        v = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], device=self.gpu)
        f = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=self.gpu)
        coords = runner.gpu_voxelize(v, f, 96, 8)
        self.assertEqual(coords.shape[1], 4)
        self.assertTrue(int(coords[:, 0].count_nonzero()) == 0)


if __name__ == "__main__":
    unittest.main()
