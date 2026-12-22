"""Offline checks for the standalone SUPRA-Tex input contract.

The upstream ComfyUI node feeds ``run_completion`` geometry in ComfyUI's
Pixal3D frame (Y up, camera on +Z) and an MRA map whose R/G/B channels are
metallic / roughness / observation coverage.  Sprint3D exports rotate the
Pixal3D frame, so the standalone runner must undo that rotation before it
normalizes the mesh into the [-0.5, 0.5] canonical cube.  These checks pin
those contracts without loading the 2.1B completion weights.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

import supra_runner


class SupraTexInputTests(unittest.TestCase):
    def test_load_mesh_rotates_into_pixal3d_frame_and_normalizes(self):
        # A vertex on the GLB's +Z becomes +Y in the canonical frame, and a
        # vertex on the GLB's -Y becomes +Z (toward the camera).
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "mesh.glb"
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(glb)
            out = Path(tmp) / "inputs"
            out.mkdir()
            supra_runner.load_mesh(glb, out)
            with np.load(out / "geometry.npz") as data:
                canonical = data["verts"]
                np.testing.assert_array_equal(data["faces"], faces)
        # (x, y, z) -> (x, -z, y), then center and scale by max span.
        expected = verts @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32).T
        expected = (expected - (expected.min(0) + expected.max(0)) / 2) / (expected.max(0) - expected.min(0)).max()
        np.testing.assert_allclose(canonical, expected, atol=1e-6)
        self.assertAlmostEqual(float(np.abs(canonical).max()), 0.5, places=6)
        # Sanity: the GLB +Z vertex maps to canonical -Y under (x,-z,y).
        self.assertLess(canonical[3, 1], -0.49)

    def test_make_mra_packs_metallic_roughness_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rough = Image.new("L", (512, 256), 51)
            metal = Image.new("L", (256, 512), 204)
            meta = Image.new("RGBA", (64, 64), (0, 0, 0, 128))
            rough.save(tmp / "roughness.png")
            metal.save(tmp / "metalness.png")
            out = tmp / "mra.png"
            supra_runner.make_mra(tmp / "roughness.png", tmp / "metalness.png", meta, out)
            arr = np.asarray(Image.open(out).convert("RGB"))
        self.assertEqual(arr.shape, (supra_runner.RESOLUTION, supra_runner.RESOLUTION, 3))
        self.assertEqual(int(arr[0, 0, 0]), 204, "R must be metallic")
        self.assertEqual(int(arr[0, 0, 1]), 51, "G must be roughness")
        self.assertEqual(int(arr[0, 0, 2]), 128, "B must be observation coverage")

    def test_load_mesh_aligns_silhouette_with_condition(self):
        """The real Sprint3D lantern must fit its cutout, not just be rotated.

        Upstream warns below 0.9 silhouette IoU; at ~0.6 completion textures
        the wrong surface. Bounding-box fitting in the canonical camera frame
        brings this lantern to ~0.97.
        """
        import math
        from PIL import ImageFilter

        glb = "/mnt/ssd/ComfyUI/output/3D/sprint3d_lantern_fixed_sprint3d.glb"
        image = "/mnt/ssd/ComfyUI/input/lantern_cutout.png"
        if not Path(glb).is_file() or not Path(image).is_file():
            self.skipTest("lantern fixtures not present")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "inputs"
            out.mkdir()
            supra_runner.square_rgba(image, out / "condition_rgba.png")
            supra_runner.load_mesh(glb, out, condition=out / "condition_rgba.png")
            verts = np.load(out / "geometry.npz")["verts"]
            fg = np.asarray(Image.open(out / "condition_rgba.png").convert("RGBA").getchannel("A")) > 127
            fov = np.deg2rad(supra_runner.FOV_DEGREES)
            tan, dist = math.tan(fov / 2), 0.5 / math.tan(fov / 2)
            depth = dist - verts[:, 2]
            u = 0.5 + verts[:, 0] / (2 * tan * depth)
            v = 0.5 - verts[:, 1] / (2 * tan * depth)
            px, py = (u * 1024).astype(int), (v * 1024).astype(int)
            inside = (px >= 0) & (px < 1024) & (py >= 0) & (py < 1024)
            splat = np.zeros((1024, 1024), np.uint8)
            splat[py[inside], px[inside]] = 255
            silhouette = np.asarray(Image.fromarray(splat).filter(ImageFilter.MaxFilter(3))
                                    .filter(ImageFilter.MinFilter(3))) > 0
            iou = (silhouette & fg).sum() / max((silhouette | fg).sum(), 1)
        self.assertGreater(iou, 0.9, f"silhouette IoU {iou:.3f} is below the upstream warning threshold")

    def test_runner_prefers_vendored_utils3d(self):
        """The runner must put the vendored utils3d on sys.path before importing supratex.

        The rig's older site-packages utils3d lacks intrinsics_from_fov_xy,
        which the vendored SUPRA-Tex pipeline calls in _camera(). Only adding
        ``dev/supra/comfy`` to PYTHONPATH (as pa.py does) still picks the old
        copy and crashes mid-inference; the runner must add runtime/utils3d.
        """
        src = Path(__file__).resolve().parents[1] / "dev" / "supra" / "comfy"
        vendored = src / "runtime" / "utils3d"
        if not (vendored / "utils3d" / "torch").is_dir():
            self.skipTest("vendored utils3d not present")
        runner = Path(__file__).resolve().parents[1] / "supra_runner.py"
        probe = """
import sys, json
import supra_runner  # noqa: F401
import utils3d
print(json.dumps({'path': utils3d.__file__,
                  'has_fov_xy': hasattr(utils3d.torch, 'intrinsics_from_fov_xy')}))
"""
        result = subprocess.run([sys.executable, "-c", probe], cwd=runner.parent,
                                env=dict(os.environ, PYTHONPATH=str(src)),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        info = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertTrue(info["has_fov_xy"], f"wrong utils3d loaded: {info['path']}")
        self.assertIn("runtime/utils3d", info["path"])

    def test_failed_run_clears_staging_so_retry_can_proceed(self):
        """A failed completion must not leave a staging dir that blocks retry."""
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "m.glb"
            trimesh.Trimesh(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
                            faces=np.array([[0, 1, 2]]), process=False).export(glb)
            image = Path(tmp) / "i.png"
            Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(image)
            pbr = Path(tmp) / "pbr"
            pbr.mkdir()
            for name in ("base_color.png", "roughness.png", "metalness.png"):
                Image.new("RGB", (64, 64), (128, 128, 128)).save(pbr / name)
            vae = Path(tmp) / "vae"
            vae.mkdir()
            (vae / "shape_enc_next_dc_f16c32_fp16.safetensors").touch()
            weights = Path(tmp) / "weights"
            weights.mkdir()
            (weights / "completion").mkdir()
            (weights / "completion" / "config.json").write_text("{}")
            (weights / "completion" / "denoiser_step0030000.safetensors").touch()
            out = Path(tmp) / "out.glb"
            work = Path(tmp) / "out_supratex_input"

            import supratex.inference.pipeline as pipeline
            import supra_hip_raster
            original = pipeline.run_completion
            original_fit = supra_runner.fit_alignment
            original_raster = supra_hip_raster.install_fallback
            original_report = supra_hip_raster.backend_report
            calls = []

            def fake(**kwargs):
                calls.append(kwargs["input_dir"])
                if len(calls) == 1:
                    raise RuntimeError("simulated completion failure")

            pipeline.run_completion = fake
            supra_runner.fit_alignment = lambda verts, condition: (verts, 1.0)
            supra_hip_raster.install_fallback = lambda: None
            supra_hip_raster.backend_report = lambda: {"active": "gpu"}
            try:
                with self.assertRaisesRegex(RuntimeError, "simulated completion failure"):
                    supra_runner.main(glb, image, pbr, out, 1024, 42, vae, weights)
                self.assertFalse(work.exists(), "failed run left its staging dir behind")
                supra_runner.main(glb, image, pbr, out, 1024, 42, vae, weights)
                self.assertTrue(work.exists(), "successful run should keep its staging dir")
            finally:
                pipeline.run_completion = original
                supra_runner.fit_alignment = original_fit
                supra_hip_raster.install_fallback = original_raster
                supra_hip_raster.backend_report = original_report
        self.assertEqual(len(calls), 2)
        self.assertEqual(set(calls), {str(work)})

    def test_camera_matches_moge_fov(self):
        self.assertAlmostEqual(supra_runner.FOV_DEGREES, 49.13)
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "m.glb"
            trimesh.Trimesh(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
                            faces=np.array([[0, 1, 2]]), process=False).export(glb)
            image = Path(tmp) / "i.png"
            Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(image)
            pbr = Path(tmp) / "pbr"
            pbr.mkdir()
            for name in ("base_color.png", "roughness.png", "metalness.png"):
                Image.new("RGB", (64, 64), (128, 128, 128)).save(pbr / name)
            vae = Path(tmp) / "vae"
            vae.mkdir()
            (vae / "shape_enc_next_dc_f16c32_fp16.safetensors").touch()
            weights = Path(tmp) / "weights" / "completion"
            weights.mkdir(parents=True)
            (weights / "config.json").write_text("{}")
            (weights / "denoiser_step0030000.safetensors").touch()
            out = Path(tmp) / "out.glb"
            # Stop before run_completion: patch it to capture the staged inputs.
            import supratex.inference.pipeline as pipeline
            captured = {}
            original = pipeline.run_completion

            def fake(**kwargs):
                captured.update(kwargs)
                work = Path(kwargs["input_dir"])
                captured["camera"] = json.loads((work / "camera.json").read_text())
                captured["files"] = sorted(p.name for p in work.iterdir())

            pipeline.run_completion = fake
            # Silhouette fitting and the GPU probe are covered separately;
            # the synthetic mesh here cannot match an arbitrary mask.
            original_fit = supra_runner.fit_alignment
            supra_runner.fit_alignment = lambda verts, condition: (verts, 1.0)
            import supra_hip_raster
            original_raster = supra_hip_raster.install_fallback
            original_report = supra_hip_raster.backend_report
            supra_hip_raster.install_fallback = lambda: None
            supra_hip_raster.backend_report = lambda: {"active": "gpu"}
            try:
                supra_runner.main(glb, image, pbr, out, 1024, 42,
                                  Path(tmp) / "vae", Path(tmp) / "weights")
            finally:
                pipeline.run_completion = original
                supra_runner.fit_alignment = original_fit
                supra_hip_raster.install_fallback = original_raster
                supra_hip_raster.backend_report = original_report
        self.assertAlmostEqual(captured["camera"]["camera_angle_x"], np.deg2rad(49.13), places=6)
        self.assertAlmostEqual(captured["camera"]["distance"],
                               0.5 / np.tan(np.deg2rad(49.13) / 2), places=6)
        self.assertIn("mra.png", captured["files"])


class SupraTexRasterFallbackTests(unittest.TestCase):
    def test_cpu_rasterizer_matches_nvdiffrast_buffer_contract(self):
        """The HIP rasterizer emits an empty mask; the fallback must not.

        dr.interpolate on this rig reads rast channels 0/1 as barycentric
        weights for vertices 0/1 and uses channel 3 as a 1-based face id,
        so a quad must interpolate to the UV gradient across the atlas.
        """
        try:
            import torch
            import nvdiffrast.torch as dr
            from supra_hip_raster import _rasterize_cpu
        except ImportError:
            self.skipTest("SUPRA-Tex GPU deps not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        quad = torch.tensor([[-1., -1., 0., 1.], [1., -1., 0., 1.],
                             [-1., 1., 0., 1.], [1., 1., 0., 1.]], device="cuda")
        faces = torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=torch.int32, device="cuda")
        rast, _ = _rasterize_cpu(quad, faces, (8, 8))
        self.assertEqual(int((rast[..., 3] > 0).sum()), 64)
        self.assertEqual(sorted(set(rast[..., 3].unique().tolist())), [1., 2.])
        attrs = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]],
                             device="cuda").unsqueeze(0)
        uv, _ = dr.interpolate(attrs, rast, faces)
        self.assertAlmostEqual(float(uv[0, 0, 0, 0]), 0.0625, places=4)
        self.assertAlmostEqual(float(uv[0, 7, 7, 1]), 0.0625, places=4)
        self.assertAlmostEqual(float(uv[0, 0, 0, 1]), 0.9375, places=4)



class SupraTexHipRasterTests(unittest.TestCase):
    """Regression tests for the native gfx1030 UV rasterizer."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from torch_rdna2 import raster
        except ImportError as exc:
            raise unittest.SkipTest(f"GPU raster deps unavailable: {exc}")
        if not torch.cuda.is_available() or not raster.available():
            raise unittest.SkipTest("gfx1030 HIP rasterizer unavailable")
        cls.torch = torch
        cls.raster = raster

    def _compare(self, pos, tri, size):
        from supra_hip_raster import _rasterize_cpu

        cpu, _ = _rasterize_cpu(pos.cpu(), tri.cpu(), (size, size))
        gpu, db = self.raster.rasterize(None, pos.cuda(), tri.cuda(), [size, size])
        self.torch.cuda.synchronize()
        self.assertTrue(self.torch.equal(cpu.cuda(), gpu))
        self.assertFalse(bool(self.torch.isnan(gpu).any()))
        self.assertFalse(bool(self.torch.isinf(gpu).any()))
        self.assertEqual(int((gpu[..., 3] > 0).sum()), int((cpu[..., 3] > 0).sum()))
        self.assertEqual(int(db.count_nonzero()), 0)
        return gpu

    def test_quad_and_depth_tie_match_cpu_exactly(self):
        quad = self.torch.tensor([[[-1., -1., 0., 1.], [1., -1., 0., 1.],
                                   [-1., 1., 0., 1.], [1., 1., 0., 1.]]])
        faces = self.torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=self.torch.int32)
        rast = self._compare(quad, faces, 8)
        self.assertEqual(sorted(set(rast[..., 3].unique().tolist())), [1., 2.])

        pos = self.torch.tensor([[[-0.8, -0.8, 0.2, 1.], [0.8, -0.8, 0.2, 1.],
                                  [0., 0.8, 0.2, 1.], [-0.6, -0.6, -0.3, 1.],
                                  [0.6, -0.6, -0.3, 1.], [0., 0.6, -0.3, 1.],
                                  [-1., -1., 0.5, 1.], [1., -1., 0.5, 1.],
                                  [1., 1., 0.5, 1.]]])
        faces = self.torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=self.torch.int32)
        self._compare(pos, faces, 64)

    def test_real_mesh_at_production_resolution_matches_cpu(self):
        glb = Path(__file__).resolve().parents[1] / "output" / "Miku" / "axe512" / "textured_mesh.glb"
        if not glb.is_file():
            self.skipTest("representative production mesh not present")
        mesh = trimesh.load(str(glb), force="mesh")
        uv = mesh.visual.uv
        if uv is None or len(uv) != len(mesh.vertices):
            self.skipTest("mesh has no per-vertex UVs")
        pos = self.torch.tensor(uv * 2 - 1, dtype=self.torch.float32).unsqueeze(0)
        pos = self.torch.cat([pos, self.torch.zeros_like(pos[..., :1]),
                              self.torch.ones_like(pos[..., :1])], dim=-1)
        faces = self.torch.tensor(mesh.faces, dtype=self.torch.int32)
        self._compare(pos, faces, 2048)

    def test_repeated_execution_is_stable_and_reports_gpu(self):
        self.raster.reset_stats()
        quad = self.torch.tensor([[[-1., -1., 0., 1.], [1., -1., 0., 1.],
                                   [-1., 1., 0., 1.], [1., 1., 0., 1.]]], device="cuda")
        faces = self.torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=self.torch.int32, device="cuda")
        first = None
        for _ in range(10):
            rast, _ = self.raster.rasterize(None, quad, faces, [512, 512])
            self.torch.cuda.synchronize()
            self.assertFalse(bool(self.torch.isnan(rast).any()))
            self.assertEqual(int((rast[..., 3] > 0).sum()), 512 * 512)
            if first is None:
                first = rast.clone()
            else:
                self.assertTrue(self.torch.equal(first, rast))
        info = self.raster.status()
        self.assertEqual(info["calls"], 10)
        self.assertEqual(info["backend"], "torch_rdna2.hip_raster_gfx1030")
        self.assertEqual(info["wavefront_size"], 32)
        self.assertTrue(str(info["last_device"]).startswith("cuda"))

    def test_installed_gpu_raster_feeds_nvdiffrast_interpolate(self):
        try:
            import nvdiffrast.torch as dr
        except ImportError:
            self.skipTest("nvdiffrast not installed")
        import supra_hip_raster

        old_rasterize = dr.rasterize
        old_gpu = getattr(dr, "_supra_gpu_rasterize", False)
        try:
            self.assertTrue(supra_hip_raster.install_fallback(force=True))
            self.assertIs(dr.rasterize, self.raster.rasterize)
            quad = self.torch.tensor([[[-1., -1., 0., 1.], [1., -1., 0., 1.],
                                       [-1., 1., 0., 1.], [1., 1., 0., 1.]]], device="cuda")
            faces = self.torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=self.torch.int32, device="cuda")
            rast, _ = dr.rasterize(None, quad, faces, [8, 8])
            attrs = self.torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]],
                                      device="cuda").unsqueeze(0)
            uv, _ = dr.interpolate(attrs, rast, faces)
            self.assertAlmostEqual(float(uv[0, 0, 0, 0]), 0.0625, places=4)
            self.assertAlmostEqual(float(uv[0, 7, 7, 1]), 0.0625, places=4)
            self.assertAlmostEqual(float(uv[0, 0, 0, 1]), 0.9375, places=4)
            self.assertEqual(supra_hip_raster.backend_report()["active"], "gpu")
        finally:
            dr.rasterize = old_rasterize
            dr._supra_gpu_rasterize = old_gpu

    def test_wrapper_has_no_host_copy_or_cpu_fallback(self):
        src = (Path(self.raster.__file__).read_text(encoding="utf-8"))
        self.assertNotIn(".cpu()", src)
        self.assertNotIn(".numpy()", src)
        self.assertNotIn("_rasterize_cpu", src)

    def test_per_stage_gpu_timings_are_available(self):
        quad = self.torch.tensor([[[-1., -1., 0., 1.], [1., -1., 0., 1.],
                                   [-1., 1., 0., 1.], [1., 1., 0., 1.]]], device="cuda")
        faces = self.torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=self.torch.int32, device="cuda")
        rast, _, stats = self.raster.rasterize_with_stats(quad, faces, [64, 64])
        self.assertEqual(int((rast[..., 3] > 0).sum()), 64 * 64)
        for key in ("depth_kernel_ms", "decode_kernel_ms", "total_kernel_ms"):
            self.assertIn(key, stats)
            self.assertGreaterEqual(stats[key], 0.0)

    def test_default_install_rejects_silent_cpu_fallback(self):
        from unittest import mock

        import supra_hip_raster

        fake = unittest.mock.MagicMock()
        fake.RasterizeCudaContext.return_value = object()
        fake.torch = fake
        fake._supra_gpu_rasterize = False
        fake._supra_cpu_rasterize = False
        with mock.patch.dict(sys.modules, {"nvdiffrast": fake, "nvdiffrast.torch": fake}):
            with mock.patch.object(self.raster, "available", return_value=False):
                with self.assertRaisesRegex(supra_hip_raster.SupraRasterBackendError,
                                            "no working GPU UV rasterizer"):
                    supra_hip_raster.install_fallback(force=True, allow_cpu=False)
                self.assertTrue(supra_hip_raster.install_fallback(
                    force=True, allow_cpu=True))
                self.assertTrue(getattr(fake, "_supra_cpu_rasterize"))


if __name__ == "__main__":
    unittest.main()
