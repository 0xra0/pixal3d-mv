"""Offline checks for the LATO.2 gfx1030 integration."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

import lato2_runner


class Lato2CompatTests(unittest.TestCase):
    def test_include_shim_exposes_torch_and_hip_headers(self):
        try:
            from lato2_compat import install
        except ImportError:
            self.skipTest("torch not installed")
        added = install()
        self.assertTrue(added)
        import torch.utils.cpp_extension as ce
        paths = ce.include_paths()
        for directory in added:
            self.assertIn(directory, paths)
        self.assertTrue(any(Path(p, "torch", "extension.h").is_file() for p in paths))
        self.assertTrue(any(Path(p, "hip", "hip_runtime.h").is_file() for p in paths))

    def test_scatter_shim_matches_torch_scatter_mean(self):
        import torch
        from lato2_compat import _scatter_mean, install
        install()
        src = torch.tensor([[[1., 2., 3., 4.], [10., 20., 30., 40.]]])
        index = torch.tensor([[0, 0, 1, 1]])
        expected = torch.tensor([[[1.5, 3.5, 0.], [15., 35., 0.]]])
        out = torch.zeros(1, 2, 3)
        result = _scatter_mean(src, index, dim=-1, out=out)
        torch.testing.assert_close(result, expected)
        self.assertIs(result, out)


class Lato2RunnerTests(unittest.TestCase):
    def setUp(self):
        self.original_check = lato2_runner.check_install
        self.original_run = lato2_runner.runpy.run_path
        lato2_runner.check_install = lambda **kwargs: None

    def tearDown(self):
        lato2_runner.check_install = self.original_check
        lato2_runner.runpy.run_path = self.original_run

    @staticmethod
    def _mesh(path):
        trimesh.Trimesh(vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                                          dtype=np.float32),
                        faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]),
                        process=False).export(path)

    def test_runner_publishes_generated_mesh_and_preview(self):
        """Upstream writes OBJ + PNG; the runner must publish both and stage cleanly."""
        from PIL import Image

        def fake_run(script, run_name=None):
            args = sys.argv
            out = Path(args[args.index("--out_dir") + 1])
            image_mode = "--image_dir" in args
            flag = "--image_dir" if image_mode else "--mesh_dir"
            name = Path(args[args.index(flag) + 1]).glob("*").__next__().stem
            trimesh.Trimesh(vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                                              dtype=np.float32),
                            faces=np.array([[0, 1, 2]]), process=False).export(out / f"{name}_pred.obj")
            preview = f"{name}_{'cond' if image_mode else 'render'}.png"
            Image.new("RGB", (8, 8), (255, 255, 255)).save(out / preview)
            self.assertEqual(run_name, "__main__")

        lato2_runner.runpy.run_path = fake_run
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mesh = tmp / "input.glb"
            self._mesh(mesh)
            out = tmp / "generated.glb"
            result = lato2_runner.run(mesh, out, preview=True)
            self.assertEqual(result, out)
            generated = trimesh.load(out, force="mesh")
            self.assertEqual(len(generated.faces), 1)
            self.assertTrue(out.with_suffix(".png").is_file())
            self.assertFalse([p for p in tmp.glob(".*_lato2_*")], "staging left behind")

    def test_image_input_uses_image_pipeline_and_cond_preview(self):
        from PIL import Image

        seen = {}

        def fake_run(script, run_name=None):
            seen["script"] = script
            args = sys.argv
            out = Path(args[args.index("--out_dir") + 1])
            name = Path(args[args.index("--image_dir") + 1]).glob("*").__next__().stem
            trimesh.Trimesh(vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                                              dtype=np.float32),
                            faces=np.array([[0, 1, 2]]), process=False).export(out / f"{name}_pred.obj")
            Image.new("RGB", (8, 8), (255, 255, 255)).save(out / f"{name}_cond.png")

        lato2_runner.runpy.run_path = fake_run
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            image = tmp / "input.png"
            Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(image)
            out = tmp / "from_image.glb"
            lato2_runner.run(image, out)
            self.assertTrue(out.is_file())
            self.assertTrue(out.with_suffix(".png").is_file())
            self.assertIn("image_e2e_inference.py", seen["script"])

    def test_runner_clears_staging_on_failure(self):
        def fake_run(*args, **kwargs):
            raise RuntimeError("simulated LATO.2 failure")

        lato2_runner.runpy.run_path = fake_run
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mesh = tmp / "input.glb"
            self._mesh(mesh)
            with self.assertRaisesRegex(RuntimeError, "simulated LATO.2 failure"):
                lato2_runner.run(mesh, tmp / "generated.glb")
            self.assertFalse([p for p in tmp.glob(".*_lato2_*")], "staging left behind")

    def test_setup_script_pins_source_and_editable_spconv(self):
        script = (Path(__file__).resolve().parents[1] / "setup_lato2.sh").read_text()
        self.assertIn("650b48fb1257c83ec1358f0c9f1d95d5cb9c7468", script)
        self.assertIn("36172b6ac3fbed8320692ff6783cb2df4dc8e66d", script)
        self.assertIn("c6d7893da011f279325d81d63ac30820f6706f80", script)
        self.assertIn("pip install --no-deps -e .", script)

    def test_pa_cli_exposes_lato2(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(root / "pa.py")],
                                capture_output=True, text=True, env=dict(os.environ))
        self.assertIn("pa.py lato2", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
