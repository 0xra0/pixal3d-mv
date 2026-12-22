"""Offline checks for the AniGen integration (no CUDA, weights or install needed)."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import anigen_runner as ar  # noqa: E402


def fake_glb_json():
    return {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "skin": 0}, {"children": [2]}, {}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
        "skins": [{"joints": [1, 2]}],
        "accessors": [{"min": [-1, 0, 0], "max": [1, 2, 0]}],
    }


def write_glb(path, data=None):
    """Write a minimal but structurally valid GLB with one skinned mesh."""
    payload = json.dumps(data or fake_glb_json()).encode()
    payload += b" " * (-len(payload) % 4)
    total = 12 + 8 + len(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", ar.GLB_MAGIC, 2, total))
        fh.write(struct.pack("<I4s", len(payload), b"JSON"))
        fh.write(payload)


def fake_install(root):
    root = Path(root)
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / ".venv" / "bin" / "python").write_text("")
    repo = root / "AniGen"
    repo.mkdir()
    (repo / "example.py").write_text("")
    for flow in ("ss_flow_solo", "slat_flow_auto"):
        directory = repo / "ckpts/anigen" / flow
        (directory / "ckpts").mkdir(parents=True)
        (directory / "config.json").write_text("{}")
        (directory / "ckpts/denoiser.pt").write_bytes(b"weights")
    return root


class AnigenArgumentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image = Path(self.tmp.name) / "cat.png"
        from PIL import Image
        Image.new("RGB", (4, 4)).save(self.image)

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_and_validation(self):
        args = ar.arguments(["run", str(self.image)])
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.ss_flow, "ckpts/anigen/ss_flow_solo")
        self.assertEqual(args.device, "cuda")
        self.assertFalse(args.use_ema)
        with self.assertRaises(SystemExit):
            ar.arguments(["run", str(self.image), "--joints-density", "9"])
        with self.assertRaises(SystemExit):
            ar.arguments(["run", str(self.image), "--seed", "-1"])
        with self.assertRaises(SystemExit):
            ar.arguments(["run", str(self.image), "--cfg-ss", "0"])
        with self.assertRaises(SystemExit):
            ar.arguments(["run", str(self.image) + ".nope"])

    def test_command_wires_upstream_flags(self):
        root = fake_install(Path(self.tmp.name) / "install")
        args = ar.arguments(["run", str(self.image), "--seed", "7", "--joints-density", "3", "--use-ema"])
        cmd = ar.command(args, Path("/tmp/staging"), str(root))
        self.assertIn("-u", cmd)
        self.assertEqual(Path(cmd[2]), root / "AniGen/example.py")
        self.assertEqual(cmd[cmd.index("--image_path") + 1], str(self.image.resolve()))
        self.assertEqual(cmd[cmd.index("--output_dir") + 1], "/tmp/staging")
        self.assertEqual(cmd[cmd.index("--output_name") + 1], "asset")
        self.assertEqual(cmd[cmd.index("--joints_density") + 1], "3")
        self.assertIn("--use_ema", cmd)
        self.assertEqual(ar.run_env(root)["PYTHONPATH"].split(os.pathsep)[:2],
                         [str(root / "AniGen"), str(ROOT)])


class AnigenValidationTests(unittest.TestCase):
    def test_validate_glb_accepts_valid_and_rejects_empty_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "mesh.glb"
            write_glb(good)
            self.assertEqual(ar.validate_glb(good), (1, 1, 2))
            for key in ("JOINTS_0", "WEIGHTS_0"):
                data = fake_glb_json()
                del data["meshes"][0]["primitives"][0]["attributes"][key]
                write_glb(good, data)
                with self.assertRaisesRegex(ValueError, "skin weights"):
                    ar.validate_glb(good)
            collapsed = fake_glb_json()
            collapsed["accessors"][0] = {"min": [0, 0, 0], "max": [0, 0, 0]}
            write_glb(good, collapsed)
            with self.assertRaisesRegex(ValueError, "collapsed geometry"):
                ar.validate_glb(good)
            bad = Path(tmp) / "bad.glb"
            bad.write_bytes(b"not a glb")
            with self.assertRaisesRegex(ValueError, "not a GLB"):
                ar.validate_glb(bad)


class AnigenRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = fake_install(Path(self.tmp.name) / "install")
        self.image = Path(self.tmp.name) / "cat.png"
        from PIL import Image
        Image.new("RGB", (4, 4)).save(self.image)
        self.out = Path(self.tmp.name) / "output" / "run"

    def test_run_publishes_only_valid_files_and_clears_staging(self):
        def fake_run(cmd, **kwargs):
            self.assertEqual(kwargs["cwd"], self.root / "AniGen")
            dest = Path(cmd[cmd.index("--output_dir") + 1]) / "asset"
            write_glb(dest / "mesh.glb")
            preview = fake_glb_json()
            del preview["skins"], preview["nodes"][0]["skin"]
            preview["meshes"][0]["primitives"][0]["attributes"] = {"POSITION": 0}
            write_glb(dest / "skeleton.glb", preview)
            (dest / "processed_image.png").write_bytes(self.image.read_bytes())
            return subprocess.CompletedProcess(cmd, 0)

        with mock.patch.object(ar.subprocess, "run", side_effect=fake_run):
            args = ar.arguments(["run", str(self.image), "--seed", "5"])
            ar.run(args, str(self.root), self.out)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["mesh.glb", "processed_image.png", "run.json", "skeleton.glb"])
        report = json.loads((self.out / "run.json").read_text())
        self.assertEqual(report["meshes"], 1)
        self.assertEqual(report["seed"], 5)
        self.assertEqual(report["joints"], 2)
        with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
            ar.run(args, self.root, self.out)
        self.assertFalse(any(p.name.startswith(".anigen_") for p in self.out.parent.iterdir()))

    def test_missing_flow_stops_before_inference(self):
        args = ar.arguments(["run", str(self.image), "--slat-flow", "ckpts/anigen/slat_flow_control"])
        with mock.patch.object(ar.subprocess, "run") as launch:
            with self.assertRaisesRegex(RuntimeError, "--all-flows"):
                ar.run(args, self.root, self.out)
            launch.assert_not_called()

    def test_failed_run_leaves_no_partial_output(self):
        def fake_run(cmd, **kwargs):
            self.assertIn("PYTHONPATH", kwargs["env"])
            dest = Path(cmd[cmd.index("--output_dir") + 1]) / "asset"
            write_glb(dest / "mesh.glb")  # skeleton and image intentionally missing
            return subprocess.CompletedProcess(cmd, 0)

        with mock.patch.object(ar.subprocess, "run", side_effect=fake_run):
            args = ar.arguments(["run", str(self.image)])
            with self.assertRaisesRegex(RuntimeError, "no skeleton.glb"):
                ar.run(args, str(self.root), self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(any(p.name.startswith(".anigen_") for p in self.out.parent.iterdir()))

    def tearDown(self):
        self.tmp.cleanup()


class AnigenRocmTests(unittest.TestCase):
    def test_queries_return_squared_distance_and_input_order(self):
        import torch
        from anigen_compat import ball_query, knn_points

        p = torch.tensor([[[0., 0., 0.]]])
        q = torch.tensor([[[3., 0., 0.], [1., 0., 0.], [0., 2., 0.]]])
        nearest = knn_points(p, q, K=2)
        self.assertEqual(nearest.idx.tolist(), [[[1, 2]]])
        self.assertEqual(nearest.dists.tolist(), [[[1., 4.]]])
        inside = ball_query(p, q, K=4, radius=3.5)
        self.assertEqual(inside.idx.tolist(), [[[0, 1, 2, -1]]])
        self.assertEqual(inside.dists.tolist(), [[[9., 1., 4., 0.]]])

    def test_hole_filling_returns_owned_geometry(self):
        import numpy as np
        import trimesh
        from anigen_compat import postprocess_mesh

        try:
            import open3d  # noqa: F401
        except ImportError:
            self.skipTest("requires AniGen ROCm environment")
        mesh = trimesh.creation.icosphere(subdivisions=3)
        mesh.update_faces(mesh.triangles_center[:, 2] < 0.975)
        original, _ = postprocess_mesh(mesh.vertices, mesh.faces, False, 0, True, False)
        np.testing.assert_array_equal(original, mesh.vertices.astype(np.float32))
        vertices, faces = postprocess_mesh(mesh.vertices, mesh.faces, True, 0.75, True, False)
        self.assertTrue(vertices.flags.owndata and faces.flags.owndata)
        self.assertGreater(np.ptp(vertices, axis=0).min(), 1.8)
        self.assertLess(faces.max(), len(vertices))

    def test_texture_orientation_and_barycentric_weights(self):
        import numpy as np
        import trimesh
        from anigen_compat import barycentric_transfer_attributes, bake_texture

        try:
            import open3d  # noqa: F401
        except ImportError:
            self.skipTest("requires AniGen ROCm environment")
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        mesh = trimesh.Trimesh(v, f, process=False)
        weights = np.column_stack((v[:, 0], 1 - v[:, 0]))
        actual = barycentric_transfer_attributes(mesh, weights, [[0.25, 0.6, 0.1]])
        np.testing.assert_allclose(actual, [[0.25, 0.75]], atol=1e-6)
        tex = bake_texture(mesh, v, v, f, v[:, :2], 32)
        np.testing.assert_allclose(tex[0, 0], [4, 251, 0], atol=2)
        np.testing.assert_allclose(tex[-1, -1], [251, 4, 0], atol=2)


class AnigenCliTests(unittest.TestCase):
    def test_cli_help_and_missing_setup(self):
        env = dict(os.environ)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env["PA_ANIGEN_ROOT"] = str(Path(tmp.name) / "missing")
        result = subprocess.run([sys.executable, str(ROOT / "pa.py"), "anigen", "--help"],
                                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--joints-density", result.stdout)
        image = Path(tmp.name) / "cat.png"
        image.touch()
        result = subprocess.run([sys.executable, str(ROOT / "pa.py"), "anigen", "run", str(image)],
                                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 1)
        self.assertIn("setup_anigen.sh", result.stderr)


if __name__ == "__main__":
    unittest.main()
