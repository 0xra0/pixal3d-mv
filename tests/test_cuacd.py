"""CPU tests for the cuacd runner (no NVIDIA GPU or cuacd package needed)."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cuacd_runner as cr  # noqa: E402


def convex_glb(path, parts=3):
    """Write a GLB whose scene has several convex parts (one box each)."""
    scene = trimesh.Scene()
    for i in range(parts):
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        box.apply_translation((i * 2.0, 0, 0))
        scene.add_geometry(box, node_name=f"part_{i}")
    scene.export(path)
    return path


class CuACDTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mesh = self.root / "in.glb"
        convex_glb(self.mesh, parts=1)

    def test_arguments_defaults_and_validation(self):
        a = cr.arguments(["chair", str(self.mesh)])
        self.assertEqual(a.name, "chair")
        self.assertEqual(a.mesh, self.mesh)
        self.assertEqual(a.threshold, 0.05)
        self.assertEqual(a.preprocess, "auto")
        self.assertFalse(a.no_merge_hulls)
        self.assertFalse(a.parts)
        a = cr.arguments(["chair", str(self.mesh), "--threshold", "0.02",
                          "--preprocess", "on", "--parts", "--device", "1"])
        self.assertEqual((a.threshold, a.preprocess, a.parts, a.device),
                         (0.02, "on", True, 1))
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [["chair", str(self.mesh), "--threshold", "0"],
                         ["chair", str(self.mesh), "--preprocess", "sometimes"],
                         ["chair", str(self.root / "missing.glb")]]:
                with self.subTest(argv), self.assertRaises(SystemExit):
                    cr.arguments(argv)

    def test_command_uses_pinned_flags(self):
        a = cr.arguments(["chair", str(self.mesh)])
        cmd = cr.command(a, self.root / "out")
        self.assertEqual(cmd[:2], ["-m", "cuacd.cli"])
        joined = " ".join(cmd)
        self.assertIn("--threshold 0.05", joined)
        self.assertIn("--preprocess auto", joined)
        self.assertIn(str(self.mesh), joined)
        self.assertIn(str(self.root / "out"), joined)
        self.assertNotIn("--no-merge-hulls", joined)
        a = cr.arguments(["chair", str(self.mesh), "--threshold", "0.03",
                          "--parts", "--no-merge-hulls", "--device", "2"])
        joined = " ".join(cr.command(a, self.root / "out"))
        self.assertIn("--threshold 0.03", joined)
        self.assertIn("--parts", joined)
        self.assertIn("--no-merge-hulls", joined)
        self.assertIn("--device 2", joined)

    def test_check_install_requires_repo_and_venv(self):
        with mock.patch.object(cr, "ROOT", self.root / "empty"):
            with self.assertRaises(RuntimeError):
                cr.check_install()
        venv = self.root / "ok/.venv/bin/python"
        venv.parent.mkdir(parents=True)
        venv.touch()
        (self.root / "ok/cuacd-src").mkdir(parents=True)
        (self.root / "ok/cuacd-src/README.md").write_text("pinned source")
        site = self.root / "ok/.venv/lib/python3.12/site-packages/cuacd"
        site.mkdir(parents=True)
        (site / "__init__.py").touch()
        with mock.patch.object(cr, "ROOT", self.root / "ok"):
            with mock.patch.object(cr, "_cuacd_installed", return_value=True):
                self.assertEqual(cr.check_install(), venv)
            # Package present but driver import fails -> GPU guidance, not "setup".
            with mock.patch.object(cr, "_cuacd_installed", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "NVIDIA driver"):
                    cr.check_install()

    def test_collect_rejects_single_part_or_invalid_glb(self):
        work = self.root / "work"
        work.mkdir()
        out = work / "out"
        (out / "in").mkdir(parents=True)
        convex_glb(out / "in/in.glb", parts=1)
        with self.assertRaisesRegex(RuntimeError, "convex part"):
            cr.collect(work)
        convex_glb(out / "in/in.glb", parts=4)
        glb, parts = cr.collect(work)
        self.assertEqual((glb.name, parts), ("in.glb", 4))

    def test_publish_writes_glb_and_report(self):
        work = self.root / "work"
        work.mkdir()
        (work / "out/in").mkdir(parents=True)
        convex_glb(work / "out/in/in.glb", parts=4)
        a = cr.arguments(["chair", str(self.mesh)])
        folder = cr.publish(a, work)
        self.assertTrue((folder / "chair.glb").is_file())
        report = json.loads((folder / "run.json").read_text())
        self.assertEqual(report["threshold"], 0.05)
        self.assertEqual(report["convex_parts"], 4)

    def test_run_refuses_overwrite_and_cleans_staging(self):
        a = cr.arguments(["chair", str(self.mesh)])
        output = self.root / "result"
        output.mkdir()
        with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
            cr.run(a, output)
        output.rmdir()

        def fake_generate(args, work, python):
            (work / "out/in").mkdir(parents=True)
            convex_glb(work / "out/in/in.glb", parts=3)

        with mock.patch.object(cr, "check_install", return_value=self.mesh), \
             mock.patch.object(cr, "generate", side_effect=fake_generate):
            self.assertEqual(cr.run(a, output), output)
        self.assertEqual(json.loads((output / "run.json").read_text())["convex_parts"], 3)
        self.assertEqual(list(self.root.glob(".chair_*")), [])

    def test_cli_help(self):
        res = subprocess.run([sys.executable, str(ROOT / "pa.py"), "cuacd", "--help"],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("pa.py cuacd", res.stdout)
        self.assertIn("--threshold", res.stdout)


if __name__ == "__main__":
    unittest.main()
