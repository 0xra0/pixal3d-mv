"""Offline integration checks. All assets, including the SMPL-X install path, are temporary."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import motion2mixamo_runner as m2mr


class Motion2MixamoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "demo clip.mp4"
        self.rig = self.root / "X_Bot.fbx"
        self.smplx = self.root / "assets" / "SMPLX_NEUTRAL.npz"
        self.smplx.parent.mkdir()
        self.output = self.root / "result"
        for path in (self.video, self.rig, self.smplx):
            path.touch()
        self.enterContext(patch.object(m2mr, "SMPLX", self.smplx))
        self.enterContext(patch.object(m2mr, "check_install"))

    def test_missing_smplx_has_actionable_error(self):
        with self.assertRaisesRegex(RuntimeError, "SMPLX_NEUTRAL.npz"):
            m2mr.resolve_smplx(str(self.root / "missing.npz"))

    def test_external_smplx_is_linked_without_replacing_an_installed_model(self):
        supplied = self.root / "SMPLX_NEUTRAL.npz"
        supplied.touch()
        with self.assertRaisesRegex(RuntimeError, "different SMPL-X"):
            m2mr.resolve_smplx(str(supplied))
        self.assertFalse(self.smplx.is_symlink())
        self.smplx.unlink()
        self.assertEqual(m2mr.resolve_smplx(str(supplied)), supplied.resolve())
        self.assertTrue(self.smplx.is_symlink())
        self.assertEqual(self.smplx.resolve(), supplied.resolve())

    def test_preflight_rejects_wrong_media_and_missing_rig(self):
        with self.assertRaisesRegex(RuntimeError, "not a supported video"):
            m2mr.run(self.smplx, self.rig, self.output)
        with self.assertRaisesRegex(RuntimeError, "Mixamo rig FBX"):
            m2mr.run(self.video, self.root / "absent.fbx", self.output)

    def test_publishes_native_run_layout_and_skips_cache(self):
        def generate(argv, device):
            self.assertEqual(device, "cuda")
            self.assertEqual(argv[1:5], ["--video", str(self.video), "--rig", str(self.rig)])
            work = Path(argv[argv.index("--output-dir") + 1])
            for name in ("mixamo_character.glb", "skeleton_motion.npz", "mixamo_rotations.npz",
                         "run.json", "diagnostics.json", "videos/compare.mp4", "cache/large.pt"):
                path = work / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(name.encode())

        with patch.object(m2mr, "run_upstream", generate):
            result = m2mr.run(self.video, self.rig, self.output, smplx=str(self.smplx))
        self.assertEqual(result, self.output)
        for name in ("mixamo_character.glb", "skeleton_motion.npz", "mixamo_rotations.npz",
                     "run.json", "diagnostics.json", "videos/compare.mp4"):
            self.assertEqual((result / name).read_bytes(), name.encode())
        self.assertFalse((result / "cache").exists())
        with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
            m2mr.run(self.video, self.rig, self.output)

    def test_still_options_and_missing_export(self):
        photo = self.root / "pose.png"
        photo.touch()
        with patch.object(m2mr, "run_upstream") as upstream:
            with self.assertRaisesRegex(RuntimeError, "produced no"):
                m2mr.run(photo, self.rig, self.output, image=True, no_preview=True, device="cpu",
                         smplx=str(self.smplx))
        argv, device = upstream.call_args.args
        self.assertEqual(device, "cpu")
        self.assertEqual(argv[1:3], ["--image", str(photo)])
        self.assertIn("--no-preview", argv)
        self.assertFalse(Path(argv[argv.index("--output-dir") + 1]).exists())
        self.assertFalse(self.output.exists())

    def test_gvhmr_cannot_reenable_benchmarking_on_rocm(self):
        torch, package, device = Mock(), Mock(), Mock()
        package.cli.run.return_value = 0
        torch.version.hip = "7.2"

        def configure_once():
            torch.backends.cudnn.benchmark = True

        device.configure_torch_backends.side_effect = configure_once
        modules = {"torch": torch, "motion2mixamorig": package, "gvhmr.utils.device": device}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {}, clear=True):
            m2mr.run_upstream(["run"], "cuda")
            self.assertEqual(os.environ["MIOPEN_FIND_MODE"], "3")
            self.assertIs(torch.backends.cudnn.benchmark, False)
            device.configure_torch_backends.assert_called_once()
            package.cli.run.assert_called_once()

    def test_pa_uses_selected_install_python(self):
        root = Path(__file__).resolve().parents[1]
        python = self.root / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        env = dict(os.environ, PA_M2MR_ROOT=str(self.root), COMFY_DIR=str(self.root),
                   COMFY_PYTHON="/missing/python")
        result = subprocess.run([sys.executable, str(root / "pa.py"), "motion2mixamo",
                                 "demo", str(self.video), str(self.rig)],
                                capture_output=True, text=True, env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run setup_motion2mixamo.sh", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
