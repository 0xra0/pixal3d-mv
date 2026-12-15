"""Offline checks for Kimodo argument handling, output validation and staging."""
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import kimodo_runner as kr
from retarget import source_bones


def sample(frames=8, joints=77):
    shapes = {
        "posed_joints": (frames, joints, 3),
        "global_rot_mats": (frames, joints, 3, 3),
        "local_rot_mats": (frames, joints, 3, 3),
        "foot_contacts": (frames, 4),
        "smooth_root_pos": (frames, 3),
        "root_positions": (frames, 3),
        "global_root_heading": (frames, 2),
    }
    return {key: np.zeros(shapes[key]) for key in kr.NPZ_CHANNELS}


class KimodoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_arguments_defaults_and_validation(self):
        args = kr.arguments(["jog", "A person jogs."])
        self.assertEqual(args.model, kr.DEFAULT_MODEL)
        self.assertEqual(args.duration, "5.0")
        self.assertEqual(args.samples, 1)
        self.assertIsNone(args.seed)
        for flags in (("--samples", "0"), ("--samples", "5"), ("--steps", "0"),
                      ("--seed", "-1"), ("--duration", "0"), ("--bvh-standard-tpose",)):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                kr.arguments(["jog", "walk", *flags])
        with self.assertRaises(SystemExit):
            kr.arguments(["jog", "walk. run", "--duration", "3 4 5"])

    def test_cli_wires_upstream_flags_and_cpu_encoder(self):
        args = kr.arguments(["jog", "A person walks forward.", "--model", "Kimodo-SOMA-RP-v1.1",
                             "--samples", "2", "--steps", "32", "--seed", "7", "--bvh",
                             "--bvh-standard-tpose", "--no-postprocess", "--cpu-text"])
        root = self.root
        (root / ".venv" / "bin").mkdir(parents=True)
        (root / ".venv" / "bin" / "python").touch()
        (root / "kimodo" / "scripts").mkdir(parents=True)
        (root / "kimodo" / "scripts" / "generate.py").touch()
        cmd = kr.command(args, Path("/tmp/staging"), str(root))
        self.assertEqual(cmd[2:4], ["-m", "kimodo.scripts.generate"])
        self.assertEqual(cmd[4], "A person walks forward.")
        for flag in ("--model", "Kimodo-SOMA-RP-v1.1", "--num_samples", "2", "--diffusion_steps", "32",
                     "--seed", "7", "--bvh", "--bvh_standard_tpose", "--no-postprocess"):
            self.assertIn(flag, cmd)
        self.assertTrue(cmd[cmd.index("--output") + 1].endswith("staging/motion"))
        self.assertEqual(kr.run_env(args, "/tmp/root")["TEXT_ENCODER_DEVICE"], "cpu")

    def test_validate_npz_rejects_bad_channels_and_nan(self):
        tmp = self.root
        good = tmp / "good.npz"
        np.savez(str(good), **sample())
        self.assertEqual(kr.validate_npz(good), (8, 77))
        bad = tmp / "bad.npz"
        np.savez(str(bad), posed_joints=np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "missing Kimodo channels"):
            kr.validate_npz(bad)
        nan = dict(sample())
        nan["posed_joints"] = np.full((8, 77, 3), np.nan)
        np.savez(str(bad), **nan)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            kr.validate_npz(bad)

    def test_run_publishes_only_valid_files_and_clears_staging(self):
        root = self.root
        (root / ".venv" / "bin").mkdir(parents=True)
        (root / ".venv" / "bin" / "python").touch()
        (root / "kimodo" / "scripts").mkdir(parents=True)
        (root / "kimodo" / "scripts" / "generate.py").touch()
        out = root / "output" / "jog"

        def generate(cmd, **kwargs):
            staging = Path(cmd[cmd.index("--output") + 1])
            np.savez(staging.with_suffix(".npz"), **sample())
            staging.with_suffix(".bvh").write_text("HIERARCHY\nMOTION\nFrames: 8\nFrame Time: 0.033333\n" + "0 0 0\n" * 8)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(kr.subprocess, "run", generate):
            result = kr.run(kr.arguments(["jog", "walk", "--bvh"]), str(root), str(out))
        self.assertEqual(result, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["motion.bvh", "motion.npz", "run.json"])
        report = json.loads((out / "run.json").read_text())
        self.assertEqual((report["samples"], report["frames"], report["joints"]), (1, 8, 77))
        self.assertEqual(report["text_encoder_device"], "cpu")
        self.assertFalse(list((root / "output").glob(".kimodo_*")))

    def test_failed_run_leaves_no_partial_output_or_staging(self):
        root = self.root
        (root / ".venv" / "bin").mkdir(parents=True)
        (root / ".venv" / "bin" / "python").touch()
        (root / "kimodo" / "scripts").mkdir(parents=True)
        (root / "kimodo" / "scripts" / "generate.py").touch()
        out = root / "output" / "jog"

        def incomplete(cmd, **kwargs):
            staging = Path(cmd[cmd.index("--output") + 1])
            np.savez(staging.with_suffix(".npz"), posed_joints=np.zeros((2, 3)))
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(kr.subprocess, "run", incomplete):
            with self.assertRaisesRegex(ValueError, "missing Kimodo channels"):
                kr.run(kr.arguments(["jog", "walk"]), str(root), str(out))
        self.assertFalse(out.exists())
        self.assertFalse(list((root / "output").glob(".kimodo_*")))

    def test_cli_help_and_missing_setup(self):
        result = subprocess.run([sys.executable, "pa.py", "kimodo", "name", "--help"],
                                capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Kimodo", result.stdout)
        self.assertIn("--bvh", result.stdout)
        missing = subprocess.run([sys.executable, "pa.py", "kimodo", "jog", "walk"],
                                 capture_output=True, text=True,
                                 cwd=Path(__file__).resolve().parents[1],
                                 env=dict(os.environ, COMFY_PYTHON=sys.executable, PA_KIMODO_ROOT=str(self.root)))
        self.assertEqual(missing.returncode, 1)
        self.assertIn("setup_kimodo.sh", missing.stderr)

    def test_constraint_only_and_mixamo_target(self):
        path = Path(__file__).resolve().parents[1] / "examples/kimodo_walk.json"
        args = kr.arguments(["walk", "--constraints", str(path), "--duration", "3", "--rig", "orbit.glb"])
        self.assertTrue(args.bvh and args.bvh_standard_tpose)
        with patch.object(kr, "check_install", return_value=sys.executable):
            cmd = kr.command(args, self.root, self.root)
        self.assertEqual(cmd[4], "--model")
        self.assertEqual(cmd[cmd.index("--constraints") + 1], str(path))
        with self.assertRaises(SystemExit):
            kr.arguments(["walk"])
        with self.assertRaises(SystemExit):
            kr.arguments(["walk", "test", "--model", "Kimodo-G1-RP-v1", "--bvh"])

    def test_batch_requires_every_requested_bvh(self):
        folder = self.root / "motion"
        folder.mkdir()
        args = kr.arguments(["jog", "jog", "--samples", "2", "--bvh"])
        for index in range(2):
            np.savez(folder / f"motion_{index:02d}.npz", **sample())
        with self.assertRaisesRegex(RuntimeError, "motion_00.bvh"):
            kr.collect(self.root, args)
        (folder / "motion_00.bvh").write_text("HIERARCHY\n")
        with self.assertRaisesRegex(ValueError, "Invalid BVH"):
            kr.collect(self.root, args)

    def test_g1_csv_variants(self):
        folder = self.root / "motion"
        folder.mkdir()
        args = kr.arguments(["jog", "jog", "--samples", "2", "--model", "Kimodo-G1-RP-v1"])
        for index in range(2):
            np.savez(folder / f"motion_{index:02d}.npz", **sample(joints=34))
            np.savetxt(folder / f"motion_{index:02d}.csv", np.ones((8, 36)), delimiter=",")
        _, report = kr.collect(self.root, args)
        self.assertEqual(report["samples"], 2)
        self.assertIn("motion_01.csv", report["files"])

    def test_soma_renames_thigh_and_spine_without_collisions(self):
        from types import SimpleNamespace
        names = "Root Spine1 Spine2 Chest Neck1 LeftLeg LeftShin RightLeg RightShin".split()
        armature = SimpleNamespace(pose=SimpleNamespace(bones=[SimpleNamespace(name=n) for n in names]))
        mapped = source_bones(armature)
        self.assertEqual([mapped[n].name for n in ("LeftUpLeg", "LeftLeg", "Spine", "Spine1", "Spine2", "Neck")],
                         ["LeftLeg", "LeftShin", "Spine1", "Spine2", "Chest", "Neck1"])


if __name__ == "__main__":
    unittest.main()
