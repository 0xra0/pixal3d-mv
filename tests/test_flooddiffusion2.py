"""Offline checks for motion export and CLI validation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import flooddiffusion2 as fd


class FloodDiffusion2Tests(unittest.TestCase):
    def test_bvh_joint_order_scale_and_rotation(self):
        # Branch 1 has a child, so the channel order must be 0, 1, 3, 2.
        rest = np.array([[0, 0, 0], [0.1, 0, 0], [-0.1, 0, 0], [0.1, -0.4, 0]])
        angles = np.array([[0, 0, 0], [30, 10, -5], [-4, 11, 21], [15, 7, 0]])
        rotations = Rotation.from_euler("ZXY", angles, degrees=True).as_matrix()
        positions = np.array([[0, 1, 0], [0.5, 1, -0.25]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bvh"
            fd.write_bvh(path, [-1, 0, 0, 1], rest, np.stack([rotations] * 2), positions)
            hierarchy, motion = path.read_text().split("MOTION\n")
        self.assertIn("OFFSET 0.000000 -40.000000 0.000000", hierarchy)
        self.assertLess(hierarchy.index("JOINT Spine"), hierarchy.index("JOINT RightUpLeg"))
        self.assertTrue(motion.startswith("Frames: 2\nFrame Time: 0.05000000\n"))
        rows = np.loadtxt(motion.splitlines()[2:])
        np.testing.assert_allclose(rows[:, :3], positions * 100)
        np.testing.assert_allclose(rows[1, 3:].reshape(4, 3), angles[[0, 1, 3, 2]], atol=1e-5)

    def run_cli(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            return subprocess.run(
                [sys.executable, "pa.py", "flooddiffusion2", "walk", *args],
                env=dict(os.environ, COMFY_PYTHON=sys.executable, PA_FLOODDIFFUSION2_ROOT=tmp),
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            )

    def test_rejects_empty_segments(self):
        result = self.run_cli("walk", "jump", "--frames", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("at least one frame", result.stderr)

    def test_missing_assets_give_setup_command(self):
        result = self.run_cli("walk", "--no-preview")
        self.assertEqual(result.returncode, 2)
        self.assertIn("setup_flooddiffusion2.sh", result.stderr)
