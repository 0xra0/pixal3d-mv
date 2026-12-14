"""Exercise HY-Motion argument/prompt handling and file collection without ComfyUI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    import hymotion
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Run with Comfy Python for {error.name}") from error


def prompt_for(*flags):
    args = hymotion.arguments(["tester", "A person jogs in place.", *flags])
    return hymotion.build_prompt(args, "hymotion_stage/tester_token", "3d/rig.glb" if "--rig" in flags else "")


class HYMotionTests(unittest.TestCase):
    def test_prompt_wires_nodes(self):
        p = prompt_for("--duration", "4", "--seed", "7", "--samples", "2", "--cfg", "6")
        self.assertEqual(p["1"]["inputs"]["model_name"], "HY-Motion-1.0-Lite")
        self.assertEqual(p["2"]["class_type"], "HYMotionLoadLLMGGUF")
        self.assertEqual(p["3"]["inputs"]["text"], "A person jogs in place.")
        self.assertEqual(p["4"]["inputs"]["duration"], 4)
        self.assertEqual(p["4"]["inputs"]["seed"], 7)
        self.assertEqual(p["4"]["inputs"]["num_samples"], 2)
        self.assertEqual(p["4"]["inputs"]["cfg_scale"], 6)
        self.assertEqual(p["3"]["inputs"]["llm"], ["2", 0])
        self.assertEqual(p["5"]["inputs"]["output_dir"], "hymotion_stage/tester_token")
        self.assertNotIn("7", p)  # no rig: retarget node is omitted

    def test_rig_and_encoder_variants(self):
        p = prompt_for("--model", "standard", "--llm", "int8", "--llm-cpu", "--rig", "x.glb", "--yaw", "180")
        self.assertEqual(p["1"]["inputs"]["model_name"], "HY-Motion-1.0")
        self.assertEqual(p["2"]["class_type"], "HYMotionLoadLLM")
        self.assertEqual(p["2"]["inputs"]["quantization"], "int8")
        self.assertTrue(p["2"]["inputs"]["offload_to_cpu"])
        self.assertEqual(p["7"]["inputs"]["target_glb_path"], "3d/rig.glb")
        self.assertEqual(p["7"]["inputs"]["yaw_offset"], 180)
        p = prompt_for()
        self.assertEqual(p["2"]["inputs"]["device_strategy"], "cpu")
        p = prompt_for("--llm-gpu")
        self.assertEqual(p["2"]["inputs"]["device_strategy"], "balanced")
        with self.assertRaises(SystemExit):
            hymotion.arguments(["tester", "walk", "--llm-cpu", "--llm-gpu"])

    def test_invalid_arguments(self):
        for flags in (("--duration", "0"), ("--duration", "13"), ("--samples", "5"),
                      ("--cfg", "0"), ("--seed", "-1"), ("--yaw", "181"), ("--scale", "11")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                hymotion.arguments(["tester", "walk", *flags])

    def test_npz_validation(self):
        tmp = Path(tempfile.mkdtemp())
        good = tmp / "good.npz"
        np.savez(good, keypoints3d=np.zeros((12, 24, 3)), duration=3.0)
        self.assertEqual(hymotion.check_npz(good), (12, 3.0))
        bad = tmp / "bad.npz"
        np.savez(bad, duration=3.0)
        with self.assertRaises(ValueError):
            hymotion.check_npz(bad)
        np.savez(bad, keypoints3d=np.full((4, 24, 3), np.nan), duration=3.0)
        with self.assertRaises(ValueError):
            hymotion.check_npz(bad)

    def test_collect_renames_and_reports(self):
        tmp = Path(tempfile.mkdtemp())
        stage, out = tmp / "stage", tmp / "out"
        stage.mkdir()
        np.savez(stage / "motion_2026_a_000.npz", keypoints3d=np.zeros((8, 24, 3)), duration=2.0)
        (stage / "motion_2026_a_000.fbx").write_bytes(b"fbx")
        (stage / "unrelated.txt").write_text("skip")
        files, report, _ = hymotion.collect(stage, out, "runner")
        self.assertEqual([Path(f).name for f in files],
                         ["runner_2026_a_000.fbx", "runner_2026_a_000.npz"])
        self.assertEqual(report["frames"], 8)
        self.assertEqual(report["duration"], 2.0)
        self.assertEqual(json.loads((out / "runner.report.json").read_text()), report)
        with self.assertRaises(RuntimeError):
            hymotion.collect(Path(tempfile.mkdtemp()), out, "empty")

    def test_cli_help(self):
        result = subprocess.run([sys.executable, "pa.py", "hymotion", "--help"],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("HY-Motion", result.stdout)
        self.assertIn("--rig", result.stdout)


if __name__ == "__main__":
    unittest.main()
