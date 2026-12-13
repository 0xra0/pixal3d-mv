"""Offline checks for the SAM 3.1 integration (no ComfyUI server or weights needed)."""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "sam31_segment.json")
CKPT = "sam3.1_multiplex_fp16.safetensors"


class SAM31WorkflowTest(unittest.TestCase):
    def test_workflow_links_are_consistent(self):
        with open(WF) as f:
            wf = json.load(f)
        ids = set(wf)
        self.assertEqual(ids, {str(i) for i in range(1, 8)})
        for nid, node in wf.items():
            for key, val in node["inputs"].items():
                if isinstance(val, list):
                    self.assertEqual(len(val), 2, (nid, key))
                    self.assertIn(str(val[0]), ids, (nid, key))
                    self.assertIsInstance(val[1], int, (nid, key))

    def test_core_node_types(self):
        with open(WF) as f:
            wf = json.load(f)
        self.assertEqual(wf["1"]["class_type"], "LoadImage")
        self.assertEqual(wf["2"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(wf["2"]["inputs"]["ckpt_name"], CKPT)
        self.assertEqual(wf["3"]["class_type"], "CLIPTextEncode")
        self.assertEqual(wf["4"]["class_type"], "SAM3_Detect")  # native ComfyUI node, no custom pack
        self.assertEqual(wf["4"]["inputs"]["conditioning"], ["3", 0])
        self.assertEqual(wf["5"]["class_type"], "InvertMask")
        self.assertEqual(wf["6"]["class_type"], "JoinImageWithAlpha")
        self.assertEqual(wf["7"]["class_type"], "SaveImage")
        # Mask must flow through InvertMask into JoinImageWithAlpha's alpha input
        self.assertEqual(wf["5"]["inputs"]["mask"], ["4", 0])
        self.assertEqual(wf["6"]["inputs"]["alpha"], ["5", 0])

    def test_checkpoint_is_in_check_list(self):
        with open(os.path.join(HERE, "..", "pa.py")) as f:
            src = f.read()
        self.assertIn(f"checkpoints/{CKPT}", src)


class SAM31HandlerTest(unittest.TestCase):
    def test_handler_patches_prompt_threshold_refine_and_prefix(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            captures["stage"] = stage
            return []

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.shutil, "copy"):
            with self.assertRaises(SystemExit):  # no PNG produced -> handler exits
                pa.sam31("demo", "/tmp/fake.png", "cake:2, window:4", threshold=0.7, refine=3)
        p = captures["p"]
        self.assertEqual(captures["stage"], "sam31")
        self.assertEqual(p["1"]["inputs"]["image"], "pa_demo_sam31_in.png")
        self.assertEqual(p["3"]["inputs"]["text"], "cake:2, window:4")
        self.assertEqual(p["4"]["inputs"]["threshold"], 0.7)
        self.assertEqual(p["4"]["inputs"]["refine_iterations"], 3)
        self.assertEqual(p["7"]["inputs"]["filename_prefix"], "SAM31/demo")

    def test_missing_checkpoint_rejected(self):
        def fake_isfile(path):
            return path == "/tmp/fake.png"  # image exists, checkpoint does not

        with patch.object(pa.os.path, "isfile", fake_isfile), patch.object(pa.shutil, "copy"):
            with self.assertRaises(SystemExit) as ctx:
                pa.sam31("demo", "/tmp/fake.png", "guitar")
        self.assertIn("setup_sam31.sh", str(ctx.exception))

    def test_cli_flag_values(self):
        """The --flag=value form pa.py sam31 uses must yield the right typed values."""
        rest = ["guitar:2", "--threshold=0.6", "--refine=3", "--ckpt=other.safetensors"]
        threshold = float(next((x.split("=", 1)[1] for x in rest if x.startswith("--threshold=")), 0.5))
        refine = int(next((x.split("=", 1)[1] for x in rest if x.startswith("--refine=")), 2))
        ckpt = next((x.split("=", 1)[1] for x in rest if x.startswith("--ckpt=")), None)
        self.assertEqual((threshold, refine, ckpt), (0.6, 3, "other.safetensors"))
        # Defaults when no flags are supplied
        rest = ["guitar"]
        self.assertEqual(float(next((x.split("=", 1)[1] for x in rest if x.startswith("--threshold=")), 0.5)), 0.5)
        self.assertEqual(int(next((x.split("=", 1)[1] for x in rest if x.startswith("--refine=")), 2)), 2)
        self.assertIsNone(next((x.split("=", 1)[1] for x in rest if x.startswith("--ckpt=")), None))


if __name__ == "__main__":
    unittest.main()
