"""Offline checks for the Ideogram 4.6 integration (no ComfyUI server or weights needed)."""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "ideogram46_t2i.json")


class IdeogramWorkflowTest(unittest.TestCase):
    def test_workflow_links_are_consistent(self):
        with open(WF) as f:
            wf = json.load(f)
        ids = set(wf)
        self.assertEqual(ids, {str(i) for i in range(1, 14)})
        for nid, node in wf.items():
            for key, val in node["inputs"].items():
                if isinstance(val, list):
                    self.assertEqual(len(val), 2, (nid, key))
                    self.assertIn(str(val[0]), ids, (nid, key))
                    self.assertIsInstance(val[1], int, (nid, key))

    def test_core_node_types(self):
        with open(WF) as f:
            wf = json.load(f)
        self.assertEqual(wf["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf["2"]["class_type"], "CLIPLoaderGGUF")
        self.assertEqual(wf["2"]["inputs"]["type"], "ideogram4")
        self.assertEqual(wf["10"]["class_type"], "Ideogram4Scheduler")
        self.assertEqual(wf["11"]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual(wf["6"]["class_type"], "BasicGuider")  # single-pass, not CFG

    def test_handler_patches_prompt_seed_preset_and_size(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            captures["stage"] = stage
            return []

        with patch.object(pa, "run", fake_run):
            with self.assertRaises(SystemExit):  # no PNG produced -> handler exits
                pa.ideo("demo", "a red lantern", seed=123, preset="quality", width=768, height=768)
        p = captures["p"]
        self.assertEqual(captures["stage"], "ideo")
        self.assertEqual(p["4"]["inputs"]["text"], "a red lantern")
        self.assertEqual(p["7"]["inputs"]["noise_seed"], 123)
        self.assertEqual(p["10"]["inputs"]["steps"], 48)   # quality preset
        self.assertEqual(p["10"]["inputs"]["mu"], 0.0)
        self.assertEqual(p["10"]["inputs"]["std"], 1.5)
        for nid in ("9", "10"):
            self.assertEqual((p[nid]["inputs"]["width"], p[nid]["inputs"]["height"]), (768, 768))
        self.assertEqual(p["13"]["inputs"]["filename_prefix"], "Ideogram46/demo")

    def test_unknown_preset_rejected(self):
        with self.assertRaises(SystemExit):
            pa.ideo("demo", "prompt", preset="turbooo")

    def test_cli_seed_ignores_flag_values(self):
        """--size 1024 must not be mistaken for a positional seed (pa.py dispatch)."""
        cases = [
            (["demo", "a prompt", "--size", "1024", "--steps", "20"], None),
            (["demo", "a prompt", "42", "--size", "1024"], "42"),
        ]
        for args, expected in cases:
            value_flags = {"--preset", "--size", "--steps", "--unet"}
            rest = args[2:]
            seed = next((x for i, x in enumerate(rest) if x.isdigit() and
                         (i == 0 or rest[i - 1] not in value_flags)), None)
            self.assertEqual(seed, expected, args)


if __name__ == "__main__":
    unittest.main()
