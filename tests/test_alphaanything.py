"""Offline checks for the AlphaAnything RGBA integration (no ComfyUI server or weights needed)."""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "alphaanything_t2rgba.json")
ADAPTER = "flux2_klein_base_9b_t2rgba"


class AlphaAnythingWorkflowTest(unittest.TestCase):
    def test_workflow_links_are_consistent(self):
        with open(WF) as f:
            wf = json.load(f)
        ids = set(wf)
        self.assertEqual(ids, {str(i) for i in range(1, 10)})
        for nid, node in wf.items():
            for key, val in node["inputs"].items():
                if isinstance(val, list):
                    self.assertEqual(len(val), 2, (nid, key))
                    self.assertIn(str(val[0]), ids, (nid, key))
                    self.assertIsInstance(val[1], int, (nid, key))

    def test_core_node_types_and_rgba_graph(self):
        with open(WF) as f:
            wf = json.load(f)
        self.assertEqual(wf["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf["1"]["inputs"]["unet_name"], "flux-2-klein-base-9b-Q8_0.gguf")
        self.assertEqual(wf["2"]["class_type"], "CLIPLoaderGGUF")
        self.assertEqual(wf["2"]["inputs"]["type"], "flux2")
        self.assertEqual(wf["3"]["class_type"], "VAELoader")
        self.assertEqual(wf["5"]["class_type"], "AlphaAnythingLoRALoader")
        self.assertEqual(wf["5"]["inputs"]["adapter"], ADAPTER)
        self.assertEqual(wf["6"]["class_type"], "KSampler")
        self.assertEqual(wf["6"]["inputs"]["model"], ["5", 0])  # LoRA loader sits between UNET and sampler
        self.assertEqual(wf["9"]["class_type"], "EmptyLatentImage")
        self.assertEqual(wf["7"]["class_type"], "AlphaAnythingVaeDecode")
        self.assertEqual(wf["7"]["inputs"]["samples"], ["6", 0])
        self.assertEqual(wf["7"]["inputs"]["alpha"], ["5", 1])  # alpha branch output drives RGBA decode
        self.assertEqual(wf["8"]["class_type"], "SaveImage")
        self.assertEqual(wf["8"]["inputs"]["images"], ["7", 0])


class AlphaAnythingHandlerTest(unittest.TestCase):
    def test_handler_patches_prompt_seed_size_steps_and_prefix(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            captures["stage"] = stage
            return []

        with patch.object(pa, "run", fake_run), \
             patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.shutil, "copy2"):
            with self.assertRaises(SystemExit):  # no PNG produced -> handler exits
                pa.alpha("demo", "a glass butterfly", seed=123, size=768, steps=12)
        p = captures["p"]
        self.assertEqual(captures["stage"], "alpha")
        self.assertEqual(p["4"]["inputs"]["text"], "a glass butterfly")
        self.assertEqual(p["6"]["inputs"]["seed"], 123)
        self.assertEqual(p["6"]["inputs"]["steps"], 12)
        self.assertEqual(p["9"]["inputs"]["width"], 768)
        self.assertEqual(p["9"]["inputs"]["height"], 768)
        self.assertEqual(p["8"]["inputs"]["filename_prefix"], "AlphaAnything/demo")

    def test_missing_node_pack_rejected(self):
        def fake_isdir(_path):
            return False  # node pack missing everywhere

        with patch.object(pa.os.path, "isdir", fake_isdir), patch.object(pa.os.path, "isfile", return_value=True):
            with self.assertRaises(SystemExit) as ctx:
                pa.alpha("demo", "a glass butterfly")
        self.assertIn("setup_alphaanything.sh", str(ctx.exception))

    def test_missing_adapter_rejected(self):
        def fake_isfile(path):
            return "alpha_decoder.safetensors" not in path  # adapter missing, unet exists

        with patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.os.path, "isfile", fake_isfile):
            with self.assertRaises(SystemExit) as ctx:
                pa.alpha("demo", "a glass butterfly")
        self.assertIn("setup_alphaanything.sh", str(ctx.exception))

    def test_handler_copies_rgba_output(self):
        from unittest.mock import MagicMock

        captures = {}

        def fake_run(_p, _stage):
            return ["/tmp/fake_output.png"]

        def fake_copy(s, d):
            captures["src"] = s
            captures["dst"] = d

        image = MagicMock()
        image.mode = "RGBA"
        with patch.object(pa, "run", fake_run), \
             patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.os, "makedirs"), \
             patch.object(pa.shutil, "copy2", fake_copy), \
             patch("PIL.Image.open", return_value=image) as mock_open:
            out = pa.alpha("demo", "a glass butterfly")
        self.assertEqual(captures["src"], "/tmp/fake_output.png")
        self.assertTrue(captures["dst"].endswith(os.path.join("AlphaAnything", "demo.png")))
        self.assertEqual(out, captures["dst"])
        mock_open.assert_called_once_with(captures["dst"])


class AlphaAnythingCLITest(unittest.TestCase):
    def test_alpha_is_a_recognised_command(self):
        """The top-level command allowlist must route `pa.py alpha` to the handler."""
        src = open(os.path.join(HERE, "..", "pa.py")).read()
        allowlist = src.split('a[0] not in (', 1)[1].split(') or (a[0]', 1)[0]
        self.assertIn('"alpha"', allowlist)
        dispatch = src.split('elif cmd == "alpha":', 1)[1].split('elif cmd ==', 1)[0]
        self.assertIn("alpha(name, a[2], seed, size, steps, adapter)", dispatch)


if __name__ == "__main__":
    unittest.main()
