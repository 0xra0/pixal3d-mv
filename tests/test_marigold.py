"""Offline checks for the Marigold V2 integration (no ComfyUI server or weights needed).

Marigold V2 = frozen Qwen-Image-Edit DiT + a modality LoRA + fine-tuned VAE decoder;
single-step depth / surface-normals / albedo from one image.
"""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "marigold_v2_predict.json")
DEPTH_LORA = "marigoldv2-depth.safetensors"


class MarigoldWorkflowTest(unittest.TestCase):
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

    def test_core_node_types_and_graph(self):
        with open(WF) as f:
            wf = json.load(f)
        self.assertEqual(wf["1"]["class_type"], "LoadImage")
        self.assertEqual(wf["2"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf["3"]["class_type"], "VAELoader")
        self.assertEqual(wf["4"]["class_type"], "MarigoldV2LoRALoader")
        self.assertEqual(wf["5"]["class_type"], "MarigoldV2Predict")
        self.assertEqual(wf["6"]["class_type"], "MarigoldV2ColorizeDepth")
        self.assertEqual(wf["7"]["class_type"], "SaveImage")
        # frozen backbone + VAE -> LoRA loader -> predictor; raw depth -> colorizer -> save
        self.assertEqual(wf["4"]["inputs"]["model"], ["2", 0])
        self.assertEqual(wf["4"]["inputs"]["vae"], ["3", 0])
        self.assertEqual(wf["5"]["inputs"]["marigold_model"], ["4", 0])
        self.assertEqual(wf["5"]["inputs"]["vae"], ["4", 2])
        self.assertEqual(wf["5"]["inputs"]["image"], ["1", 0])
        self.assertEqual(wf["6"]["inputs"]["raw"], ["5", 1])
        self.assertEqual(wf["7"]["inputs"]["images"], ["6", 0])
        # 2511 GGUF was already on the rig; Qwen Image VAE is the stock one
        self.assertEqual(wf["2"]["inputs"]["unet_name"], "qwen-image-edit-2511-Q3_K_M.gguf")
        self.assertEqual(wf["3"]["inputs"]["vae_name"], "qwen_image_vae.safetensors")


class MarigoldHandlerTest(unittest.TestCase):
    def test_handler_patches_image_modality_lora_resolution_and_prefix(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            captures["stage"] = stage
            return []

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), patch.object(pa.shutil, "copy"):
            with self.assertRaises(SystemExit):  # no PNG produced -> handler exits
                pa.marigold("demo", "/tmp/fake.png", modality="normals", lora="marigoldv2-normals.safetensors",
                            max_side=768, seed=7)
        p = captures["p"]
        self.assertEqual(captures["stage"], "marigold")
        self.assertEqual(p["1"]["inputs"]["image"], "pa_demo_marigold_in.png")
        self.assertEqual(p["4"]["inputs"]["lora_name"], "marigoldv2-normals.safetensors")
        self.assertEqual(p["4"]["inputs"]["modality"], "normals")
        self.assertEqual(p["4"]["inputs"]["auto_download"], False)
        self.assertEqual(p["5"]["inputs"]["max_side"], 768)
        self.assertEqual(p["5"]["inputs"]["encoder_seed"], 7)
        self.assertEqual(p["7"]["inputs"]["filename_prefix"], "MarigoldV2/demo")

    def test_depth_checkpoint_selects_lora_and_parameterization(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return []

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), patch.object(pa.shutil, "copy"):
            with self.assertRaises(SystemExit):
                pa.marigold("demo", "/tmp/fake.png", modality="depth", depth_checkpoint="Disparity-base")
        p = captures["p"]
        self.assertEqual(p["4"]["inputs"]["lora_name"], "marigoldv2-depth-Disparity-base.safetensors")
        self.assertEqual(p["4"]["inputs"]["modality"], "depth")
        self.assertEqual(p["4"]["inputs"]["depth_parameterization"], "disparity")
        self.assertEqual(p["5"]["inputs"]["near_is_bright"], True)

    def test_unknown_modality_rejected(self):
        with patch.object(pa.os.path, "isdir", return_value=True):
            with self.assertRaises(SystemExit):
                pa.marigold("demo", "/tmp/fake.png", modality="segmentation")

    def test_missing_lora_rejected(self):
        def fake_isfile(path):
            return path == "/tmp/fake.png"  # input exists, LoRA does not

        with patch.object(pa.os.path, "isfile", fake_isfile), patch.object(pa.os.path, "isdir", return_value=True):
            with self.assertRaises(SystemExit) as ctx:
                pa.marigold("demo", "/tmp/fake.png", modality="depth")
        self.assertIn("setup_marigold.sh", str(ctx.exception))

    def test_missing_prompt_embeddings_rejected(self):
        def fake_isfile(path):
            return path == "/tmp/fake.png" or path.endswith(".safetensors")  # LoRA yes, .pt no

        with patch.object(pa.os.path, "isfile", fake_isfile), patch.object(pa.os.path, "isdir", return_value=True):
            with self.assertRaises(SystemExit) as ctx:
                pa.marigold("demo", "/tmp/fake.png", modality="depth")
        self.assertIn("setup_marigold.sh", str(ctx.exception))

    def test_non_depth_modality_bypasses_colorizer(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return ["/tmp/comfy_out.png"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa.os, "makedirs"):
            pa.marigold("normshot", "/tmp/fake.png", modality="normals")
        p = captures["p"]
        # node 7 must save the predictor's ready-to-use image, not the depth-only colormap
        self.assertEqual(p["7"]["inputs"]["images"], ["5", 0])
        self.assertNotIn("6", p)  # colorizer omitted entirely
        # output lands in the repo's output/ tree, matching the documented path
        self.assertEqual(copy2.call_args[0][1], os.path.join(pa.HERE, "output", "MarigoldV2", "normshot.png"))

    def test_depth_uses_colorizer_and_repo_output(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return ["/tmp/comfy_out.png"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa.os, "makedirs"):
            pa.marigold("depthshot", "/tmp/fake.png", modality="depth")
        p = captures["p"]
        self.assertEqual(p["7"]["inputs"]["images"], ["6", 0])
        self.assertEqual(p["6"]["inputs"]["raw"], ["5", 1])
        self.assertEqual(copy2.call_args[0][1], os.path.join(pa.HERE, "output", "MarigoldV2", "depthshot.png"))

    def test_is_a_recognised_command(self):
        with open(os.path.join(HERE, "..", "pa.py")) as f:
            src = f.read()
        allowlist = src.split('a[0] not in (', 1)[1].split(') or (a[0]', 1)[0]
        self.assertIn('"marigold"', allowlist)
        dispatch = src.split('elif cmd == "marigold":', 1)[1].split('elif cmd ==', 1)[0]
        self.assertIn("marigold(name, a[2],", dispatch)


if __name__ == "__main__":
    unittest.main()
