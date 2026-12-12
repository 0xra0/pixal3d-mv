"""Offline checks for the MoGe monocular-geometry integration (no ComfyUI server or weights needed).

MoGe ships natively in ComfyUI 0.38 (comfy_extras/nodes_moge.py): one image -> point maps,
depth and normals. The CLI renders a depth/normal/mask preview or triangulates a textured GLB.
"""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "moge_geometry.json")
MODEL = "moge_2_vitl_normal_fp16.safetensors"


class MogeWorkflowTest(unittest.TestCase):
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
        self.assertEqual(wf["2"]["class_type"], "LoadMoGeModel")
        self.assertEqual(wf["3"]["class_type"], "MoGeInference")
        self.assertEqual(wf["4"]["class_type"], "MoGeRender")
        self.assertEqual(wf["5"]["class_type"], "SaveImage")
        self.assertEqual(wf["6"]["class_type"], "MoGePointMapToMesh")
        self.assertEqual(wf["7"]["class_type"], "SaveGLB")
        # input -> inference; model -> inference; geometry -> both output branches
        self.assertEqual(wf["3"]["inputs"]["image"], ["1", 0])
        self.assertEqual(wf["3"]["inputs"]["moge_model"], ["2", 0])
        self.assertEqual(wf["4"]["inputs"]["moge_geometry"], ["3", 0])
        self.assertEqual(wf["5"]["inputs"]["images"], ["4", 0])
        self.assertEqual(wf["6"]["inputs"]["moge_geometry"], ["3", 0])
        self.assertEqual(wf["7"]["inputs"]["mesh"], ["6", 0])
        self.assertEqual(wf["2"]["inputs"]["model_name"], MODEL)


class MogeHandlerTest(unittest.TestCase):
    def test_render_mode_patches_inputs_and_copies_repo_output(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            captures["stage"] = stage
            return ["/tmp/comfy_moge.png"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa.os, "makedirs"):
            pa.moge("depthshot", "/tmp/fake.png", mode="depth_colored", resolution=6, fov=60)
        p = captures["p"]
        self.assertEqual(captures["stage"], "moge")
        self.assertEqual(p["1"]["inputs"]["image"], "pa_depthshot_moge_in.png")
        self.assertEqual(p["2"]["inputs"]["model_name"], MODEL)
        self.assertEqual(p["3"]["inputs"]["resolution_level"], 6)
        self.assertEqual(p["3"]["inputs"]["fov_x_degrees"], 60.0)
        self.assertEqual(p["3"]["inputs"]["batch_size"], 1)
        self.assertEqual(p["4"]["inputs"]["output"], "depth_colored")
        self.assertEqual(p["5"]["inputs"]["filename_prefix"], "MoGe/depthshot")
        # mesh branch is inactive for a render: both nodes must be dropped
        self.assertNotIn("6", p)
        self.assertNotIn("7", p)
        self.assertEqual(copy2.call_args[0][1], os.path.join(pa.HERE, "output", "MoGe", "depthshot.png"))

    def test_mesh_mode_drops_render_branch_and_copies_glb(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return ["/tmp/comfy_moge.glb"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa.os, "makedirs"):
            pa.moge("rockmesh", "/tmp/fake.png", mode="mesh", decimation=2, texture=False)
        p = captures["p"]
        self.assertEqual(p["6"]["inputs"]["decimation"], 2)
        self.assertEqual(p["6"]["inputs"]["texture"], False)
        self.assertEqual(p["7"]["inputs"]["filename_prefix"], "MoGe/rockmesh")
        self.assertNotIn("4", p)
        self.assertNotIn("5", p)
        self.assertEqual(copy2.call_args[0][1], os.path.join(pa.HERE, "output", "MoGe", "rockmesh.glb"))

    def test_default_mode_is_colored_depth(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return ["/tmp/comfy_moge.png"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2"), \
             patch.object(pa.os, "makedirs"):
            pa.moge("default", "/tmp/fake.png")
        self.assertEqual(captures["p"]["4"]["inputs"]["output"], "depth_colored")

    def test_normal_mode_selects_opengl_green_convention(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return ["/tmp/comfy_moge.png"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2"), \
             patch.object(pa.os, "makedirs"):
            pa.moge("normalshot", "/tmp/fake.png", mode="normal")
        self.assertEqual(captures["p"]["4"]["inputs"]["output"], "normal_opengl")

    def test_unknown_mode_rejected(self):
        with self.assertRaises(SystemExit):
            pa.moge("bad", "/tmp/fake.png", mode="segmentation")

    def test_missing_input_image_rejected(self):
        with patch.object(pa.os.path, "isfile", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                pa.moge("bad", "/tmp/missing.png")
        self.assertIn("no such image", str(ctx.exception))

    def test_missing_checkpoint_rejected(self):
        def fake_isfile(path):
            return path == "/tmp/fake.png"  # image yes, checkpoint no

        with patch.object(pa.os.path, "isfile", fake_isfile):
            with self.assertRaises(SystemExit) as ctx:
                pa.moge("bad", "/tmp/fake.png")
        self.assertIn("setup_moge.sh", str(ctx.exception))

    def test_no_output_rejected(self):
        with patch.object(pa, "run", return_value=[]), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.shutil, "copy"):
            with self.assertRaises(SystemExit) as ctx:
                pa.moge("empty", "/tmp/fake.png")
        self.assertIn("no PNG", str(ctx.exception))

    def test_is_a_recognised_command(self):
        with open(os.path.join(HERE, "..", "pa.py")) as f:
            src = f.read()
        allowlist = src.split('a[0] not in (', 1)[1].split(') or (a[0]', 1)[0]
        self.assertIn('"moge"', allowlist)
        dispatch = src.split('elif cmd == "moge":', 1)[1].split('elif cmd ==', 1)[0]
        self.assertIn("moge(name, a[2],", dispatch)


if __name__ == "__main__":
    unittest.main()
