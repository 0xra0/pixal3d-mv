"""Offline checks for the PBRFusion4 depth/normal integration (no ComfyUI or weights needed).

The node pack generates five outputs from one baked-texture image: raw depth,
bilateral-filtered depth, normal, Scharr normal and intensity. The CLI saves all five
as PNGs under output/PBRFusion4/<name>_<kind>.png.
"""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "pbrfusion4_depth_normal.json")
KINDS = ("depth", "depth_filtered", "normal", "normal_scharr", "intensity")


class PBRFusion4WorkflowTest(unittest.TestCase):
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
        self.assertEqual(wf["2"]["class_type"], "AIXPOLY_PBRFusion4SimpleDepthAndNormalGenerator")
        for i, kind in enumerate(KINDS):
            nid = str(3 + i)
            self.assertEqual(wf[nid]["class_type"], "SaveImage", nid)
            self.assertEqual(wf[nid]["inputs"]["images"], ["2", i], (nid, kind))
            self.assertEqual(wf[nid]["inputs"]["filename_prefix"], f"PBRFusion4/out_{kind}")
        self.assertEqual(wf["2"]["inputs"]["image"], ["1", 0])


class PBRFusion4HandlerTest(unittest.TestCase):
    def test_patches_generator_inputs_and_copies_all_five_outputs(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            captures["stage"] = stage
            # filtered variant first: a loose substring match would steal the plain-depth slot
            return [f"/tmp/PBRFusion4/brick_depth_filtered_00001.png"] + \
                   [f"/tmp/PBRFusion4/brick_{k}_00001.png" for k in KINDS if k != "depth_filtered"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa.os, "makedirs"):
            pa.pbrfusion4("brick", "/tmp/fake.png", intensity_blend=0.5, opengl_normal=True,
                          optimize=False, bilateral_d=7, bilateral_sigma_color=60.0,
                          bilateral_sigma_space=40.0, scharr_scale_xy=1.6)
        p = captures["p"]
        self.assertEqual(captures["stage"], "pbrfusion4")
        self.assertEqual(p["1"]["inputs"]["image"], "pa_brick_pbrfusion4_in.png")
        gen = p["2"]["inputs"]
        self.assertEqual(gen["intensity_blend"], 0.5)
        self.assertEqual(gen["opengl_normal"], True)
        self.assertEqual(gen["optimize"], False)
        self.assertEqual(gen["bilateral_d"], 7)
        self.assertEqual(gen["bilateral_sigma_color"], 60.0)
        self.assertEqual(gen["bilateral_sigma_space"], 40.0)
        self.assertEqual(gen["scharr_scale_xy"], 1.6)
        outs = [c[0][1] for c in copy2.call_args_list]
        self.assertEqual(outs, [os.path.join(pa.HERE, "output", "PBRFusion4", f"brick_{k}.png")
                                for k in KINDS])

    def test_defaults_match_upstream_node(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"] = p
            return [f"/tmp/PBRFusion4/default_{k}_00001.png" for k in KINDS]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2"), \
             patch.object(pa.os, "makedirs"):
            pa.pbrfusion4("default", "/tmp/fake.png")
        gen = captures["p"]["2"]["inputs"]
        self.assertEqual(gen["intensity_blend"], 0.30)
        self.assertEqual(gen["opengl_normal"], False)
        self.assertEqual(gen["optimize"], True)
        self.assertEqual(gen["bilateral_d"], 10)
        self.assertEqual(gen["bilateral_sigma_color"], 50.0)
        self.assertEqual(gen["bilateral_sigma_space"], 50.0)
        self.assertEqual(gen["scharr_scale_xy"], 1.0)

    def test_missing_input_image_rejected(self):
        with patch.object(pa.os.path, "isfile", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                pa.pbrfusion4("bad", "/tmp/missing.png")
        self.assertIn("no such image", str(ctx.exception))

    def test_missing_model_rejected(self):
        def fake_isfile(path):
            return path == "/tmp/fake.png"  # image yes, model no

        with patch.object(pa.os.path, "isfile", fake_isfile):
            with self.assertRaises(SystemExit) as ctx:
                pa.pbrfusion4("bad", "/tmp/fake.png")
        self.assertIn("setup_pbrfusion4.sh", str(ctx.exception))

    def test_missing_pack_rejected(self):
        def fake_isdir(path):
            return False

        with patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", fake_isdir):
            with self.assertRaises(SystemExit) as ctx:
                pa.pbrfusion4("bad", "/tmp/fake.png")
        self.assertIn("setup_pbrfusion4.sh", str(ctx.exception))

    def test_no_output_rejected(self):
        with patch.object(pa, "run", return_value=[]), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), patch.object(pa.shutil, "copy"):
            with self.assertRaises(SystemExit) as ctx:
                pa.pbrfusion4("empty", "/tmp/fake.png")
        self.assertIn("no PNG", str(ctx.exception))

    def test_is_a_recognised_command(self):
        with open(os.path.join(HERE, "..", "pa.py")) as f:
            src = f.read()
        allowlist = src.split('a[0] not in (', 1)[1].split(') or (a[0]', 1)[0]
        self.assertIn('"pbrfusion4"', allowlist)
        dispatch = src.split('elif cmd == "pbrfusion4":', 1)[1].split('elif cmd ==', 1)[0]
        self.assertIn("pbrfusion4(name, a[2],", dispatch)


if __name__ == "__main__":
    unittest.main()
