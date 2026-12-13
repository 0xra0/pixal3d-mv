"""Offline checks for the SkinTokens auto-rigging integration (no ComfyUI server or weights needed).

ComfyUI-SkinTokens (Aero-Ex) is a dependency-free port of VAST-AI's SkinTokens/TokenRig:
mesh in -> predicted skeleton + skinning weights -> rigged GLB out. The CLI copies the
input mesh into ComfyUI's input/3d/, patches an API graph, and copies the GLB into the repo.
"""
import json
import os
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, "..", "workflows", "skintokens_rig.json")
MODEL = "skintokens_bf16.safetensors"


class SkinTokensWorkflowTest(unittest.TestCase):
    def test_workflow_links_are_consistent(self):
        with open(WF) as f:
            wf = json.load(f)
        ids = set(wf)
        self.assertEqual(ids, {"1", "2", "3", "4"})
        for nid, node in wf.items():
            for key, val in node["inputs"].items():
                if isinstance(val, list):
                    self.assertEqual(len(val), 2, (nid, key))
                    self.assertIn(str(val[0]), ids, (nid, key))
                    self.assertIsInstance(val[1], int, (nid, key))

    def test_core_node_types_and_graph(self):
        with open(WF) as f:
            wf = json.load(f)
        self.assertEqual(wf["1"]["class_type"], "Load3D")
        self.assertEqual(wf["2"]["class_type"], "SkinTokensModelLoader")
        self.assertEqual(wf["3"]["class_type"], "SkinTokensGenerator")
        self.assertEqual(wf["4"]["class_type"], "SaveGLB")
        # mesh -> generator; checkpoint loader -> generator; rig -> save
        self.assertEqual(wf["3"]["inputs"]["model"], ["2", 0])
        self.assertEqual(wf["3"]["inputs"]["model_3d"], ["1", 6])
        self.assertEqual(wf["4"]["inputs"]["mesh"], ["3", 0])
        self.assertEqual(wf["2"]["inputs"]["model_name"], MODEL)


class SkinTokensHandlerTest(unittest.TestCase):
    def test_patches_inputs_and_copies_repo_output(self):
        captures = {}

        def fake_run(p, stage):
            captures["p"], captures["stage"] = p, stage
            return ["/tmp/comfy_rigged.glb"]

        with patch.object(pa, "run", fake_run), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.shutil, "copy"), patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa.os, "makedirs"):
            out = pa.skintokens("walker", "/tmp/fake.glb", seed=7, num_beams=4, top_k=9, top_p=0.9,
                                temperature=1.2, repetition_penalty=2.5, use_skeleton=True,
                                bone_names="mixamo", postprocess=True, skeleton_style="rignet")
        p = captures["p"]
        self.assertEqual(captures["stage"], "skintokens")
        self.assertEqual(p["1"]["inputs"]["model_file"], "3d/pa_walker_skintokens_in.glb")
        self.assertEqual(p["2"]["inputs"]["model_name"], MODEL)
        self.assertEqual(p["3"]["inputs"]["seed"], 7)
        self.assertEqual(p["3"]["inputs"]["num_beams"], 4)
        self.assertEqual(p["3"]["inputs"]["top_k"], 9)
        self.assertEqual(p["3"]["inputs"]["top_p"], 0.9)
        self.assertEqual(p["3"]["inputs"]["temperature"], 1.2)
        self.assertEqual(p["3"]["inputs"]["repetition_penalty"], 2.5)
        self.assertTrue(p["3"]["inputs"]["use_skeleton"])
        self.assertEqual(p["3"]["inputs"]["bone_names"], "mixamo")
        self.assertTrue(p["3"]["inputs"]["postprocess"])
        self.assertEqual(p["3"]["inputs"]["skeleton_style"], "rignet")
        self.assertEqual(p["4"]["inputs"]["filename_prefix"], "3d/skintokens_walker")
        self.assertEqual(copy2.call_args[0][1], os.path.join(pa.HERE, "output", "SkinTokens", "walker.glb"))
        self.assertEqual(out, os.path.join(pa.HERE, "output", "SkinTokens", "walker.glb"))

    def test_rejects_missing_mesh(self):
        with patch.object(pa.os.path, "isfile", return_value=False):
            with self.assertRaises(SystemExit):
                pa.skintokens("walker", "/tmp/nope.glb")

    def test_rejects_missing_checkpoint(self):
        # input file exists, checkpoint does not, node pack does
        with patch.object(pa.os.path, "isfile", side_effect=lambda p: not p.endswith(MODEL)), \
             patch.object(pa.os.path, "isdir", return_value=True):
            with self.assertRaises(SystemExit):
                pa.skintokens("walker", "/tmp/fake.glb")

    def test_rejects_missing_node_pack(self):
        with patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=False):
            with self.assertRaises(SystemExit):
                pa.skintokens("walker", "/tmp/fake.glb")

    def test_rejects_no_output(self):
        with patch.object(pa, "run", return_value=[]), patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), patch.object(pa.shutil, "copy"), \
             patch.object(pa.os, "makedirs"):
            with self.assertRaises(SystemExit):
                pa.skintokens("walker", "/tmp/fake.glb")


class SkinTokensCliTest(unittest.TestCase):
    def test_cli_allowlist_and_dispatch(self):
        with open(os.path.join(HERE, "..", "pa.py")) as f:
            src = f.read()
        cli = src.split("if __name__")[1]
        self.assertIn('"skintokens"', cli.split("cmd = a[0]")[0])
        self.assertIn('elif cmd == "skintokens":', cli)
        # every flag the handler exposes must be parsed by the dispatch branch
        branch = cli.split('elif cmd == "skintokens":')[1].split('elif cmd ==')[0]
        for flag in ("--seed", "--num-beams", "--top-k", "--top-p", "--temperature",
                     "--repetition-penalty", "--use-skeleton", "--bones", "--postprocess",
                     "--style", "--checkpoint"):
            self.assertIn(flag, branch)


if __name__ == "__main__":
    unittest.main()
