"""Run with: python -m unittest discover -s tests -v (no Blender needed)."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from urllib.error import URLError
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hi3d_refine
import pa


class Hi3dArgumentsTests(unittest.TestCase):
    def test_defaults_and_positionals(self):
        self.assertEqual(pa.hi3d_arguments([]), dict(glb=None, seed=0, resolution=1024, steps=25,
                                                     cpu_offload=False, offline=False,
                                                     local=False, chain=False))
        self.assertEqual(pa.hi3d_arguments(["x/raw.glb", "7", "--resolution", "512", "--steps", "30",
                                            "--cpu-offload", "--offline"]),
                         dict(glb="x/raw.glb", seed=7, resolution=512, steps=30, cpu_offload=True,
                              offline=True, local=False, chain=False))

    def test_flags_in_either_order_and_form(self):
        args = pa.hi3d_arguments(["--resolution=1536", "--cpu-offload", "--steps=10", "m.glb", "3"])
        self.assertEqual((args["glb"], args["seed"], args["resolution"], args["steps"], args["cpu_offload"]),
                         ("m.glb", 3, 1536, 10, True))

    def test_local_and_chain_flags_reach_the_parser(self):
        args = pa.hi3d_arguments(["m.glb", "--local", "--chain"])
        self.assertTrue(args["local"])
        self.assertTrue(args["chain"])

    def test_rejects_malformed_arguments(self):
        for bad in (["--resolution", "999"], ["--resolution"], ["--resolution", "abc"], ["--resolution="],
                    ["--steps"], ["--steps", "0"], ["--steps=x"], ["m.glb", "1", "2"], ["m.glb", "nonsense"],
                    ["a.glb", "b.glb"], ["--bogus"]):
            with self.assertRaises(SystemExit, msg=str(bad)):
                pa.hi3d_arguments(bad)


class Hi3dStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "input" / "lantern_views").mkdir(parents=True)
        (self.root / "input" / "lantern_views" / "front.png").write_bytes(b"png")
        (self.root / "output" / "3D").mkdir(parents=True)
        self.raw = self.root / "output" / "3D" / "lantern_01.glb"
        self.raw.write_bytes(b"glb")
        self.out = self.root / "output" / "3D" / "lantern_hi3d.glb"
        self.models = self.root / "models"
        self.fake_python = self.root / "venv" / "bin" / "python"
        self.fake_python.parent.mkdir(parents=True)
        self.fake_python.write_text("#!/bin/sh\n")
        for p in (patch.object(pa, "COMFY", str(self.root)),
                  patch.object(pa, "HI3D_PYTHON", str(self.fake_python)),
                  patch.object(pa, "HI3D_MODEL", str(self.models / "Hi3Dv1.0"))):
            p.start()
            self.addCleanup(p.stop)

    def run_fake(self, status="refined", returncode=0, write_output=True):
        """pa.hi3d with the child process replaced; the fake writes log, GLB and report like the runner does."""
        recorded = {}

        def child(args, log, timeout):
            recorded["args"] = args
            Path(log).write_text("HI3D OK\n")
            if write_output:
                self.out.write_bytes(b"glb")
                with self.out.with_suffix(".report.json").open("w") as stream:
                    json.dump({"status": status, "faces": 10, "coarse_faces": 5, "seconds": 1.0,
                               "cuda_device": "NVIDIA X"}, stream)
            return returncode

        with patch.object(pa, "run_asset_process", side_effect=child):
            recorded["out"] = pa.hi3d("lantern")
        return recorded

    def test_refines_the_newest_raw_mesh_with_env_python_and_local_models(self):
        dino = self.models / "dinov2-large"
        dino.mkdir(parents=True)
        (dino / "config.json").write_text("{}")
        recorded = self.run_fake()
        self.assertEqual(Path(recorded["out"]), self.out)
        args = recorded["args"]
        self.assertEqual(Path(args[0]), self.fake_python)
        self.assertEqual(Path(args[1]), Path(pa.__file__).parent / "hi3d_refine.py")
        at = lambda flag: args[args.index(flag) + 1]   # noqa: E731
        self.assertEqual(Path(at("--coarse")), self.raw)
        self.assertEqual(Path(at("--image")), self.root / "input" / "lantern_views" / "front.png")
        self.assertEqual(Path(at("--output")), self.out)
        self.assertEqual(Path(at("--model")), self.models / "Hi3Dv1.0")
        self.assertEqual(Path(at("--dino-model")), dino)
        self.assertNotIn("--clip-model", args)   # not downloaded: Hi3D takes that encoder from the Hub
        for absent in ("--cpu-offload", "--offline"):
            self.assertNotIn(absent, args)

    def test_options_reach_the_runner(self):
        seen = {}

        def child(args, log, timeout):
            seen["args"] = args
            Path(log).write_text("HI3D FAIL: test\n")
            return 1

        with patch.object(pa, "run_asset_process", side_effect=child):
            with self.assertRaises(SystemExit):
                pa.hi3d("lantern", str(self.raw), resolution=512, steps=8, seed=9, cpu_offload=True, offline=True)
        args = seen["args"]
        at = lambda flag: args[args.index(flag) + 1]   # noqa: E731
        self.assertEqual((at("--resolution"), at("--steps"), at("--seed")), ("512", "8", "9"))
        self.assertIn("--cpu-offload", args)
        self.assertIn("--offline", args)

    def test_bad_inputs_exit_before_anything_runs(self):
        with patch.object(pa, "run_asset_process") as child:
            with self.assertRaises(SystemExit) as ctx:
                pa.hi3d("lantern", str(self.root / "gone.glb"))
            self.assertIn("no such mesh", str(ctx.exception))
            self.out.write_bytes(b"glb")
            with self.assertRaises(SystemExit) as ctx:
                pa.hi3d("lantern", str(self.out))
            self.assertIn("own output", str(ctx.exception))
            (self.root / "input" / "lantern_views" / "front.png").unlink()
            with self.assertRaises(SystemExit) as ctx:
                pa.hi3d("lantern")
            self.assertIn("front.png", str(ctx.exception))
        child.assert_not_called()

    def test_rejects_a_failed_stale_or_incomplete_run(self):
        with self.assertRaises(SystemExit):
            self.run_fake(returncode=1)
        with self.assertRaises(SystemExit):
            self.run_fake(status="pending")
        with self.assertRaises(SystemExit):
            self.run_fake(write_output=False)   # neither a report nor a GLB
        with self.out.with_suffix(".report.json").open("w") as stream:   # a report older than the new run
            stream.write('{"status": "refined"}')
        self.out.write_bytes(b"glb")
        with self.assertRaises(SystemExit):
            self.run_fake(write_output=False)

    def test_crashed_run_output_is_never_the_next_raw_input(self):
        self.out.write_bytes(b"glb")   # the runner died after exporting, before writing its report
        self.assertEqual(pa.newest_mesh("lantern"), str(self.raw))

    def test_missing_env_python_points_at_setup(self):
        with patch.object(pa, "HI3D_PYTHON", str(self.root / "nope" / "python")):
            with self.assertRaises(SystemExit) as ctx:
                pa.hi3d("lantern")
            self.assertIn("setup_hi3d.sh", str(ctx.exception))

    def test_broken_env_or_timeout_exits_cleanly(self):
        with patch.object(pa, "run_asset_process", side_effect=PermissionError(13, "Permission denied")):
            with self.assertRaises(SystemExit) as ctx:
                pa.hi3d("lantern")
            self.assertIn("failed to start", str(ctx.exception))
        with patch.object(pa, "run_asset_process", side_effect=pa.subprocess.TimeoutExpired("cmd", 1)):
            with self.assertRaises(SystemExit) as ctx:
                pa.hi3d("lantern")
            self.assertIn("timed out", str(ctx.exception))

    def check(self):
        """pa.check() with everything that needs Blender, the server or a GPU neutralised."""
        fake = SimpleNamespace(returncode=0, stdout="True\n", stderr="")
        with patch.object(pa.shutil, "which", return_value=None), \
                patch.object(pa.subprocess, "run", return_value=fake), \
                patch.object(pa.urllib.request, "urlopen", side_effect=URLError("down")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            problems = pa.check()
        return problems, out.getvalue()

    def test_check_reports_the_hi3d_env_and_what_is_downloaded(self):
        model = self.models / "Hi3Dv1.0"
        for name in pa.HI3D_FILES[:-1]:
            (model / name).parent.mkdir(parents=True, exist_ok=True)
            (model / name).write_bytes(b"x")
        problems, text = self.check()
        self.assertIn("ok   hi3d env imports sparc3d, cuda=True", text)
        self.assertIn("MISSING hi3d model files: transformer_1024/model.safetensors", text)
        self.assertIn("note  hi3d dinov2-large not local", text)
        (model / pa.HI3D_FILES[-1]).write_bytes(b"x")
        fewer, text = self.check()
        self.assertEqual(problems - fewer, 1)
        self.assertIn("ok   hi3d model files: complete", text)

    def test_check_only_notes_a_missing_hi3d_env(self):
        with patch.object(pa, "HI3D_PYTHON", str(self.root / "nope" / "python")):
            _, text = self.check()
        self.assertIn("note  hi3d refinement not set up", text)
        self.assertNotIn("hi3d model files", text)


class Hi3dRunnerTests(unittest.TestCase):
    def test_refined_mesh_goes_back_to_the_coarse_frame(self):
        coarse = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [1.0, 1.0, 5.0]])   # off-centre, not unit sized
        center, radius = hi3d_refine.frame(coarse)
        # what Hi3D returns (sparc3d/sparcubes/postprocess.py) for a mesh shaped like this one
        shifted = coarse - coarse.mean(axis=0)
        hi3d_output = shifted / np.linalg.norm(shifted, axis=1).max()
        self.assertAlmostEqual(float(np.linalg.norm(hi3d_output, axis=1).max()), 1.0)
        np.testing.assert_allclose(hi3d_refine.restore_frame(hi3d_output, center, radius), coarse)
        self.assertAlmostEqual(radius, float(np.linalg.norm(shifted, axis=1).max()))

    def test_bad_or_incomplete_model_paths_stop_before_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            (d / "front.png").write_bytes(b"png")
            (d / "raw.glb").write_bytes(b"glb")
            base = ["--image", str(d / "front.png"), "--coarse", str(d / "raw.glb"), "--output", str(d / "out.glb")]
            with self.assertRaises(SystemExit) as ctx:
                hi3d_refine.main(base + ["--model", str(d / "Hi3Dv1.0"), "--offline"])
            self.assertIn("--offline needs", str(ctx.exception))
            with self.assertRaises(SystemExit) as ctx:
                hi3d_refine.main(base + ["--model", str(d / "missing"), "--dino-model", str(d / "dino"),
                                         "--clip-model", str(d / "clip"), "--offline"])
            self.assertIn("Hi3D weights directory does not exist", str(ctx.exception))
            with self.assertRaises(SystemExit) as ctx:
                hi3d_refine.main(["--image", str(d / "gone.png")] + base[2:])
            self.assertIn("no such file", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
