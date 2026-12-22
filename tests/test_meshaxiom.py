"""Exercise the real pa.py CLI with an offline stand-in for MeshAxiom's GPU process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pa


class MeshAxiomTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "front view.png"
        self.image.touch()
        self.out = self.root / "output" / "3D" / "lamp_meshaxiom.glb"
        self.runs = self.root / "output" / "MeshAxiom" / "lamp"
        self.config = self.root / "MeshAxiom-Base" / "config-sequential.json"
        self.config.parent.mkdir()
        self.config.touch()
        cli = self.root / "MeshAxiom" / "src" / "meshaxiom" / "cli.py"
        cli.parent.mkdir(parents=True)
        (cli.parent / "__init__.py").touch()
        cli.write_text("""
import json, sys
from pathlib import Path
assert sys.argv[1] == "generate"
args = dict(zip(sys.argv[2::2], sys.argv[3::2], strict=True))
out = Path(args.pop("--output"))
assert not any(out.iterdir())
(out / "request.json").write_text(json.dumps(args))
if args["--seed"] != "2":
    (out / "mesh.glb").write_bytes(b"glTF" + args["--seed"].encode())
if args["--seed"] == "1":
    sys.exit(1)
""")

    def invoke(self, *args):
        env = dict(os.environ, PA_MESHAXIOM_ROOT=str(self.root), COMFY_DIR=str(self.root), COMFY_PYTHON=sys.executable)
        return subprocess.run([sys.executable, pa.__file__, "meshaxiom", "lamp", *args],
                              capture_output=True, text=True, env=env)

    def test_generate_and_repeat(self):
        for _ in range(2):
            result = self.invoke(self.image, "--face-budget=2500", "--seed", "0", "--background", "alpha")
            self.assertEqual(result.returncode, 0, result.stderr)
        runs = list(self.runs.iterdir())
        self.assertEqual(len(runs), 2)
        for run in runs:
            self.assertEqual(json.loads((run / "request.json").read_text()), {
                "--image": str(self.image), "--config": str(self.config), "--face-budget": "2500",
                "--seed": "0", "--background": "alpha",
            })
            self.assertEqual((run / "mesh.glb").read_bytes(), b"glTF0")
        self.assertEqual(self.out.read_bytes(), b"glTF0")
        with patch.object(pa, "COMFY", str(self.root)):
            self.assertEqual(pa.newest_mesh("lamp"), str(self.out))

    def test_failed_and_missing_exports_keep_previous_mesh(self):
        result = self.invoke(self.image)
        self.assertEqual(result.returncode, 0, result.stderr)
        for seed in ("1", "2"):
            result = self.invoke(self.image, "--seed", seed)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MeshAxiom failed", result.stderr)
            self.assertEqual(self.out.read_bytes(), b"glTF2026082301")

    def test_invalid_inputs_do_not_launch(self):
        for flags, message in [
            (["missing.png"], "no such image"),
            ([self.image, "--seed=-1"], "--seed"),
            ([self.image, "--face-budget", "99"], "--face-budget"),
            ([self.image, "--face-budget", "30001"], "--face-budget"),
            ([self.image, "--background=invalid"], "--background"),
        ]:
            result = self.invoke(*flags)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)
        self.config.unlink()
        result = self.invoke(self.image)
        self.assertIn("setup_meshaxiom.sh", result.stderr)
        self.assertFalse(self.runs.exists())
