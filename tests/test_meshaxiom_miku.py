"""Offline image-to-PBR integration using stand-ins for the two GPU processes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pa

try:
    import trimesh
except ModuleNotFoundError:
    trimesh = None


@unittest.skipUnless(trimesh, "run in Comfy Python for trimesh")
class MeshAxiomMikuTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for filename in ("pa.py", "meshaxiom_miku.py"):
            shutil.copy(Path(pa.HERE) / filename, self.root)
        self.env = dict(os.environ, COMFY_DIR=str(self.root), COMFY_PYTHON=sys.executable,
                        PA_MESHAXIOM_ROOT=str(self.root), PA_MIKU_REPO=str(self.root),
                        PYTHONPATH=pa.HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.image = self.root / "reference view.png"
        self.image.touch()
        self.source = self.root / "original.glb"
        box = trimesh.creation.box(extents=[1, 2, 3])
        box.faces = list(box.faces) + [[0, 0, 1]]
        box.export(self.source)
        self.raw = self.root / "output/3D/test_meshaxiom.glb"
        self.baked = self.root / "output/3D/test_meshaxiom_miku.glb"
        cli = self.root / "MeshAxiom/src/meshaxiom/cli.py"
        cli.parent.mkdir(parents=True)
        cli.write_text("""
from pathlib import Path
import sys, shutil
args = dict(zip(sys.argv[2::2], sys.argv[3::2], strict=True))
assert args["--seed"] == "42" and args["--face-budget"] == "850"
assert Path(args["--image"]).name == "reference view.png"
shutil.copy("original.glb", Path(args["--output"]) / "mesh.glb")
""")
        for filename in ("MeshAxiom-Base/config-sequential.json", "miku/vae_utils.py",
                         "checkpoints/albedo/pytorch_lora_weights.safetensors",
                         "checkpoints/pbr/pytorch_lora_weights.safetensors", "checkpoints/pbr/dino_linear.pt",
                         "checkpoints/dinov2/dinov2_vitl14_reg4_pretrain.pth",
                         "checkpoints/flux2-klein-base-9b/model_index.json"):
            path = self.root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.runner = self.root / "infer_miku.py"
        self.runner.write_text("""
from pathlib import Path
import json, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
Path("args.json").write_text(json.dumps(args))
out = Path(args["--output"])
out.with_suffix(".glb").write_bytes(b"baked")
for suffix in ("", "_roughness", "_metallic"):
    out.with_name(out.stem + suffix + ".png").write_bytes(b"atlas")
""")

    def invoke(self, *args, miku=True):
        flags = ["--miku"] if miku else []
        return subprocess.run([sys.executable, "pa.py", "meshaxiom", "test", self.image, *flags, *args],
                              cwd=self.root, capture_output=True, text=True, env=self.env)

    def test_material_options_require_miku(self):
        result = self.invoke("--miku-steps", "4", miku=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MIKU options require --miku", result.stderr)

    def test_reuse_rejects_geometry_options(self):
        result = self.invoke("--reuse-mesh", self.source, "--seed", "42")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--reuse-mesh cannot be combined", result.stderr)
        self.assertFalse((self.root / "args.json").exists())

    def test_missing_weights_fail_before_geometry(self):
        (self.root / "checkpoints/pbr/dino_linear.pt").unlink()
        result = self.invoke("--seed", "42", "--face-budget", "850")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing MIKU weights: pbr/dino_linear.pt", result.stderr)
        self.assertFalse(self.raw.exists())

    def test_folded_faces_keep_separate_normals_after_glb_reload(self):
        import numpy as np
        from meshaxiom_miku import prepare_mesh

        # These triangles fold back over their common edge, cancelling the
        # angle-weighted normal at the origin even though both have area.
        folded = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 0]],
                                 faces=[[0, 1, 2], [1, 0, 3]], process=False)
        folded.export(self.source)
        path = self.root / "aligned.glb"
        prepare_mesh(self.source, path, "+z")
        mesh = trimesh.load(path, force="mesh")
        self.assertEqual(len(mesh.faces), 2)
        self.assertAlmostEqual(mesh.area, folded.area)
        np.testing.assert_allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1)
        corners = mesh.faces[np.where((mesh.triangles == 0).all(axis=2))]
        np.testing.assert_allclose(mesh.vertex_normals[corners], mesh.face_normals)

    def test_image_to_pbr(self):
        result = self.invoke("--seed", "42", "--face-budget", "850", "--miku-seed=7",
                             "--miku-steps", "4", "--pbr-steps", "8", "--texture-size=2048")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.raw.read_bytes(), self.source.read_bytes())
        args = json.loads((self.root / "args.json").read_text())
        self.assertEqual(args["--image"], str(self.image))
        self.assertEqual([args[k] for k in ("--seed", "--steps", "--pbr-steps", "--texture-size")], ["7", "4", "8", "2048"])
        aligned = trimesh.load(args["--mesh"], force="mesh", process=False)
        self.assertEqual(len(aligned.faces), 12)
        self.assertEqual(aligned.extents.tolist(), [3, 2, 1])
        self.assertEqual(self.baked.read_bytes(), b"baked")
        for kind in ("albedo", "metallic", "roughness"):
            self.assertEqual((Path(args["--output"]).parent / f"test_{kind}.png").read_bytes(), b"atlas")

    def test_reuse_skips_geometry_and_missing_export_keeps_previous_bake(self):
        result = self.invoke("--reuse-mesh", self.source, "--front-axis=+z")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.raw.exists())
        args = json.loads((self.root / "args.json").read_text())
        self.assertEqual(trimesh.load(args["--mesh"], force="mesh").extents.tolist(), [1, 2, 3])
        self.runner.write_text("# completed without exporting anything")
        result = self.invoke("--reuse-mesh", self.source)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.baked.read_bytes(), b"baked")
