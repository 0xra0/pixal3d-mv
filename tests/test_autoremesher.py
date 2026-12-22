"""Exercise the CLI and both mesh formats without building Qt."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    import trimesh
    from autoremesher import read_result
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Run with Comfy Python for {error.name}") from error


CUBE = """v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""


class AutoRemesherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        binary = self.root / "build/autoremesher"
        binary.parent.mkdir()
        binary.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
def arg(key):
    return sys.argv[sys.argv.index(key) + 1]
assert os.environ['QT_QPA_PLATFORM'] == 'offscreen'
assert arg('--target-quads') == '1500' and arg('--adaptivity') == '0.5'
assert 'v 0.00000000 0.00000000 0.00000000' in Path(arg('--input')).read_text()
print('8350% done. interleaved logging')
Path(arg('--output')).write_text(os.environ['NATIVE_OBJ'])
""")
        binary.chmod(0o755)
        folder = self.root / "output/3D"
        folder.mkdir(parents=True)
        self.base = folder / "sample_autoremesher"
        self.source = folder / "sample_raw.glb"
        box = trimesh.creation.box()
        box.visual.vertex_colors = [255, 0, 0, 255]
        scene = trimesh.Scene()
        scene.add_geometry(box, transform=trimesh.transformations.translation_matrix([.5, .5, .5]))
        scene.export(self.source)

    def run_cli(self, obj, *flags):
        return subprocess.run(
            [sys.executable, "pa.py", "autoremesher", "sample", "--faces", "1500", "--adaptivity", "0.5", *flags],
            env=dict(os.environ, COMFY_DIR=str(self.root), COMFY_PYTHON=sys.executable,
                     PA_AUTOREMESHER_ROOT=str(self.root), NATIVE_OBJ=obj), text=True, capture_output=True)

    def test_transformed_input_deduplicated_obj_and_colored_glb(self):
        original = self.source.read_bytes()
        result = self.run_cli(CUBE + "f 4 3 2 1\n", "--require-watertight")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("8350%", result.stdout)
        self.assertEqual(self.source.read_bytes(), original)
        obj = self.base.with_suffix(".obj").read_text()
        self.assertEqual(obj.count("\nf "), 6)
        report = json.loads(self.base.with_suffix(".report.json").read_text())
        self.assertEqual(report["quads"], 6)
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertAlmostEqual(report["surface_area_ratio"], 1)
        mesh = trimesh.load_mesh(self.base.with_suffix(".glb"), process=False)
        self.assertTrue(mesh.is_volume)
        self.assertEqual(len(mesh.faces), 12)
        self.assertTrue(np.all(mesh.visual.vertex_colors == [255, 0, 0, 255]))

    def test_open_output_strict_mode_keeps_previous_assets(self):
        opened = CUBE.rsplit("f ", 1)[0]
        result = self.run_cli(opened)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4 boundary", result.stdout)
        for ext in (".obj", ".glb", ".report.json"):
            self.base.with_suffix(ext).write_bytes(b"previous")
        strict = self.run_cli(opened, "--require-watertight")
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn("Rejected output", strict.stderr)
        for ext in (".obj", ".glb", ".report.json"):
            self.assertEqual(self.base.with_suffix(ext).read_bytes(), b"previous")

    def test_glb_diagonal_avoids_existing_edge(self):
        path = self.root / "native.obj"
        path.write_text(CUBE.split("f ")[0] + "f 1 2 3 4\nf 1 3 5\n")
        mesh, report = read_result(path)
        self.assertEqual(report["glb_triangles"], 3)
        self.assertEqual(np.bincount(mesh.edges_unique_inverse).max(), 2)

    def test_malformed_output_and_invalid_options(self):
        path = self.root / "bad.obj"
        for content in ("", CUBE + "f 3 3 4\n", CUBE + "f 3 5 9\n"):
            path.write_text(content)
            with self.assertRaises(ValueError):
                read_result(path)
        result = self.run_cli(CUBE, "--anisotropy", "nan")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--anisotropy must be", result.stderr)
