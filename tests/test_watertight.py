"""Test real scene import, validation and GLB export without a GPU build."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    import trimesh
    from watertight import arguments, reconstruct
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Run with Comfy Python for {error.name}") from error


class WatertightTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        folder = self.root / "output/3D"
        folder.mkdir(parents=True)
        self.source = folder / "lamp_worldsculpt.glb"
        self.target = folder / "lamp_watertight.glb"
        self.box = trimesh.creation.box()
        scene = trimesh.Scene()
        for i in range(2):
            part = self.box.copy()
            part.update_faces(np.arange(10))
            scene.add_geometry(part, geom_name=f"part{i}", node_name=f"node{i}",
                               transform=trimesh.transformations.translation_matrix([i * 2, 1, 0]))
        scene.export(self.source)
        self.target.write_bytes(b"previous")

    def test_cli_uses_newest_raw_and_preserves_two_objects(self):
        repo = self.root / "WTiVo"
        repo.mkdir()
        (repo / "inprocess.py").write_text("""
import trimesh
def process_arrays(vertices, faces, **kwargs):
    assert len(faces) == 10 and len(vertices) == 8
    assert kwargs == dict(input_res=256, final_res=256, proxy_points=200000,
                          threads=8, faithc_component_mode="keep_all")
    m = trimesh.creation.box()
    return m.vertices, m.faces, True, 0, 0.5
""")
        original = self.source.read_bytes()
        result = subprocess.run(
            [sys.executable, "pa.py", "watertight", "lamp", "--resolution", "256",
             "--proxy-points", "200000", "--threads", "8"], capture_output=True, text=True,
            env=dict(os.environ, COMFY_PYTHON=sys.executable, COMFY_DIR=str(self.root), PA_WTIVO_ROOT=str(self.root)))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.source.read_bytes(), original)
        output = trimesh.load_scene(self.target, process=False)
        self.assertEqual(set(output.geometry), {"part0", "part1"})
        for i in range(2):
            self.assertTrue(output.geometry[f"part{i}"].is_volume)
            np.testing.assert_allclose(output.graph[f"node{i}"][0][:3, 3], [i * 2, 1, 0])

    def test_reject_failed_audit_or_open_geometry_before_replacing_output(self):
        options = arguments(["lamp"])[2]
        for closed, bad, count in [(False, 0, 12), (True, 1, 12), (True, 0, 10)]:
            def worker(*args, **kwargs):
                return self.box.vertices, self.box.faces[:count], closed, bad, 1.0

            with self.subTest(closed=closed, bad=bad, count=count), self.assertRaisesRegex(ValueError, "audit"):
                reconstruct(self.source, self.target, worker, options)
            self.assertEqual(self.target.read_bytes(), b"previous")

    def test_source_cannot_be_destination(self):
        with self.assertRaisesRegex(ValueError, "different name"):
            reconstruct(self.source, self.source, None, {})

    def test_pixelartistry_presets_and_overrides(self):
        for preset, res, points in [("pixel", 1536, 12_000_000), ("pixel-2k", 2048, 25_000_000)]:
            args = ["lamp", "--preset", preset]
            self.assertEqual(arguments(args)[2], dict(input_res=res, final_res=res, proxy_points=points,
                                                      threads=16, faithc_component_mode="largest"))
            self.assertEqual(arguments(args + ["--components", "keep_all"])[2]["faithc_component_mode"], "keep_all")
