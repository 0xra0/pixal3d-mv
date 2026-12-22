"""Exercise the CLI without model downloads or a GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import worldsculpt


class WorldSculptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "WorldSculpt"
        self.repo.mkdir()
        self.scene = self.root / "test scene"
        (self.scene / "masks").mkdir(parents=True)
        (self.scene / "frame.png").touch()
        data = {"frames": [{"file_path": "frame.png"}], "instances": [
            {"pass_index": i, "aabb_world": [[0, 0, 0], [1, 1, 1]]} for i in [1, 2]]}
        (self.scene / "transforms.json").write_text(json.dumps(data))
        self.output = self.root / "output/3D/room_worldsculpt.glb"
        self.stage("prepare_crops_scene", """
assert flag('--scene_dir') == str(root / 'test scene')
assert '--mask_fit_scale' in sys.argv
for name in flag('--instances').split(',') if '--instances' in sys.argv else ['obj01', 'obj02']:
    path = case / '_crops' / name
    path.mkdir(parents=True)
    (path / 'transforms.json').write_text('{"frames":[{}]}')
""")

    def stage(self, script, body):
        (self.repo / f"{script}.py").write_text("""
from pathlib import Path
import sys, os
root = Path(os.environ['COMFY_DIR'])
def flag(s):
    return sys.argv[sys.argv.index(s) + 1]
case = Path(flag('--case_root'))
assert case.is_relative_to(root/'output'/'WorldSculpt'/'room')
""" + body)

    def weights(self):
        folder = self.repo / "pretrained"
        for stage in worldsculpt.STAGES.values():
            (folder / stage / "ckpts").mkdir(parents=True)
            (folder / stage / "config.json").write_text("{}")
            for kind in ("denoiser", "mv_aggregator"):
                (folder / stage / "ckpts" / f"{kind}_step0015000.pt").write_bytes(b"weights")
        base = folder / "Pixal3D"
        (base / "ckpts").mkdir(parents=True)
        (base / "pipeline.json").write_text("{}")
        for model in worldsculpt.BASE_MODELS:
            for ext in ("safetensors", "json"):
                (base / "ckpts" / f"{model}.{ext}").write_bytes(b"weights")

    def invoke(self, *args):
        env = dict(os.environ, PA_WORLDSCULPT_ROOT=str(self.root), COMFY_DIR=str(self.root),
                   COMFY_PYTHON=sys.executable)
        return subprocess.run([sys.executable, str(Path(worldsculpt.__file__).with_name("pa.py")),
                               "worldsculpt", "room", self.scene, *args], env=env, cwd=self.root,
                              capture_output=True, text=True)

    def test_prepare_without_checkpoints(self):
        result = self.invoke("--instances", "obj02", "--prepare-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Prepared crops for 1 object", result.stdout)
        self.assertFalse(self.output.exists())
        self.assertTrue((self.scene / "frame.png").exists())

    def test_reject_unknown_or_missing_input_before_crop(self):
        for args, error in [(("--instances", "obj03"), "unknown"), (("--max-views", "0"), "positive"),
                            ((), "pipeline.json")]:
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
        self.assertFalse((self.root / "output").exists())

    def test_publish_only_complete_scene(self):
        self.weights()
        self.stage("reconstruct_batch", """
assert flag('--instances') == 'obj01,obj02'
assert flag('--ss_step') == flag('--shape_step') == '15000'
assert flag('--max_views') == '3' and flag('--seed') == '7'
assert flag('--sampler') == 'official'
assert os.environ['ATTN_BACKEND'] == os.environ['SPARSE_ATTN_BACKEND'] == 'flash_attn'
assert all(f in sys.argv for f in ['--no_tex','--low_vram','--no_glb'])
for name in flag('--instances').split(','):
    path = case / '_recon' / name
    path.mkdir(parents=True)
    (path / 'mesh.pt').write_bytes(b'mesh')
""")
        self.stage("compose_scene", """
assert flag('--glb_decimation') == '9000' and '--normal' in sys.argv
assert flag('--instances') == 'obj01,obj02'
folder = Path(flag('--output_dir'))
folder.mkdir()
(folder / 'scene.glb').write_bytes(b'baked')
""")
        result = self.invoke("--face-budget", "9000", "--max-views", "3", "--seed", "7")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_bytes(), b"baked")

        # Upstream can return success even with an object missing.
        self.stage("reconstruct_batch", """
path = case / '_recon/obj01'
path.mkdir(parents=True)
(path / 'mesh.pt').write_bytes(b'mesh')
""")
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed to reconstruct ['obj02']", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"baked")
