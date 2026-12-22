"""Exercise actual Blender bone keys, mesh deformation and export without model weights."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from flooddiffusion2 import write_bvh

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get("BLENDER_BIN", "blender")


@unittest.skipUnless(shutil.which(BLENDER), "Blender required")
class RetargetTests(unittest.TestCase):
    def test_arm_animation_survives_both_exports(self):
        parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
        rest = np.array([
            [0, 1, 0], [.1, 1, 0], [-.1, 1, 0], [0, 1.1, 0],
            [.1, .6, 0], [-.1, .6, 0], [0, 1.2, 0], [.1, .15, 0], [-.1, .15, 0],
            [0, 1.3, 0], [.1, .05, .12], [-.1, .05, .12], [0, 1.5, 0],
            [.08, 1.4, 0], [-.08, 1.4, 0], [0, 1.6, .05], [.2, 1.4, 0],
            [-.2, 1.4, 0], [.5, 1.4, 0], [-.5, 1.4, 0], [.8, 1.4, 0], [-.8, 1.4, 0],
        ])
        rotations = np.tile(np.eye(3), (3, 22, 1, 1))
        rotations[1, 16] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            motion = tmp / "raise arm.bvh"
            write_bvh(motion, parents, rest, rotations, np.tile(rest[0], (3, 1)))
            rig = tmp / "robot.glb"

            def run(*cmd):
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                        env=dict(os.environ, COMFY_DIR=directory))
                self.assertEqual(result.returncode, 0, result.stdout[-1200:] + result.stderr.split("Error: script failed")[0][-1500:])

            blender = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr"]
            run(*blender, MAKE_RIG, "--", str(motion), str(rig))
            run(sys.executable, "pa.py", "retarget", "test", str(rig), str(motion))
            clip, = (tmp / "output/Retarget/test").glob("*/test.blend")
            run(*blender, VERIFY, "--", str(clip), str(clip.with_suffix(".glb")))


MAKE_RIG = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(filepath=sys.argv[-2], global_scale=.01, axis_forward='-Z', axis_up='Y')
rig = bpy.context.object
rig.animation_data_clear()
hand = rig.matrix_world @ rig.data.bones['LeftHand'].head_local
bpy.ops.mesh.primitive_cube_add(size=.1, location=hand)
mesh = bpy.context.object
bpy.ops.object.transform_apply(location=True)
mesh.parent = rig
mesh.modifiers.new('Skin', 'ARMATURE').object = rig
mesh.vertex_groups.new(name='LeftHand').add(list(range(8)), 1., 'REPLACE')
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_animations=False)
"""

VERIFY = """
import bpy, sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[-2])
for start in [1, 0]:
    if not start:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 20
        bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
    s = bpy.context.scene
    if start:
        assert (s.frame_start, s.frame_end, s.render.fps) == (1, 3, 20)
    rig, = [o for o in s.objects if o.type == 'ARMATURE']
    mesh, = [o for o in s.objects if o.type == 'MESH' and o.find_armature() == rig]
    heights = []
    for frame in range(start, start + 3):
        s.frame_set(frame)
        obj = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        heights.append(max((obj.matrix_world @ v.co).z for v in obj.data.vertices))
    assert heights[1] > heights[0] + .5 and abs(heights[0] - heights[2]) < .001, heights
"""
