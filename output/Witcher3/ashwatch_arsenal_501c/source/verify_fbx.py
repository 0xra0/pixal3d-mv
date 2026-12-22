"""Reopen exported equipment and test skin deformation on each armor LOD."""
import json
import math
from pathlib import Path
import sys
import bpy
import numpy as np

root = Path(sys.argv[sys.argv.index("--") + 1])
expected = json.loads((root / "build-logs/geometry.json").read_text())
report = {}


def vertices(obj, evaluated=False):
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data if evaluated else obj.data
    coords = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", coords)
    return coords.reshape(-1, 3)


for file in sorted(root.glob("ashwatch_*/*.fbx")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(file))
    obj, = (obj for obj in bpy.context.scene.objects if obj.type == "MESH")
    obj.data.calc_loop_triangles()
    count = len(obj.data.loop_triangles)
    assert count == expected[file.stem]["triangles"]
    points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    dims = points.max(axis=0) - points.min(axis=0)
    np.testing.assert_allclose(dims, expected[file.stem]["bounds_m"], atol=1e-4, rtol=0)
    counts = {"triangles": count, "bounds_m": dims.round(4).tolist()}
    if file.stem.startswith("ashwatch_cuirass"):
        arm = obj.find_armature()
        assert arm is not None
        original = vertices(obj, True)
        np.testing.assert_allclose(original, vertices(obj), atol=1e-5, rtol=0)
        for side, sign in [("l",-1),("r",1)]:
            bone = arm.pose.bones[f"{side}_bicep"]
            bone.rotation_mode = "XYZ"
            bone.rotation_euler.y = math.radians(25)
            bpy.context.view_layer.update()
            displacement = np.linalg.norm(vertices(obj, True)-original,axis=1)
            moved = displacement > .0001
            assert moved.any() and np.all(points[moved,0]*sign>0)
            assert np.max(displacement) < .1
            counts[f"{side}_arm_25deg"] = {"moved_vertices":int(moved.sum()),
                                          "max_displacement_m":float(displacement.max())}
            bone.rotation_euler.y = 0
            bpy.context.view_layer.update()
    else:
        assert obj.find_armature() is None
        assert np.linalg.norm(obj.matrix_world.translation) < 1e-5
    report[file.stem] = counts
assert len(report) == 4
(root / "build-logs/fbx-roundtrip.json").write_text(json.dumps(report,indent=2)+"\n")
print(f"Verified {len(report)} FBX exports")
