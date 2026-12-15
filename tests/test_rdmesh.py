"""Exercise R-DMesh argument handling, command construction and output validation."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

try:
    import rdmesh
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Run with Comfy Python for {error.name}") from error


def clip(channel="weights", frames=64):
    import pygltflib as g

    return g.GLTF2(
        meshes=[g.Mesh(primitives=[g.Primitive(targets=[{"POSITION": 0}] * 64)])],
        nodes=[g.Node(mesh=0)],
        animations=[g.Animation(
            channels=[g.AnimationChannel(sampler=0, target=g.AnimationChannelTarget(node=0, path=channel))],
            samplers=[g.AnimationSampler(input=0, output=1)])],
        accessors=[g.Accessor(count=frames), g.Accessor(count=frames * 64)])


class RDMeshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mesh = self.root / "hero.glb"
        self.video = self.root / "walk.mp4"
        self.mesh.write_bytes(b"glb")
        self.video.write_bytes(b"mp4")

    def args(self, *flags):
        return rdmesh.arguments(["hero", str(self.mesh), str(self.video), *flags])

    def test_invalid_arguments(self):
        for flags in (("--num-t", "32"), ("--num-t", "200"), ("--num-hops", "0"),
                      ("--alpha-hops", "2"), ("--num-traj", "4"), ("--guidance", "20"),
                      ("--video-width", "64"), ("--video-width", "250")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.args(*flags)
        with self.assertRaises(SystemExit):
            rdmesh.arguments(["hero", str(self.root / "missing.glb"), str(self.video)])

    def test_command_construction(self):
        repo = self.root / "R-DMesh"
        args = self.args("--num-t", "64", "--num-hops", "5", "--guidance", "2", "--seed", "7")
        cmd = rdmesh.command(args, repo, self.root / "o")
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[2], "test_drive.py")
        for flag in ("--mesh_list", "--video_list", "--data_dir", "--video_data_dir", "--vae_dir",
                     "--rf_model_dir", "--json_dir", "--wan_model_dir", "--video_save_dir",
                     "--num_t", "--num_hops", "--guidance_scale", "--seed", "--export"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--num_t") + 1], "64")
        self.assertEqual(cmd[cmd.index("--num_hops") + 1], "5")
        self.assertEqual(cmd[cmd.index("--data_dir") + 1], str(self.mesh.parent))
        self.assertEqual(cmd[cmd.index("--video_data_dir") + 1], str(self.video.parent))
        self.assertIn(str(repo.parent / "ckpts" / "Wan2.2-TI2V-5B"), cmd)

    def test_reject_short_video(self):
        with mock.patch("cv2.VideoCapture") as capture:
            capture.return_value.grab.side_effect = [True] * 63 + [False]
            with self.assertRaisesRegex(ValueError, "found 63"):
                rdmesh.check_video(self.video, 64)
            capture.return_value.release.assert_called_once()

    def test_static_or_incomplete_output_does_not_replace_existing_animation(self):
        out = self.root / "out"
        out.mkdir()
        target = out / "run_hero_walk.glb"
        target.write_bytes(b"original")
        staged = self.root / "stage"
        staged.mkdir()
        (staged / "hero_walk.fbx").write_bytes(b"fbx")
        with self.assertRaises(RuntimeError):
            rdmesh.collect(staged, "run", out)
        (staged / "hero_walk.glb").write_bytes(b"glb")
        for gltf in (clip("rotation"), clip(frames=63)):
            with mock.patch.object(rdmesh.pygltflib.GLTF2, "load", return_value=gltf):
                with self.assertRaises(ValueError):
                    rdmesh.collect(staged, "run", out)
        self.assertEqual(target.read_bytes(), b"original")
        self.assertFalse((out / "run.report.json").exists())

    def test_multi_object_faces_and_farthest_point_sampling(self):
        import torch
        from rdmesh_fps import sample_farthest_points
        from rdmesh_shim_render import Mesh, get_all_faces

        meshes = [Mesh([[0, 0, 0]] * n, [[0, 1, 2]], self.mesh) for n in (4, 3, 3)]
        self.assertEqual(torch.cat(get_all_faces(meshes)).tolist(), [[0, 1, 2], [4, 5, 6], [7, 8, 9]])
        self.assertEqual(meshes[1].faces.tolist(), [[0, 1, 2]])
        points = torch.tensor([[[0.], [1.], [3.], [10.]]])
        _, indices = sample_farthest_points(points, lengths=[3], K=4)
        self.assertEqual(indices.tolist(), [[0, 2, 1, -1]])

    @unittest.skipUnless(shutil.which(os.environ.get("BLENDER_BIN", "blender")), "needs Blender")
    def test_blender_multipart_fbx_to_glb(self):
        import numpy as np
        import rdmesh_shim_render as reader
        import rdmesh_shim_export as writer

        fbx = self.root / "mixed.fbx"
        subprocess.run([reader.BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python-expr", "import bpy; bpy.ops.mesh.primitive_cone_add(vertices=5, location=(3,0,0)); "
                        f"bpy.ops.export_scene.fbx(filepath={str(fbx)!r}, object_types={{'MESH'}})"],
                       check=True, capture_output=True)
        helper = rdmesh.HERE / "rdmesh_blender.py"
        with mock.patch.object(reader, "HELPER", helper), mock.patch.object(writer, "HELPER", helper):
            objects = reader.import_model(fbx)
            self.assertEqual(sorted(len(o.faces) for o in objects), [8, 12])
            trajs = [o.vertices + np.arange(64)[:, None, None] * [0, 0, 0.01] for o in objects]
            path, = writer.drive_mesh_and_render_with_pkl(objects, trajs, self.root / "anim", "fbx")
        self.assertEqual(Path(path).suffix, ".glb")
        self.assertEqual(rdmesh.check_animation(Path(path)), (1, 128))
        gltf = rdmesh.pygltflib.GLTF2().load(path)
        for sampler in gltf.animations[0].samplers:
            accessor = gltf.accessors[sampler.output]
            view = gltf.bufferViews[accessor.bufferView]
            weights = np.frombuffer(gltf.binary_blob(), dtype="<f4", count=accessor.count,
                                    offset=view.byteOffset + accessor.byteOffset)
            np.testing.assert_allclose(weights.reshape(64, 64), np.eye(64), atol=1e-5)

    def test_collect_renames_validates_and_reports(self):
        out = self.root / "out"
        staged = self.root / "stage"
        staged.mkdir()
        (staged / "hero_walk.glb").write_bytes(b"glb")
        (staged / "hero_walk.abc").write_bytes(b"abc")
        with mock.patch.object(rdmesh.pygltflib.GLTF2, "load", return_value=clip()):
            files, report = rdmesh.collect(staged, "run", out)
        self.assertEqual([Path(f).name for f in files], ["run_hero_walk.glb"])
        self.assertEqual(report["animations"], 1)
        self.assertEqual(set(report["bytes"]), {"glb"})
        import json
        self.assertEqual(json.loads((out / "run.report.json").read_text()), report)
        with self.assertRaises(RuntimeError):
            rdmesh.collect(self.root / "stage" / "none", "empty", out)

    def test_cli_help(self):
        result = subprocess.run([sys.executable, "pa.py", "rdmesh", "--help"],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("R-DMesh", result.stdout)
        self.assertIn("--num-t", result.stdout)


if __name__ == "__main__":
    unittest.main()
