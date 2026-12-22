"""CPU tests for Hunyuan3D-Part without weights or a GPU."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hunyuanpart as hp  # noqa: E402


class HunyuanPartTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'boxes.glb'
        self.output = self.root / 'run'
        mesh = trimesh.util.concatenate([trimesh.creation.box().apply_translation([x, 0, 0])
                                         for x in (-2., 2.)])
        mesh.export(self.source)
        self.argv = ['test', str(self.source)]
        self.labels = np.repeat([7, 19], 12)

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'hunyuanpart', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py hunyuanpart', res.stdout)
        self.assertIn('--prompt-bs', res.stdout)
        self.assertIn('--xpart', res.stdout)

    def test_options(self):
        a = hp.arguments(self.argv)
        self.assertEqual((a.points, a.prompts, a.prompt_bs), (50000, 128, 4))
        self.assertFalse(a.xpart)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--points', '5'], ['--prompt-bs', '0'], ['--prompts', '-1'],
                          ['--steps', '2'], ['--xpart', '--resolution', '128'], ['--seed', '-2']]:
                with self.subTest(flags), self.assertRaises(SystemExit):
                    hp.arguments(self.argv + flags)

    def test_sampling_reaches_mesh_sam(self):
        import torch

        a = hp.arguments(self.argv + ['--point_num', '21000', '--prompt_num', '49', '--prompt_bs', '3',
                                      '--seed', '14', '--no-postprocess'])
        upstream = mock.Mock()
        upstream.mesh_sam.return_value = (None, self.labels, None)
        upstream.P3SAM.return_value = torch.nn.Identity()
        with mock.patch.dict(sys.modules, {'auto_mask': upstream}), \
                mock.patch('safetensors.torch.load_file', return_value={}):
            actual = hp.segment('mesh', a)
        np.testing.assert_array_equal(actual, self.labels)
        upstream.set_seed.assert_called_once_with(14)
        opts = upstream.mesh_sam.call_args.kwargs
        self.assertEqual((opts['point_num'], opts['prompt_num'], opts['prompt_bs']), (21000, 49, 3))
        self.assertFalse(opts['post_process'])
        self.assertFalse(opts['clean_mesh_flag'])

    def test_segments_are_separate_and_exploded_copy_moves(self):
        with mock.patch.object(hp, 'segment', return_value=self.labels):
            hp.run(hp.arguments(self.argv), self.output)
        scene = trimesh.load(self.output / 'segments.glb', force='scene', process=False)
        self.assertEqual(set(scene.geometry), {'part_000', 'part_001'})
        self.assertEqual(sum(len(g.faces) for g in scene.geometry.values()), 24)
        np.testing.assert_allclose(scene.bounds, [[-2.5, -.5, -.5], [2.5, .5, .5]])
        exploded = trimesh.load(self.output / 'segments_exploded.glb', force='scene', process=False)
        self.assertGreater(exploded.extents[0], scene.extents[0])
        np.testing.assert_array_equal(np.load(self.output / 'face_labels.npy'), self.labels)
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual([part['label'] for part in report['parts']], [7, 19])
        self.assertEqual(report['unassigned_faces'], 0)
        source = trimesh.load(self.source, force='mesh', process=False)
        for part in report['parts']:
            expected = source.triangles[self.labels == part['label']]
            np.testing.assert_allclose(scene.geometry[part['name']].triangles, expected)
        with self.assertRaisesRegex(RuntimeError, 'overwrite'):
            hp.run(hp.arguments(self.argv), self.output)

    def test_xpart_boxes_and_unassigned(self):
        self.labels[0] = -2
        a = hp.arguments(self.argv + ['--xpart', '--steps', '9'])
        result = [trimesh.creation.box(), trimesh.creation.icosphere()]
        with mock.patch.object(hp, 'segment', return_value=self.labels), \
                mock.patch.object(hp, 'reconstruct', return_value=result) as generate:
            hp.run(a, self.output)
        self.assertEqual((a.steps, a.resolution), (9, 256))
        boxes = generate.call_args.args[1]
        self.assertEqual(boxes.shape, (2, 2, 3))
        np.testing.assert_allclose(boxes[:, :, 0], [[-2.5, -1.5], [1.5, 2.5]])
        self.assertEqual(len(trimesh.load_scene(self.output / 'xpart.glb').geometry), 2)
        scene = trimesh.load_scene(self.output / 'segments.glb')
        self.assertEqual(len(scene.geometry['unassigned'].faces), 1)

    def test_failed_or_empty_prediction_is_not_published(self):
        for labels in (self.labels[:-1], np.full(24, -1)):
            with mock.patch.object(hp, 'segment', return_value=labels), self.assertRaises(ValueError):
                hp.run(hp.arguments(self.argv), self.output)
        with mock.patch.object(hp, 'segment', return_value=self.labels), \
                mock.patch.object(hp, 'reconstruct', side_effect=RuntimeError('failed')), \
                self.assertRaisesRegex(RuntimeError, 'failed'):
            hp.run(hp.arguments(self.argv + ['--xpart']), self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_checkpoint_selection(self):
        for f in ('.venv/bin/python', 'Hunyuan3D-Part/P3-SAM/demo/auto_mask.py', 'weights/p3sam/p3sam.safetensors'):
            path = self.root / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(hp.check_install(self.root, False), self.root / '.venv/bin/python')
        with self.assertRaisesRegex(RuntimeError, '--xpart'):
            hp.check_install(self.root, True)

    def test_xpart_rejects_samples_on_the_wrong_side_of_a_boundary(self):
        from hunyuanpart_compat import sample_in_box

        # A stem triangle touching a base has a corner far above the base.
        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 4, 0]],
                               faces=[[0, 1, 2], [0, 1, 3]], process=False)
        box = [[0, 0, 0], [1, .1, 1]]
        raw, _ = trimesh.sample.sample_surface(mesh, 512, seed=42)
        self.assertGreater(raw[:, 1].max(), 3.)
        points, faces = sample_in_box(mesh, box, 512, 42)
        self.assertEqual(points.shape, (512, 3))
        self.assertLessEqual(points[:, 1].max(), .1)
        np.testing.assert_array_equal(faces == 0, points[:, 1] == 0)

    def test_batched_fps(self):
        import torch
        from hunyuanpart_compat import fps
        try:
            import fpsample  # noqa: F401
        except ImportError:
            self.skipTest('requires Hunyuan3D-Part venv')
        points = torch.arange(16).float().reshape(-1, 1).expand(-1, 3)
        idx = fps(points, torch.arange(2).repeat_interleave(8), 0.25, False)
        self.assertEqual(idx.tolist(), [0, 7, 8, 15])
