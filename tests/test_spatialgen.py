"""CPU tests for SpatialGen without weights or a GPU."""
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
import spatialgen as sg  # noqa: E402


class SpatialGenTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'run'
        self.argv = ['room', '--scene', 'scene_00000']

    def make_room(self, work):
        room = work / 'out/room/room_i2s/val/scene_00000'
        room.mkdir(parents=True, exist_ok=True)
        (room / 'inference_results.npz').write_bytes(b'')
        (room / 'pred_tar_rgbs.png').write_bytes(b'')
        trimesh.PointCloud(np.random.default_rng(0).normal(size=(32, 3))).export(
            room / 'pred_total_rgb.ply')
        return room

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'spatialgen', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py spatialgen', res.stdout)
        self.assertIn('--mode', res.stdout)
        self.assertIn('--views', res.stdout)

    def test_options(self):
        a = sg.arguments(self.argv)
        self.assertEqual((a.scene, a.mode, a.seed, a.steps, a.views, a.guidance),
                         ('scene_00000', 'i2s', 2025, 20, 16, 3.5))
        a = sg.arguments(self.argv + ['--mode', 't2s', '--prompt', 'a library',
                                      '--seed', '7', '--steps', '4', '--views', '8',
                                      '--guidance', '2.0', '--scene-dir', str(self.root)])
        self.assertEqual((a.mode, a.prompt, a.seed, a.steps, a.views, a.guidance),
                         ('t2s', 'a library', 7, 4, 8, 2.0))
        self.assertEqual(sg.scene_dir(a), self.root)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [['room', '--mode', 't2s'], self.argv + ['--steps', '0'],
                         self.argv + ['--views', '0'], self.argv + ['--guidance', '0']]:
                with self.subTest(argv), self.assertRaises(SystemExit):
                    sg.arguments(argv)

    def test_command(self):
        work = self.root / 'work'
        a = sg.arguments(self.argv)
        cmd = sg.command(a, work)
        self.assertIn('src/inference_sd.py', cmd)
        self.assertNotIn('--use_controlnet', cmd)
        self.assertIn('opt.test_data_dir=' + str(sg.DATA), cmd)
        self.assertIn('opt.test_split_file=' + str(work / 'split.txt'), cmd)
        self.assertIn('opt.num_views=16', cmd)
        a = sg.arguments(self.argv + ['--mode', 't2s', '--prompt', 'a library'])
        cmd = sg.command(a, work)
        self.assertIn('--use_controlnet', cmd)
        self.assertIn('a library', cmd)
        self.assertIn(f'opt.pretrained_model_name_or_path={sg.CKPTS}', cmd)

    def test_check_install(self):
        with mock.patch.object(sg, 'ROOT', self.root), mock.patch.object(sg, 'REPO', self.root), \
                mock.patch.object(sg, 'CKPTS', self.root), mock.patch.object(sg, 'DATA', self.root):
            with self.assertRaisesRegex(RuntimeError, 'setup_spatialgen'):
                sg.check_install()
        python = self.root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        for rel in ('src/inference_sd.py', 'configs/test_spatialgen_sd21.yaml',
                    'unet/diffusion_pytorch_model.safetensors',
                    'scm_vae/diffusion_pytorch_model.safetensors',
                    'scene_00000/cameras.json'):
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with mock.patch.object(sg, 'ROOT', self.root), mock.patch.object(sg, 'REPO', self.root), \
                mock.patch.object(sg, 'CKPTS', self.root), mock.patch.object(sg, 'DATA', self.root):
            self.assertEqual(sg.check_install(), python)

    def test_collect(self):
        work = self.root / 'work'
        with self.assertRaisesRegex(RuntimeError, 'no room outputs'):
            sg.collect(work)
        self.make_room(work)
        rooms, clouds = sg.collect(work)
        self.assertEqual(len(rooms), 1)
        self.assertEqual(len(clouds), 1)
        self.assertEqual(clouds[0][1], 32)
        for cloud in (work / 'out').rglob('*.ply'):
            cloud.write_bytes(b'')
        with self.assertRaisesRegex(RuntimeError, 'no point clouds|invalid generated point cloud'):
            sg.collect(work)

    def test_run_publishes_atomically_and_refuses_overwrite(self):
        def fake_generate(args, work, python=None):
            self.make_room(work)

        patches = [mock.patch.object(sg, 'ROOT', self.root),
                   mock.patch.object(sg, 'REPO', self.root),
                   mock.patch.object(sg, 'CKPTS', self.root),
                   mock.patch.object(sg, 'DATA', self.root),
                   mock.patch.object(sg, 'check_install', return_value=Path(sys.executable)),
                   mock.patch.object(sg, 'generate', side_effect=fake_generate)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            sg.run(sg.arguments(self.argv), self.output)
        self.assertTrue((self.output / 'run.json').is_file())
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual((report['name'], report['mode'], report['seed']), ('room', 'i2s', 2025))
        self.assertEqual(report['clouds'][0]['points'], 32)
        with contextlib.ExitStack() as stack:
            for patch in patches[:-1]:
                stack.enter_context(patch)
            with self.assertRaisesRegex(RuntimeError, 'overwrite'):
                sg.run(sg.arguments(self.argv), self.output)


if __name__ == '__main__':
    unittest.main()
