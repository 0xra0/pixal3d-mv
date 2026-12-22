"""CPU tests for GarmentParticles without weights or a GPU."""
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
import garmentparticles as gp  # noqa: E402


class GarmentParticlesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'run'
        self.argv = ['coat', '--samples', '1']
        self.points = np.random.default_rng(0).normal(size=(32, 3))

    def make_sample(self, work):
        sample = work / 'hydra/samples_0000000/rank_000'
        sample.mkdir(parents=True)
        trimesh.PointCloud(self.points).export(sample / 'pcd_00000.ply')
        (sample / 'caption_00000.txt').write_text('a coat')
        (sample / 'panel_data_00000_00000.npz').write_bytes(b'')
        return sample

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'garmentparticles', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py garmentparticles', res.stdout)
        self.assertIn('--samples', res.stdout)
        self.assertIn('--mode', res.stdout)

    def test_options(self):
        a = gp.arguments(self.argv)
        self.assertEqual((a.mode, a.samples, a.steps), ('text', 1, 100))
        a = gp.arguments(self.argv + ['--text', 'a coat', '--mode', 'uncond',
                                      '--steps', '20', '--gcd-dir', str(self.root),
                                      '--naive-attn', '--tokens', '512', '--backend', 'flash-attn',
                                      '--dtype', 'bf16'])
        self.assertEqual((a.text, a.mode, a.steps), ('a coat', 'uncond', 20))
        self.assertEqual(a.gcd_dir, self.root)
        self.assertTrue(a.naive_attn)
        self.assertEqual((a.tokens, a.backend, a.dtype), (512, 'flash-attn', 'bf16'))
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [['coat', '--samples', '0'], ['coat', '--steps', '0'],
                         ['coat', '--mode', 'image'],
                         ['coat', '--gcd-dir', str(self.root / 'missing')]]:
                with self.subTest(argv), self.assertRaises(SystemExit):
                    gp.arguments(argv)

    def test_check_install(self):
        with mock.patch.object(gp, 'ROOT', self.root), \
                mock.patch.object(gp, 'SOURCE', self.root / 'GarmentParticles/src'), \
                mock.patch.object(gp, 'DATA', self.root / 'data'):
            with self.assertRaisesRegex(RuntimeError, 'setup_garmentparticles'):
                gp.check_install()
        python = self.root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        required = [Path('GarmentParticles/src/inference/infer_twostage.py'),
                    Path('GarmentParticles/src/checkpoints/pgf_text/.metadata'),
                    Path('GarmentParticles/src/checkpoints/edge/.metadata'),
                    Path('data/short_captions_v2.json'), Path('data/panel_edge_vecs'),
                    Path('GarmentParticles/src/assets/gp_local_split.txt')]
        for rel in required:
            path = self.root / rel
            if rel.name == 'panel_edge_vecs':
                path.mkdir(parents=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        with mock.patch.object(gp, 'ROOT', self.root), \
                mock.patch.object(gp, 'SOURCE', self.root / 'GarmentParticles/src'), \
                mock.patch.object(gp, 'DATA', self.root / 'data'):
            self.assertEqual(gp.check_install(), python)

    def test_collect(self):
        work = self.root / 'work'
        with self.assertRaisesRegex(RuntimeError, 'no samples'):
            gp.collect(work)
        sample = self.make_sample(work)
        source, files, clouds = gp.collect(work)
        self.assertEqual(source, sample)
        self.assertEqual(len(clouds), 1)
        self.assertIn('caption_00000.txt', [p.name for p in files])

    def test_run_publishes_atomically_and_refuses_overwrite(self):
        def fake_generate(args, work):
            self.make_sample(work)

        patches = [mock.patch.object(gp, 'ROOT', self.root),
                   mock.patch.object(gp, 'REPO', self.root),
                   mock.patch.object(gp, 'DATA', self.root),
                   mock.patch.object(gp, 'SOURCE', self.root),
                   mock.patch.object(gp, 'check_install', return_value=Path(sys.executable)),
                   mock.patch.object(gp, 'generate', side_effect=fake_generate)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            gp.run(gp.arguments(self.argv + ['--text', 'a coat']), self.output)
        self.assertTrue((self.output / 'pcd_00000.ply').is_file())
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual(report['text'], 'a coat')
        self.assertEqual(report['samples'], 1)
        self.assertEqual(report['particle_counts'], [len(self.points)])
        np.testing.assert_allclose(
            np.asarray(trimesh.load(self.output / 'pcd_00000.ply', process=False).vertices),
            self.points, atol=1e-5)
        with contextlib.ExitStack() as stack:
            for patch in patches[:-1]:
                stack.enter_context(patch)
            with self.assertRaisesRegex(RuntimeError, 'overwrite'):
                gp.run(gp.arguments(self.argv), self.output)


if __name__ == '__main__':
    unittest.main()
