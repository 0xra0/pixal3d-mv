"""CPU tests for MeshAnythingV2 without weights or a GPU."""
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
import meshanythingv2 as ma2  # noqa: E402


class MeshAnythingV2Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'dense.glb'
        self.output = self.root / 'run'
        self.mesh = trimesh.creation.box()
        self.mesh.export(self.source)
        self.argv = ['test', str(self.source)]

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'meshanythingv2', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py meshanythingv2', res.stdout)
        self.assertIn('--mc-level', res.stdout)
        self.assertIn('--sampling', res.stdout)

    def test_options(self):
        a = ma2.arguments(self.argv)
        self.assertEqual((a.seed, a.mc_level), (0, 7))
        self.assertFalse(a.mc)
        self.assertFalse(a.sampling)
        a = ma2.arguments(self.argv + ['--mc', '--mc-level', '8', '--seed', '9', '--sampling'])
        self.assertEqual((a.seed, a.mc_level), (9, 8))
        self.assertTrue(a.mc)
        self.assertTrue(a.sampling)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--seed', '-1'], ['--mc-level', '9'], ['--mc-level', '6']]:
                with self.subTest(flags), self.assertRaises(SystemExit):
                    ma2.arguments(self.argv + flags)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ma2.arguments(['test', str(self.root / 'missing.glb')])

    def test_check_install(self):
        root = self.root / 'install'
        python = root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        with self.assertRaisesRegex(RuntimeError, 'setup_meshanythingv2'):
            ma2.check_install(root)
        (root / 'MeshAnythingV2/main.py').parent.mkdir(parents=True)
        (root / 'MeshAnythingV2/main.py').touch()
        (root / 'weights').mkdir()
        with self.assertRaisesRegex(RuntimeError, 'config.json'):
            ma2.check_install(root)
        (root / 'weights/config.json').touch()
        with self.assertRaisesRegex(RuntimeError, 'model.safetensors'):
            ma2.check_install(root)
        (root / 'weights/model.safetensors').touch()
        self.assertEqual(ma2.check_install(root), python)

    def test_stage_mesh_keeps_triangles(self):
        staged = ma2.stage_mesh(self.source, self.root)
        self.assertEqual(staged.name, 'input.obj')
        mesh = trimesh.load(staged, force='mesh', process=False)
        self.assertEqual(len(mesh.faces), len(self.mesh.faces))
        np.testing.assert_allclose(mesh.bounds, self.mesh.bounds)

    def test_collect_rejects_missing_and_keeps_valid(self):
        with self.assertRaisesRegex(RuntimeError, 'no mesh'):
            ma2.collect(self.root)
        out = self.root / 'out/16_00-00-00'
        out.mkdir(parents=True)
        self.mesh.export(out / 'input_gen.obj')
        mesh, path = ma2.collect(self.root)
        self.assertEqual(path.name, 'input_gen.obj')
        self.assertEqual(len(mesh.faces), len(self.mesh.faces))

    def test_run_publishes_atomically_and_refuses_overwrite(self):
        def fake_generate(args, work, repo, weights):
            out = work / 'out/16_00-00-00'
            out.mkdir(parents=True)
            self.mesh.export(out / 'input_gen.obj')

        with mock.patch.object(ma2, 'check_install', return_value=Path(sys.executable)), \
                mock.patch.object(ma2, 'generate', side_effect=fake_generate):
            ma2.run(ma2.arguments(self.argv + ['--mc', '--seed', '12']), self.output, self.root)
        self.assertTrue((self.output / 'test.glb').is_file())
        self.assertTrue((self.output / 'test.obj').is_file())
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual(report['seed'], 12)
        self.assertTrue(report['mc'])
        self.assertEqual(report['faces'], len(self.mesh.faces))
        self.assertEqual(report['vertices'], len(self.mesh.vertices))
        np.testing.assert_allclose(report['bounds'], self.mesh.bounds)
        published = trimesh.load(self.output / 'test.glb', force='mesh', process=False)
        self.assertEqual(len(published.faces), len(self.mesh.faces))
        with self.assertRaisesRegex(RuntimeError, 'overwrite'):
            with mock.patch.object(ma2, 'check_install', return_value=Path(sys.executable)):
                ma2.run(ma2.arguments(self.argv), self.output, self.root)


if __name__ == '__main__':
    unittest.main()
