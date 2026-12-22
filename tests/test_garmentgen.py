"""CPU tests for garment-gen without weights or a GPU."""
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
import garmentgen as gg  # noqa: E402


class GarmentGenTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / 'dress.png'
        trimesh.creation.box().export(self.image.with_suffix('.obj'))
        self.image.write_bytes(b'\x89PNG\r\n\x1a\n')
        self.output = self.root / 'run'
        self.mesh = trimesh.creation.icosphere(subdivisions=1)
        self.argv = ['coat', '--text', 'a long coat']

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'garmentgen', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py garmentgen', res.stdout)
        self.assertIn('--precision', res.stdout)
        self.assertIn('--resolution', res.stdout)

    def test_options(self):
        a = gg.arguments(self.argv)
        self.assertEqual(a.text, 'a long coat')
        self.assertIsNone(a.image)
        self.assertEqual(a.precision, 'bf16')
        a = gg.arguments(['coat', '--image', str(self.image), '--prompt', 'sleeveless',
                          '--precision', 'fp16', '--resolution', '4.0'])
        self.assertEqual(a.text, 'sleeveless')
        self.assertEqual(a.precision, 'fp16')
        self.assertEqual(a.resolution, 4.0)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [['coat'], ['coat', '--image', str(self.root / 'missing.png')],
                         ['coat', '--text', 'x', '--resolution', '0'],
                         ['coat', '--text', 'x', '--precision', 'fp8']]:
                with self.subTest(argv), self.assertRaises(SystemExit):
                    gg.arguments(argv)

    def test_check_install(self):
        fake = mock.Mock()
        fake.is_file.side_effect = lambda: False
        with mock.patch.object(gg, 'REPO', self.root):
            with self.assertRaisesRegex(RuntimeError, 'setup_garmentgen'):
                gg.check_install()
        python = self.root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        (self.root / 'scripts').mkdir()
        (self.root / 'scripts/run_e2e.py').touch()
        for name in ('weights/patternmaker/model.safetensors', 'weights/patternmaker/config.json',
                     'weights/garmentsewer/dpt.pt', 'cache/InternVL3-2B-Instruct/tokenizer_config.json'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with mock.patch.object(gg, 'ROOT', self.root), mock.patch.object(gg, 'REPO', self.root):
            self.assertEqual(gg.check_install(), python)

    def test_collect(self):
        with self.assertRaisesRegex(RuntimeError, 'no garment mesh'):
            gg.collect(self.root)
        mesh_dir = self.root / 'e2e/mesh'
        mesh_dir.mkdir(parents=True)
        self.mesh.export(mesh_dir / 'coat.obj')
        spec_dir = self.root / 'e2e/patternmaker/coat'
        spec_dir.mkdir(parents=True)
        (spec_dir / 'coat_specification.json').write_text('{}')
        mesh, generated, specs = gg.collect(self.root)
        self.assertEqual(generated.name, 'coat.obj')
        self.assertEqual(len(mesh.faces), len(self.mesh.faces))
        self.assertEqual(specs, [Path('e2e/patternmaker/coat/coat_specification.json')])

    def test_run_publishes_atomically_and_refuses_overwrite(self):
        def fake_generate(args, work):
            mesh_dir = work / 'e2e/mesh'
            mesh_dir.mkdir(parents=True)
            self.mesh.export(mesh_dir / 'coat.obj')
            spec_dir = work / 'e2e/patternmaker/coat'
            spec_dir.mkdir(parents=True)
            (spec_dir / 'coat_specification.json').write_text('{}')

        patches = [mock.patch.object(gg, 'ROOT', self.root),
                   mock.patch.object(gg, 'REPO', self.root),
                   mock.patch.object(gg, 'GC', self.root),
                   mock.patch.object(gg, 'check_install', return_value=Path(sys.executable)),
                   mock.patch.object(gg, 'generate', side_effect=fake_generate)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            gg.run(gg.arguments(self.argv), self.output)
        self.assertTrue((self.output / 'coat.glb').is_file())
        self.assertTrue((self.output / 'coat.obj').is_file())
        self.assertTrue((self.output / 'e2e/patternmaker/coat/coat_specification.json').is_file())
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual(report['text'], 'a long coat')
        self.assertEqual(report['faces'], len(self.mesh.faces))
        self.assertEqual(len(report['patterns']), 1)
        np.testing.assert_allclose(report['bounds'], self.mesh.bounds)
        published = trimesh.load(self.output / 'coat.glb', force='mesh', process=False)
        self.assertEqual(len(published.faces), len(self.mesh.faces))
        with contextlib.ExitStack() as stack:
            for patch in patches[:-1]:
                stack.enter_context(patch)
            with self.assertRaisesRegex(RuntimeError, 'overwrite'):
                gg.run(gg.arguments(self.argv), self.output)


if __name__ == '__main__':
    unittest.main()
