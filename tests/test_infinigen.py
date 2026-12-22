"""CPU tests for Infinigen without Blender or a GPU."""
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
import infinigen  # noqa: E402


class InfinigenTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'run'
        self.argv = ['chair', 'chair_rand']

    def make_glb(self, work):
        work.mkdir(parents=True, exist_ok=True)
        trimesh.creation.box().export(work / 'scene.glb')
        return work / 'scene.glb'

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'infinigen', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py infinigen', res.stdout)
        self.assertIn('generators', res.stdout)
        self.assertIn('--seed', res.stdout)

    def test_options(self):
        a = infinigen.arguments(self.argv)
        self.assertEqual((a.seed, a.threads, a.keep_obj), (0, 8, False))
        self.assertEqual(infinigen.generators(a), ['chair_rand', 'export_obj'])
        a = infinigen.arguments(self.argv + ['object_demo', 'export_usd', '--seed', '7',
                                              '--threads', '2', '--keep-obj'])
        self.assertEqual(infinigen.generators(a), ['chair_rand', 'object_demo', 'export_usd'])
        self.assertEqual((a.seed, a.threads, a.keep_obj), (7, 2, True))
        a = infinigen.arguments(self.argv + ['--seed', '7'])
        self.assertEqual(a.seed, 7)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [[], ['chair', 'chair-rand'], self.argv + ['--seed', '-1'],
                         self.argv + ['--threads', '0']]:
                with self.subTest(argv), self.assertRaises(SystemExit):
                    infinigen.arguments(argv)

    def test_check_install(self):
        with mock.patch.object(infinigen, 'ROOT', self.root), \
                mock.patch.object(infinigen, 'REPO', self.root), \
                mock.patch.object(infinigen, 'HERE', self.root):
            with self.assertRaisesRegex(RuntimeError, 'setup_infinigen'):
                infinigen.check_install()
        python = self.root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        for rel in ('src/infinigen2/generate.py', 'src/infinigen2/manifest.json',
                    'infinigen_export_glb.py'):
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with mock.patch.object(infinigen, 'ROOT', self.root), \
                mock.patch.object(infinigen, 'REPO', self.root), \
                mock.patch.object(infinigen, 'HERE', self.root):
            self.assertEqual(infinigen.check_install(), python)

    def test_collect(self):
        work = self.root / 'work'
        with self.assertRaisesRegex(RuntimeError, 'no GLB'):
            infinigen.collect(work)
        self.make_glb(work)
        glb, parts = infinigen.collect(work)
        self.assertEqual(glb.name, 'scene.glb')
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]['faces'], 12)
        (work / 'scene.glb').write_bytes(b'')
        with self.assertRaisesRegex(RuntimeError, 'unreadable GLB'):
            infinigen.collect(work)

    def test_run_publishes_atomically_and_refuses_overwrite(self):
        def fake_generate(args, work, python=None):
            self.make_glb(work)
            (work / 'raw').mkdir(exist_ok=True)
            (work / 'raw/metadata.json').write_text('{}')

        patches = [mock.patch.object(infinigen, 'ROOT', self.root),
                   mock.patch.object(infinigen, 'REPO', self.root),
                   mock.patch.object(infinigen, 'check_install', return_value=Path(sys.executable)),
                   mock.patch.object(infinigen, 'generate', side_effect=fake_generate)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            infinigen.run(infinigen.arguments(self.argv + ['--seed', '3']), self.output)
        self.assertTrue((self.output / 'chair.glb').is_file())
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual((report['name'], report['seed'], report['generators']),
                         ('chair', 3, ['chair_rand', 'export_obj']))
        self.assertEqual(report['faces'], 12)
        self.assertTrue(report['metadata'])
        with contextlib.ExitStack() as stack:
            for patch in patches[:-1]:
                stack.enter_context(patch)
            with self.assertRaisesRegex(RuntimeError, 'overwrite'):
                infinigen.run(infinigen.arguments(self.argv), self.output)


if __name__ == '__main__':
    unittest.main()
