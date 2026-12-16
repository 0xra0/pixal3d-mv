"""CPU tests for MatLat without weights or a GPU."""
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
import matlat  # noqa: E402


class MatLatTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'run'
        self.mesh = self.root / 'input.glb'
        trimesh.creation.box().export(self.mesh)
        self.argv = ['coat', str(self.mesh), '--prompt', 'a red leather jacket']

    def make_sample(self, work):
        out = work / 'out'
        out.mkdir(parents=True, exist_ok=True)
        trimesh.creation.box().export(out / 'input.glb')
        (out / 'input_albedo_strip.png').write_bytes(b'')
        return out

    def test_cli(self):
        res = subprocess.run([sys.executable, str(ROOT / 'pa.py'), 'matlat', '--help'],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('pa.py matlat', res.stdout)
        self.assertIn('--prompt', res.stdout)
        self.assertIn('--uv-size', res.stdout)

    def test_options(self):
        a = matlat.arguments(self.argv)
        self.assertEqual((a.steps, a.guidance, a.seed), (30, 5.0, 42))
        self.assertEqual((a.precision, a.uv_size, a.inpaint_size), ('bf16', 512, 512))
        a = matlat.arguments(self.argv + ['--text', 'wool', '--steps', '4', '--guidance', '2.5',
                                          '--seed', '7', '--precision', 'fp16', '--uv-size', '2048',
                                          '--negative', 'shiny', '--keep-strips', '--gpu-text',
                                          '--ref-attn', '--inpaint-size', '256'])
        self.assertEqual((a.prompt, a.steps, a.guidance, a.seed), ('wool', 4, 2.5, 7))
        self.assertEqual((a.precision, a.uv_size, a.negative), ('fp16', 2048, 'shiny'))
        self.assertEqual(a.inpaint_size, 256)
        self.assertTrue(a.keep_strips and a.gpu_text and a.ref_attn)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [[], ['coat', str(self.mesh)],
                         ['coat', str(self.root / 'missing.glb'), '--prompt', 'x'],
                         self.argv + ['--steps', '0'], self.argv + ['--uv-size', '1'],
                         self.argv + ['--inpaint-size', '1'],
                         self.argv + ['--guidance', '0'], self.argv + ['--seed', '-1'],
                         self.argv + ['--precision', 'nope']]:
                with self.subTest(argv), self.assertRaises(SystemExit):
                    matlat.arguments(argv)

    def test_check_install(self):
        with mock.patch.object(matlat, 'ROOT', self.root), \
                mock.patch.object(matlat, 'REPO', self.root):
            with self.assertRaisesRegex(RuntimeError, 'setup_matlat'):
                matlat.check_install()
        python = self.root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        required = ['inference.py', 'configs/submission/matdiff_v.ours.yaml',
                    'checkpoints/matdiff_v.ours.safetensors', 'checkpoints/matvae_v.ours.pt',
                    'checkpoints/RealESRGAN_x2plus.pth', 'checkpoints/big-lama.pt',
                    'sd35/transformer/diffusion_pytorch_model.safetensors',
                    'sd35/text_encoder/model.safetensors',
                    'vae_sd35/diffusion_pytorch_model.safetensors',
                    'precomputed_tensors/null_prompt_embeds.pt',
                    'precomputed_tensors/null_pooled_prompt_embeds.pt']
        for rel in required:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with mock.patch.object(matlat, 'ROOT', self.root), \
                mock.patch.object(matlat, 'REPO', self.root):
            self.assertEqual(matlat.check_install(), python)

    def test_collect(self):
        work = self.root / 'work'
        with self.assertRaisesRegex(RuntimeError, 'no textured GLB'):
            matlat.collect(work)
        self.make_sample(work)
        meshes = matlat.collect(work)
        self.assertEqual(len(meshes), 1)
        self.assertEqual(meshes[0][0].name, 'input.glb')
        with (work / 'out/input.glb').open('wb') as f:
            f.write(b'')
        with self.assertRaisesRegex(RuntimeError, 'unreadable mesh'):
            matlat.collect(work)

    def test_run_publishes_atomically_and_refuses_overwrite(self):
        def fake_generate(args, work):
            self.make_sample(work)

        patches = [mock.patch.object(matlat, 'ROOT', self.root),
                   mock.patch.object(matlat, 'REPO', self.root),
                   mock.patch.object(matlat, 'check_install', return_value=Path(sys.executable)),
                   mock.patch.object(matlat, 'generate', side_effect=fake_generate)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            matlat.run(matlat.arguments(self.argv + ['--text', 'a coat']), self.output)
        self.assertTrue((self.output / 'coat.glb').is_file())
        self.assertTrue((self.output / 'input.glb').is_file())
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual(report['prompt'], 'a coat')
        self.assertEqual(report['samples'][0]['glb'], 'input.glb')
        self.assertEqual(report['glb'], 'coat.glb')
        self.assertGreater(report['vertices'], 0)
        with contextlib.ExitStack() as stack:
            for patch in patches[:-1]:
                stack.enter_context(patch)
            with self.assertRaisesRegex(RuntimeError, 'overwrite'):
                matlat.run(matlat.arguments(self.argv), self.output)


if __name__ == '__main__':
    unittest.main()
