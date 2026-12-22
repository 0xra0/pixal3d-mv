"""Offline checks for the MIKU PBR-generation integration (no GPU or weights needed).

MIKU (DreamTechAI/MIKU) is a standalone CUDA pipeline, not a ComfyUI node pack: a reference
image + mesh go in, and albedo/metallic/roughness UV textures baked into a PBR GLB come out.
pa.py miku validates the checkout and weights, then shells out to infer_miku.py with the rig's
ROCm fixes and copies the exported GLB + maps into output/Miku/<name>/. These tests mock only
the subprocess/filesystem boundary; they assert the real command and output wiring.
"""
import fnmatch
import os
import tempfile
import unittest
from unittest.mock import patch

import pa

HERE = os.path.dirname(os.path.abspath(__file__))


class MikuArgumentTests(unittest.TestCase):
    def test_rejects_missing_mesh(self):
        with patch.object(pa.os.path, "isfile", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                pa.miku("axe", "/tmp/nope.glb", "/tmp/ref.png")
        self.assertIn("no such mesh", str(ctx.exception))

    def test_rejects_missing_reference_image(self):
        # mesh exists, image does not
        with patch.object(pa.os.path, "isfile", side_effect=lambda p: p.endswith(".glb")):
            with self.assertRaises(SystemExit) as ctx:
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/nope.png")
        self.assertIn("no such image", str(ctx.exception))

    def test_rejects_missing_checkout(self):
        def isfile(p):
            return p.endswith((".glb", ".png"))  # inputs exist, weights don't

        with patch.object(pa.os.path, "isfile", side_effect=isfile), \
             patch.object(pa.os.path, "isdir", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/ref.png")
        self.assertIn("setup_miku", str(ctx.exception))

    def test_rejects_missing_512px_patch(self):
        # 512px decode without tiled VAE resets gfx1030, so pa.py must refuse to run
        # against a checkout where setup_miku.sh has not applied the patch.
        def isfile(p):
            return p.endswith((".glb", ".png")) or "infer_miku.py" in p

        with patch.object(pa.os.path, "isfile", side_effect=isfile), \
             patch.object(pa.os.path, "isdir", return_value=True):
            with self.assertRaises(SystemExit) as ctx:
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/ref.png")
        self.assertIn("setup_miku", str(ctx.exception))

    def test_rejects_unknown_pbr_mode(self):
        with patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True):
            with self.assertRaises(SystemExit) as ctx:
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/ref.png", pbr_mode="bogus")
        self.assertIn("pbr_mode", str(ctx.exception))


class MikuHandlerTests(unittest.TestCase):
    def test_builds_subprocess_command_and_copies_outputs(self):
        captured = {}

        def fake_run(args, **kw):
            captured["args"], captured["kw"] = args, kw
            return type("R", (), {"returncode": 0})()

        def isfile(p):
            # inputs, runner, and all expected MIKU weights exist
            return (p.endswith((".glb", ".png", ".safetensors", ".pt", ".pth", "model_index.json"))
                    or "infer_miku.py" in p or "vae_utils.py" in p or "config.json" in p)

        tmpdir = tempfile.mkdtemp(prefix="miku_test_")
        produced = {}
        for fname in ("textured_mesh.glb", "albedo.png", "roughness.png", "metallic.png"):
            p = os.path.join(tmpdir, fname)
            with open(p, "wb") as f:
                f.write(b"x")
            produced[fname] = p
        with patch.object(pa.os.path, "isfile", side_effect=isfile), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa, "subprocess") as sub, \
             patch.object(pa.os, "makedirs"), \
             patch.object(pa.glob, "glob", side_effect=lambda pat, **_kw: [
                 v for k, v in produced.items() if fnmatch.fnmatch(k, os.path.basename(pat))
             ]), \
             patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa, "PY", "/fake/python"):
            sub.run.side_effect = fake_run
            # infer_miku.py writes textured_mesh.obj + .glb next to --output; pa copies the GLB.
            with patch.object(pa.os.path, "exists", side_effect=lambda p: p.endswith(".glb") or isfile(p)):
                out = pa.miku("axe", "relative/mesh.glb", "relative/ref.png", seed=7, steps=4,
                              pbr_steps=9, pbr_mode="nonpack", resolution=512, texture_size=1024)

        args, kw = captured["args"], captured["kw"]
        self.assertIn("infer_miku.py", " ".join(args))
        self.assertIn("--mesh", args)
        self.assertIn("--image", args)
        # MIKU runs with cwd=MIKU_REPO, so relative caller paths must be resolved.
        self.assertTrue(os.path.isabs(args[args.index("--mesh") + 1]))
        self.assertTrue(os.path.isabs(args[args.index("--image") + 1]))
        self.assertIn("--seed", args)
        self.assertIn("--steps", args)
        self.assertIn("--pbr-steps", args)
        self.assertIn("--pbr-mode", args)
        self.assertEqual(args[args.index("--seed") + 1], "7")
        self.assertEqual(args[args.index("--steps") + 1], "4")
        self.assertEqual(args[args.index("--pbr-steps") + 1], "9")
        self.assertEqual(args[args.index("--pbr-mode") + 1], "nonpack")
        self.assertEqual(args[args.index("--resolution") + 1], "512")  # 512 is the default
        self.assertEqual(args[args.index("--texture-size") + 1], "1024")
        # ROCm env fixes must reach the child process
        env = kw["env"]
        self.assertIn("ROCM_HOME", env)
        self.assertIn("PYTORCH_ROCM_ARCH", env)
        self.assertEqual(env["MIOPEN_FIND_MODE"], "3")  # exact MIOpen algos for VAE decode
        self.assertTrue(out.endswith(os.path.join("output", "Miku", "axe", "textured_mesh.glb")))
        dests = [c[0][1] for c in copy2.call_args_list]
        self.assertTrue(any("albedo.png" in d for d in dests))
        self.assertTrue(any("roughness.png" in d for d in dests))
        self.assertTrue(any("metallic.png" in d for d in dests))

    def test_child_env_neutralises_broken_peft_gptq_probe(self):
        # peft 0.19's dispatch_awq calls is_gptqmodel_available(), which RAISES when
        # gptqmodel is installed without optimum (this rig). The MIKU child must get a
        # sitecustomize shim on PYTHONPATH that makes the probe return False instead.
        with patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa, "subprocess") as sub, \
             patch.object(pa.os, "makedirs"), \
             patch.object(pa.shutil, "copy2"), \
             patch.object(pa.glob, "glob", return_value=[]):
            sub.run.return_value = type("R", (), {"returncode": 0})()
            with patch.object(pa.os.path, "exists", return_value=True):
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/ref.png")
        env = sub.run.call_args.kwargs["env"]
        self.assertTrue(env["PYTHONPATH"].startswith(
            os.path.abspath(os.path.join(HERE, "..", "dev", "miku")) + os.pathsep))
        shim = os.path.join(HERE, "..", "dev", "miku", "sitecustomize.py")
        self.assertTrue(os.path.isfile(shim))
        shim_src = open(shim).read()
        self.assertIn("is_gptqmodel_available", shim_src)
        # peft modules bind the lru_cache wrapper by name at import time; the shim must
        # mutate that wrapper's code so every bound copy becomes safe.
        self.assertIn("__code__", shim_src)
        self.assertIn("__wrapped__", shim_src)

    def test_child_env_enables_flash_attention_for_joint_attention(self):
        # gfx1030 has math-only SDPA; MIKU's ~11.5K joint tokens need a >15 GiB score
        # matrix. The child shim must install a working flash-attn backend (diffusers'
        # own one fails to import here) and activate it for the MIKU process only.
        shim = os.path.join(HERE, "..", "dev", "miku", "sitecustomize.py")
        shim_src = open(shim).read()
        self.assertIn("from flash_attn import flash_attn_func", shim_src)
        self.assertIn("_AttentionBackendRegistry._backends", shim_src)
        self.assertIn("set_active_backend(flash_name)", shim_src)
        self.assertIn("attn_mask is not None", shim_src)  # keep SDPA for masked calls

    def test_child_env_patches_accelerate_peft_cleanup(self):
        # model.close() -> remove_all_hooks() detaches an offload hook whose metadata
        # still names the pre-peft Linear `weight`; ModulesToSaveWrapper has no such
        # parameter, so the child needs a scoped skip at cleanup time.
        shim_src = open(os.path.join(HERE, "..", "dev", "miku", "sitecustomize.py")).read()
        self.assertIn("AlignDevicesHook.detach_hook", shim_src)
        self.assertIn("module._parameters and name not in module._buffers", shim_src)
        self.assertIn("ah.remove_hook_from_module = safe_remove_hook_from_module", shim_src)

    def test_child_env_uses_sequential_offload_for_pbr(self):
        # The PBR config says `pbr_offload: model`, but its Qwen3 text encoder is ~16 GB
        # in fp16 and model-level offload moves it all at once -> OOM on this card.
        shim_src = open(os.path.join(HERE, "..", "dev", "miku", "sitecustomize.py")).read()
        self.assertIn("DiffusionPipeline.enable_model_cpu_offload = model_offload_as_sequential", shim_src)
        self.assertIn("enable_sequential_cpu_offload(*args, **kwargs)", shim_src)

    def test_child_env_avoids_fp16_miopen_conv_fault(self):
        # At >=256px the VAE decoder's fp16 convs can hang/reset gfx1030 even with
        # MIOPEN_FIND_MODE=3; the child casts all such convs to fp32.
        shim_src = open(os.path.join(HERE, "..", "dev", "miku", "sitecustomize.py")).read()
        self.assertIn("F.conv2d = safe_conv2d", shim_src)
        self.assertIn("min(input.shape[-2:]) >= 256", shim_src)

    def test_rerun_does_not_copy_previous_output_onto_itself(self):
        # A second run sees `<name>_albedo.png` from the first one via *albedo.png and
        # used to call copy2(src == dst), raising shutil.SameFileError after generation.
        out_dir = os.path.join(HERE, "..", "output", "Miku", "axe")
        produced = {fname: os.path.join(out_dir, fname) for fname in (
            "textured_mesh.glb", "textured_mesh.png", "axe_albedo.png",
            "axe_roughness.png", "axe_metallic.png")}

        with patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa.os.path, "getmtime", return_value=0), \
             patch.object(pa, "subprocess") as sub, \
             patch.object(pa.os, "makedirs"), \
             patch.object(pa.glob, "glob", side_effect=lambda pat, **_kw: [
                 v for k, v in produced.items() if fnmatch.fnmatch(k, os.path.basename(pat))
             ]), \
             patch.object(pa.shutil, "copy2") as copy2, \
             patch.object(pa, "PY", "/fake/python"):
            sub.run.return_value = type("R", (), {"returncode": 0})()
            with patch.object(pa.os.path, "exists", return_value=True):
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/ref.png")

        copies = [(c[0][0], c[0][1]) for c in copy2.call_args_list]
        self.assertTrue(copies)
        for src, dst in copies:
            self.assertNotEqual(os.path.abspath(src), os.path.abspath(dst))
        self.assertTrue(any(os.path.basename(src) == "textured_mesh.png" and
                            os.path.basename(dst) == "axe_albedo.png" for src, dst in copies))

    def test_fails_on_nonzero_exit(self):
        with patch.object(pa.os.path, "isfile", return_value=True), \
             patch.object(pa.os.path, "isdir", return_value=True), \
             patch.object(pa, "subprocess") as sub:
            sub.run.return_value = type("R", (), {"returncode": 1})()
            with self.assertRaises(SystemExit) as ctx:
                pa.miku("axe", "/tmp/mesh.glb", "/tmp/ref.png")
        self.assertIn("failed", str(ctx.exception).lower())


class MikuCliTests(unittest.TestCase):
    def test_cli_allowlist_and_dispatch(self):
        with open(os.path.join(HERE, "..", "pa.py")) as f:
            src = f.read()
        allowlist = src.split("a[0] not in (")[1].split(") or")[0]
        self.assertIn('"miku"', allowlist)
        branch = src.split('elif cmd == "miku":')[1].split('elif cmd ==')[0]
        # mesh and reference image are positional (a[2], a[3]); the rest are flags
        self.assertIn("miku(name, a[2], a[3]", branch)
        for flag in ("--steps", "--seed", "--pbr-steps", "--pbr-mode",
                     "--resolution", "--texture-size", "--offload", "--config", "--albedo-only", "--mv-only"):
            self.assertIn(flag, branch)


class MikuSetupTests(unittest.TestCase):
    def test_setup_script_exists_and_is_executable(self):
        setup = os.path.join(HERE, "..", "setup_miku.sh")
        self.assertTrue(os.path.isfile(setup))
        self.assertTrue(os.access(setup, os.X_OK))

    def test_setup_applies_512px_tiled_vae_patch(self):
        patch = os.path.join(HERE, "..", "dev", "patches", "miku_rocm_512.patch")
        self.assertTrue(os.path.isfile(patch))
        self.assertIn("miku_rocm_512.patch", open(os.path.join(HERE, "..", "setup_miku.sh")).read())
        patch_src = open(patch).read()
        self.assertIn("miku_vae_decode_tile_latent_size: 32", patch_src)
        self.assertIn("pbr_vae_decode_tile_latent_size: 32", patch_src)
        self.assertIn("def decode_vae", patch_src)

    def test_setup_applies_vertex_normals_patch(self):
        patch = os.path.join(HERE, "..", "dev", "patches",
                             "miku_rocm_mesh_normals_corrected.patch")
        self.assertTrue(os.path.isfile(patch))
        setup_src = open(os.path.join(HERE, "..", "setup_miku.sh")).read()
        self.assertIn("miku_rocm_mesh_normals_corrected.patch", setup_src)
        patch_src = open(patch).read()
        self.assertIn("vertex_normals=None", patch_src)
        self.assertIn("include_normals=True", patch_src)


if __name__ == "__main__":
    unittest.main()
