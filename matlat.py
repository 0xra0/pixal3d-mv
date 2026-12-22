"""Generate PBR textures from a mesh and a text prompt with MatLat."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_MATLAT_ROOT", HERE / "dev/matlat")).expanduser().resolve()
REPO = ROOT / "MatLat"
CONFIG = "configs/submission/matdiff_v.ours.yaml"


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py matlat", allow_abbrev=False,
        description="MatLat: mesh + text -> PBR-textured GLB (albedo, roughness, metallic).")
    parser.add_argument("name")
    parser.add_argument("mesh", type=Path, help="input mesh (.glb/.obj/.ply)")
    parser.add_argument("--prompt", help="material description")
    parser.add_argument("--text", dest="prompt", help="alias for --prompt")
    parser.add_argument("--negative", default="", help="negative prompt")
    parser.add_argument("--steps", type=int, default=30, help="denoising steps (default 30)")
    parser.add_argument("--guidance", type=float, default=5.0, help="guidance scale (default 5)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--uv-size", type=int, default=512,
                        help="output UV texture size; 1024+ needs a larger GPU (default 512)")
    parser.add_argument("--inpaint-size", type=int, default=512,
                        help="LaMa view-inpaint render size; lower it on small GPUs (default 512)")
    parser.add_argument("--keep-strips", action="store_true",
                        help="keep the generated texture strips and QA renders")
    parser.add_argument("--gpu-text", action="store_true",
                        help="keep SD3.5 text encoders on the GPU (needs >20 GB VRAM)")
    parser.add_argument("--ref-attn", action="store_true",
                        help="use the pure-PyTorch sparse-attention reference path")
    a = parser.parse_args(argv)
    if not a.prompt:
        parser.error("provide --prompt (or --text)")
    if not a.mesh.is_file():
        parser.error("--mesh must be an existing file")
    a.mesh = a.mesh.resolve()
    if a.steps < 1 or a.uv_size < 64 or a.inpaint_size < 128:
        parser.error("--steps must be positive, --uv-size at least 64 and --inpaint-size at least 128")
    if a.guidance <= 0 or a.seed < 0:
        parser.error("--guidance must be positive and --seed non-negative")
    return a


def check_install():
    python = ROOT / ".venv/bin/python"
    required = [REPO / "inference.py", REPO / CONFIG,
                REPO / "checkpoints/matdiff_v.ours.safetensors",
                REPO / "checkpoints/matvae_v.ours.pt",
                REPO / "checkpoints/RealESRGAN_x2plus.pth",
                REPO / "checkpoints/big-lama.pt",
                REPO / "sd35/transformer/diffusion_pytorch_model.safetensors",
                REPO / "sd35/text_encoder/model.safetensors",
                REPO / "vae_sd35/diffusion_pytorch_model.safetensors",
                REPO / "precomputed_tensors/null_prompt_embeds.pt",
                REPO / "precomputed_tensors/null_pooled_prompt_embeds.pt"]
    if not python.is_file() or not all(p.is_file() for p in required):
        raise RuntimeError("run ./setup_matlat.sh first")
    return python


def generate(args, work):
    """Invoke the pinned upstream inference script with staged inputs."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("MatLat requires a CUDA or ROCm GPU")
    table = os.environ.get("PA_MATLAT_LINEAR_TABLE")
    if table:
        table = str(Path(table).expanduser().resolve(strict=True))
        rdna2 = str((HERE / "dev/torch-rdna2/python").resolve())
        if rdna2 not in sys.path:
            sys.path.insert(0, rdna2)
    env = dict(os.environ, HF_HUB_OFFLINE="1",
               PYTHONPATH=os.pathsep.join([str(HERE), str(REPO),
                                           os.environ.get("PYTHONPATH", "")]),
               PA_MATLAT_CPU_TEXT="0" if args.gpu_text else "1",
               PA_MATLAT_REF_ATTN="1" if args.ref_attn else "0",
               PA_MATLAT_INPAINT_SIZE=str(args.inpaint_size))
    flags = [f"--config", CONFIG,
             f"--weights", "checkpoints/matdiff_v.ours.safetensors",
             "--mesh", str(args.mesh), "--prompt", args.prompt,
             "--out", str(work / "out"), "--guidance", str(args.guidance),
             "--steps", str(args.steps), "--seed", str(args.seed),
             "--precision", args.precision, "--uv-size", str(args.uv_size),
             "--realesrgan-ckpt", "checkpoints/RealESRGAN_x2plus.pth",
             "--lama-ckpt", "checkpoints/big-lama.pt"]
    if args.negative:
        flags += ["--negative-prompt", args.negative]
    if args.keep_strips:
        flags.append("--keep-strips")
    # The SD3.5 components are installed locally; point the config at them.
    flags.append(f"model.pretrained_model_name_or_path={REPO / 'sd35'}")
    if table and str(HERE / "dev/torch-rdna2/python") not in env["PYTHONPATH"]:
        env["PYTHONPATH"] = str(HERE / "dev/torch-rdna2/python") + os.pathsep + env["PYTHONPATH"]
    sys.path[:0] = [str(HERE), str(REPO)]
    old_env, old_argv, old_cwd = os.environ, sys.argv, Path.cwd()
    adapters = ExitStack()
    setup_restore = None
    try:
        os.environ = env
        sys.argv = [str(REPO / "inference.py"), *flags]
        os.chdir(REPO)  # config, checkpoints and vae_sd35 are repo-relative
        if table:
            from mcgen.matdiff import model_loader
            from torch_rdna2.adaptive_linear import AdaptiveLinear, adapt_linears

            original_setup = model_loader.setup_transformer

            def setup_with_backend(*a, **kw):
                model, scheduler = original_setup(*a, **kw)
                weight = next(model.parameters())
                if weight.dtype != torch.bfloat16 or not weight.is_cuda:
                    raise RuntimeError("PA_MATLAT_LINEAR_TABLE requires BF16 weights on ROCm")
                backend = AdaptiveLinear(weight.device, table=table)
                if backend.table_status != "matched":
                    raise RuntimeError(f"MatLat linear table mismatch: {backend.table_status}")
                adapters.enter_context(adapt_linears(model, backend))
                model._phase5_linear_stats = backend.stats
                return model, scheduler

            model_loader.setup_transformer = setup_with_backend
            setup_restore = (model_loader, original_setup)
        runpy.run_path(str(REPO / "inference.py"), run_name="__main__")
    finally:
        if setup_restore is not None:
            setup_restore[0].setup_transformer = setup_restore[1]
        adapters.close()
        os.environ, sys.argv = old_env, old_argv
        os.chdir(old_cwd)


def collect(work):
    """Validate the PBR GLB and list the generated artefacts."""
    import numpy as np
    import trimesh

    candidates = sorted((work / "out").rglob("*.glb"))
    if not candidates:
        raise RuntimeError("MatLat produced no textured GLB")
    meshes = []
    for path in candidates:
        try:
            mesh = trimesh.load(path, force="mesh", process=False)
        except Exception as exc:
            raise RuntimeError(f"MatLat produced an unreadable mesh: {path.name} ({exc})") from exc
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not len(mesh.faces):
            raise RuntimeError(f"MatLat produced an empty mesh: {path.name}")
        if not np.isfinite(mesh.vertices).all():
            raise RuntimeError(f"MatLat produced non-finite vertices: {path.name}")
        meshes.append((path, mesh))
    return meshes


def publish(args, work):
    """Copy the generated samples into a stable output folder."""
    meshes = collect(work)
    source = work / "out"
    folder = work / "result"
    folder.mkdir()
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        target = folder / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    primary, mesh = meshes[0]
    shutil.copy2(primary, folder / f"{args.name}.glb")
    report = dict(name=args.name, mesh=str(args.mesh), prompt=args.prompt,
                  negative=args.negative, steps=args.steps, guidance=args.guidance,
                  seed=args.seed, precision=args.precision, uv_size=args.uv_size,
                  inpaint_size=args.inpaint_size,
                  vertices=len(mesh.vertices), faces=len(mesh.faces),
                  bounds=mesh.bounds.tolist(), glb=f"{args.name}.glb",
                  generated_glb=str(primary.relative_to(source)),
                  samples=[{"glb": str(p.relative_to(source)),
                            "vertices": len(m.vertices), "faces": len(m.faces)}
                           for p, m in meshes])
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"MatLat GLB: {folder / (args.name + '.glb')}", flush=True)
    return folder


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    python = check_install()
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])
    sys.path.insert(0, str(HERE))
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.name}_matlat_", dir=output.parent))
    try:
        generate(args, work)
        result = publish(args, work)
        result.rename(output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/MatLat" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"MatLat: {exc}") from exc
