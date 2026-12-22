"""Segment a mesh with Tencent P3-SAM and optionally reconstruct parts with XPart."""
import argparse
import colorsys
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_HUNYUANPART_ROOT", HERE / "dev/hunyuanpart")).expanduser().resolve()


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py hunyuanpart", allow_abbrev=False,
        description="Split a static mesh into colored Blender objects with P3-SAM.")
    parser.add_argument("name")
    parser.add_argument("mesh", type=Path, help="GLB, OBJ, PLY or STL mesh")
    parser.add_argument("--points", "--point-num", "--point_num", type=int, default=50000,
                        help="surface samples (default 50000)")
    parser.add_argument("--prompts", "--prompt-num", "--prompt_num", type=int, default=128,
                        help="farthest-point prompts (default 128)")
    parser.add_argument("--prompt-bs", "--prompt_bs", type=int, default=4,
                        help="prompts per GPU batch (default 4, reduce to save memory)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-postprocess", action="store_true", help="skip small-region merging")
    parser.add_argument("--xpart", action="store_true", help="also reconstruct geometry from the P3-SAM boxes")
    parser.add_argument("--steps", type=int, help="XPart diffusion steps (default 50)")
    parser.add_argument("--resolution", type=int, choices=(256, 512), help="XPart grid resolution (default 256)")
    a = parser.parse_args(argv)
    if not a.mesh.is_file() or a.mesh.suffix.lower() not in (".glb", ".obj", ".ply", ".stl"):
        parser.error("mesh must be an existing GLB, OBJ, PLY or STL file")
    if not 0 < a.prompts <= a.points or a.prompt_bs < 1:
        parser.error("require 0 < prompts <= points and a positive prompt batch size")
    if not 0 <= a.seed < 2**32:
        parser.error("seed must be in the range 0..4294967295")
    if not a.xpart and (a.steps is not None or a.resolution is not None):
        parser.error("--steps and --resolution require --xpart")
    if a.steps is not None and a.steps < 1:
        parser.error("--steps must be positive")
    if a.xpart:
        a.steps = a.steps or 50
        a.resolution = a.resolution or 256
    a.mesh = a.mesh.resolve()
    return a


def check_install(root, xpart):
    python = root / ".venv/bin/python"
    if not python.is_file() or not (root / "Hunyuan3D-Part/P3-SAM/demo/auto_mask.py").is_file():
        raise RuntimeError("run ./setup_hunyuanpart.sh first")
    required = ["p3sam/p3sam.safetensors"]
    if xpart:
        required += [f"{key}/{key}.safetensors" for key in ("model", "shapevae", "conditioner")]
        required += [f"{key}/config.json" for key in ("model", "shapevae", "conditioner", "scheduler")]
    for path in required:
        if not (root / "weights" / path).is_file():
            flag = " --xpart" if xpart else ""
            raise RuntimeError(f"missing {path}, run ./setup_hunyuanpart.sh{flag}")
    return python


def segment(mesh, args):
    import torch
    from auto_mask import P3SAM, mesh_sam, set_seed
    from safetensors.torch import load_file

    set_seed(args.seed)
    model = P3SAM()
    # Use native recursive loading so HIP spconv can convert CUDA kernel layouts.
    weights = load_file(ROOT / "weights/p3sam/p3sam.safetensors")
    torch.nn.Module.load_state_dict(model, weights, strict=True)
    model.eval().cuda()
    print(f"P3-SAM sampling {args.points} points, {args.prompts} prompts, batch {args.prompt_bs}")
    with torch.no_grad():
        _, labels, _ = mesh_sam(
            (model, model), mesh, save_path=None, point_num=args.points, prompt_num=args.prompts,
            prompt_bs=args.prompt_bs, seed=args.seed, post_process=not args.no_postprocess,
            clean_mesh_flag=False)
    return labels


def reconstruct(args, boxes):
    import torch
    from partgen.partformer_pipeline import PartFormerPipeline

    if len(boxes) > 50:
        raise ValueError("XPart supports up to 50 parts. Try fewer --prompts.")
    torch.cuda.empty_cache()
    pipe = PartFormerPipeline.from_pretrained(model_path=str(ROOT / "weights"))
    for module in (pipe.model, pipe.vae, pipe.conditioner):
        module.eval()
    # The patch moves one stage to the GPU at a time.
    pipe.device, pipe.dtype = torch.device("cuda"), torch.float32
    scene, _ = pipe(mesh_path=str(args.mesh), aabb=boxes, seed=args.seed,
                    generator=torch.Generator(device="cuda").manual_seed(args.seed),
                    num_inference_steps=args.steps, octree_resolution=args.resolution,
                    num_chunks=65536)
    if len(scene.geometry) != len(boxes):
        raise RuntimeError(f"XPart returned {len(scene.geometry)} of {len(boxes)} parts")
    return list(scene.geometry.values())


def export_parts(folder, stem, parts):
    """Keep the assembled scene in input coordinates. Offset only the exploded preview."""
    import numpy as np
    import trimesh

    scene = trimesh.Scene()
    for i, (name, mesh) in enumerate(parts):
        if mesh.is_empty or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"invalid geometry for {name}")
        rgb = colorsys.hsv_to_rgb((0.56 + i * 0.618034) % 1, 0.64, 0.95)
        mesh.visual.face_colors = [round(255 * x) for x in rgb] + [255]
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(folder / f"{stem}.glb")
    center = scene.bounds.mean(axis=0)
    for name, mesh in parts:
        offset = (mesh.bounds.mean(axis=0) - center) * 0.8
        scene.graph.update(frame_to=name, translation=offset, geometry=name)
    scene.export(folder / f"{stem}_exploded.glb")


def save_results(folder, args, mesh, labels):
    import numpy as np

    labels = np.asarray(labels)
    if labels.shape != (len(mesh.faces),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("P3-SAM must return one integer label per triangle")
    ids = np.unique(labels[labels >= 0])
    if not len(ids):
        raise ValueError("P3-SAM found no parts. Try increasing --points and --prompts.")
    parts, details = [], []
    for i, label in enumerate(ids):
        name = f"part_{i:03d}"
        submesh = mesh.submesh([np.flatnonzero(labels == label)], append=True, repair=False)
        parts.append((name, submesh))
        details.append(dict(name=name, label=int(label), faces=len(submesh.faces), bounds=submesh.bounds.tolist()))
    # Preserve unsampled islands in the scene, without conditioning XPart on them.
    missing = np.flatnonzero(labels < 0)
    if len(missing):
        parts.append(("unassigned", mesh.submesh([missing], append=True, repair=False)))
    export_parts(folder, "segments", parts)
    np.save(folder / "face_labels.npy", labels)
    print(f"P3-SAM found {len(ids)} parts, {len(missing)} unassigned faces")
    if args.xpart:
        boxes = np.array([d["bounds"] for d in details])
        generated = reconstruct(args, boxes)
        export_parts(folder, "xpart", [(d["name"], part) for d, part in zip(details, generated)])
    report = dict(vars(args), mesh=str(args.mesh), faces=len(labels), parts=details, unassigned_faces=len(missing))
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")


def run(args, output):
    import numpy as np
    import trimesh

    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    source = trimesh.load(args.mesh, force="mesh", process=False)
    if not isinstance(source, trimesh.Trimesh) or source.is_empty or not np.isfinite(source.vertices).all():
        raise ValueError("input must contain a finite triangle mesh")
    # Weld coincident UV seams for adjacency while preserving triangle order.
    mesh = trimesh.Trimesh(vertices=source.vertices, faces=source.faces, process=False)
    mesh.merge_vertices()
    if not mesh.area > 0:
        raise ValueError("input has no surface area")
    labels = segment(mesh, args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hunyuanpart_", dir=output.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        save_results(folder, args, mesh, labels)
        folder.rename(output)
    print(output / ("xpart.glb" if args.xpart else "segments.glb"))


def main():
    args = arguments()
    python = check_install(ROOT, args.xpart)
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])
    repo = ROOT / "Hunyuan3D-Part"
    sys.path[:0] = [str(repo / d) for d in ("P3-SAM/demo", "P3-SAM", "XPart")]
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Hunyuan3D-Part requires a CUDA or ROCm GPU")
    if torch.version.hip:
        from lato2_compat import install
        install()
    comfy = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI"))
    run(args, comfy / "output/Hunyuan3D-Part" / args.name)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Hunyuan3D-Part: {exc}") from exc
