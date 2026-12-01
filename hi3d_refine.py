"""Hi3D v1.0 mesh refinement runner (github.com/hi3d-official/Hi3Dv1.0, python package `sparc3d`).

Runs INSIDE the python 3.10 CUDA env that setup_hi3d.sh builds - never inside the ComfyUI env: Hi3D pins
torch 2.5.0+cu124, flash-attn 2.7.4.post1 and spconv-cu120, an NVIDIA-only stack that must not import next
to the ROCm ComfyUI install.

  hi3d_refine.py --image front.png --coarse raw.glb --output refined.glb --model DIR
                  [--dino-model DIR] [--clip-model DIR] [--resolution 512|1024|1536] [--steps 25]
                  [--seed 0] [--cpu-offload] [--offline] [--device cuda]

Same calls as the official demo/refine_mesh.py. Pass an RGBA cut-out: Hi3D crops to the subject's alpha box and
composites it over white itself (an image without alpha is used whole, background included). The two encoders are
not part of the Hi3D weights; without --dino-model/--clip-model Hi3D fetches them from the Hub.

Output is geometry only (no textures, materials or vertex colors), and Hi3D hands it back centred on its vertex
mean with a maximum radius of one (sparc3d/sparcubes/postprocess.py), which would discard the asset's size and
position. The refined mesh is therefore put back into the coarse mesh's frame.

Lines starting with HI3D are echoed live by pa.py (one per scheduler update). Success prints `HI3D OK <output>`
and writes <output>.report.json; pa.py hi3d gates on a report fresher than process start, status "refined", and
the output file.
"""
import argparse, json, os, sys, time


def frame(vertices):
    """Centre and radius exactly as Hi3D normalises a mesh (sparcubes/postprocess.py): the vertex mean, then the
    largest distance from it."""
    import numpy as np
    vertices = np.asarray(vertices, dtype=np.float64)
    center = vertices.mean(axis=0)
    return center, float(np.linalg.norm(vertices - center, axis=1).max())


def restore_frame(vertices, center, radius):
    """Undo Hi3D's normalisation for a mesh that should sit where the coarse one did."""
    import numpy as np
    return np.asarray(vertices, dtype=np.float64) * radius + center


def progress(event):
    print(f"HI3D pass {event.pass_index + 1}/{event.num_passes} step {event.step}/{event.num_inference_steps}",
          flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="reference image of the object (RGBA cut-out: the pipeline's front view)")
    p.add_argument("--coarse", required=True, help="coarse mesh to refine")
    p.add_argument("--output", required=True, help="refined GLB to write")
    p.add_argument("--model", default=os.environ.get("PA_HI3D_MODEL", "hi3d-official/Hi3Dv1.0"),
                   help="local Hi3Dv1.0 weights (setup_hi3d.sh layout) or Hub repo id")
    p.add_argument("--dino-model", help="local facebook/dinov2-large directory (default: the Hub)")
    p.add_argument("--clip-model", help="local openai/clip-vit-large-patch14 directory (default: the Hub)")
    p.add_argument("--resolution", type=int, default=1024, choices=(512, 1024, 1536))
    p.add_argument("--steps", type=int, default=25,
                   help="scheduler updates per pass (512 runs one pass, 1024 two, 1536 three)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cpu-offload", action="store_true",
                   help="move each component to the GPU as it runs (less VRAM, slower)")
    p.add_argument("--offline", action="store_true",
                   help="local files only: needs --model, --dino-model and --clip-model directories")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    for path in (args.image, args.coarse):
        if not os.path.isfile(path):
            sys.exit(f"HI3D FAIL: no such file: {path}")
    if args.offline and not (args.dino_model and args.clip_model):
        sys.exit("HI3D FAIL: --offline needs --model, --dino-model and --clip-model as local directories "
                 "- run setup_hi3d.sh")
    for label, path in (("Hi3D weights", args.model), ("DINOv2", args.dino_model), ("CLIP", args.clip_model)):
        # a bare name is a Hub repo id (Hi3D's own rule); anything path-like has to be a directory
        if path and (os.path.isabs(path) or path.startswith((".", "~"))) and not os.path.isdir(path):
            sys.exit(f"HI3D FAIL: {label} directory does not exist: {path} - run setup_hi3d.sh")
    try:
        import torch
        import trimesh
        from PIL import Image
        from sparc3d import Sparc3DPipeline
    except (ImportError, OSError) as e:
        sys.exit(f"HI3D FAIL: Hi3D's dependencies are missing in this env ({e}) - run setup_hi3d.sh on the NVIDIA machine")
    if not torch.cuda.is_available():
        sys.exit("HI3D FAIL: no CUDA device. Hi3D v1.0 is NVIDIA-only (compute 8.0+, flash-attn, spconv-cu120).")
    coarse = trimesh.load(args.coarse, force="mesh", process=False)
    center, radius = frame(coarse.vertices)
    print(f"HI3D start: {args.resolution}, {args.steps} updates per pass, seed {args.seed}, "
          f"{len(coarse.faces)} coarse faces", flush=True)
    pipeline = Sparc3DPipeline.from_pretrained(args.model, dino_model_id=args.dino_model, clip_model_id=args.clip_model,
                                               local_files_only=args.offline, progress_callback=progress)
    if args.cpu_offload:
        pipeline.enable_sequential_cpu_offload(args.device)
    else:
        pipeline.to(args.device)
    result = pipeline(Image.open(args.image), coarse, resolution=args.resolution,
                      num_inference_steps=args.steps, seed=args.seed)
    mesh = result.mesh
    mesh.vertices = restore_frame(mesh.vertices, center, radius)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    mesh.export(args.output)
    report = {
        "status": "refined",
        "model": args.model,
        "dino_model": args.dino_model,
        "clip_model": args.clip_model,
        "image": os.path.abspath(args.image),
        "coarse": os.path.abspath(args.coarse),
        "output": os.path.abspath(args.output),
        "resolution": args.resolution,
        "steps": args.steps,
        "seed": args.seed,
        "cpu_offload": args.cpu_offload,
        "coarse_faces": len(coarse.faces),
        "faces": len(mesh.faces),
        "vertices": len(mesh.vertices),
        "frame": {"center": [float(c) for c in center], "radius": radius},   # the coarse mesh's, restored on the output
        "cuda_device": torch.cuda.get_device_name(0),
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.splitext(args.output)[0] + ".report.json", "w") as stream:
        json.dump(report, stream, indent=1)
    print("HI3D OK", args.output, flush=True)


if __name__ == "__main__":
    main()
