"""Generate geometry-anchor candidates from the front reference image."""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_client import COMFY_ROOT, run_and_collect, make_single_view_workflow, upload_input

OUT = Path("/mnt/sata/projects/pixal3d-mv/output/Multiview/helmet")


def resolve_output(path_or_rel: str) -> Path:
    p = Path(path_or_rel)
    if p.is_absolute():
        return p
    return COMFY_ROOT / "output" / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, choices=["pixal3d", "trellis2"])
    ap.add_argument("--image", default="/mnt/sata/projects/pixal3d-mv/output/Ideogram46/vampire_dark_lord_helmet_cutout.png")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pipeline-type", default=None)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--texture", action="store_true", default=True)
    ap.add_argument("--no-texture", dest="texture", action="store_false")
    ap.add_argument("--face-num", type=int, default=300000)
    args = ap.parse_args()

    img_name = upload_input(args.image, "mv_helmet/front_cutout.png")
    if args.candidate == "pixal3d":
        model_name = "Pixal3D-GGUF"
        pipeline_type = args.pipeline_type or "1536_cascade"
    else:
        model_name = "TRELLIS.2-4B"
        pipeline_type = args.pipeline_type or "1024_cascade"
    prefix = f"Multiview/helmet/candidates/{args.candidate}_s{args.seed}"
    prompt = make_single_view_workflow(
        front_name := img_name, model_name=model_name, seed=args.seed,
        prefix=prefix, pipeline_type=pipeline_type,
        sparse_steps=args.steps, shape_steps=args.steps, texture_steps=args.steps,
        texture_size=2048, target_face_num=args.face_num,
        generate_texture_slat=args.texture,
    )
    t0 = time.time()
    res = run_and_collect(prompt, OUT / "logs", args.candidate, timeout_s=14400)
    elapsed = time.time() - t0
    glbs = []
    for f in res["files"]:
        fp = resolve_output(f)
        if fp.suffix.lower() == ".glb" and fp.exists():
            glbs.append(fp)
    if not glbs:
        # search newest exported glb matching prefix
        cand = sorted((COMFY_ROOT / "output" / "Multiview/helmet/candidates").glob(f"{args.candidate}_s{args.seed}*.glb"))
        glbs = cand
    if not glbs:
        raise RuntimeError(f"no GLB produced, files={res['files']}")
    src = max(glbs, key=lambda p: p.stat().st_mtime)
    dst = OUT / "candidates" / f"{args.candidate}_s{args.seed}.glb"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    meta = {
        "candidate": args.candidate, "model": model_name, "pipeline_type": pipeline_type,
        "seed": args.seed, "image": args.image, "source_glb": str(src),
        "glb": str(dst), "wall_s": elapsed, "prompt_id": res["prompt_id"],
        "texture": args.texture, "face_num": args.face_num,
    }
    (OUT / "candidates" / f"{args.candidate}_s{args.seed}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
