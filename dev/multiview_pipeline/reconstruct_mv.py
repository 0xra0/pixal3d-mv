"""Queue a Pixal3D MultiView reconstruction from 4 RGBA views (official 4-view node)."""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_client import COMFY_ROOT, make_mv_workflow, run_and_collect, upload_input

OUT = Path("/mnt/sata/projects/pixal3d-mv/output/Multiview/helmet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--views-dir", required=True, help="directory with front.png/right.png/back.png/left.png")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pipeline-type", default="1536_cascade")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--face-num", type=int, default=300000)
    ap.add_argument("--out-glb", default=None)
    ap.add_argument("--no-texture", action="store_true")
    a = ap.parse_args()
    vd = Path(a.views_dir)
    img_names = {}
    for key in ("front", "right", "back", "left"):
        p = vd / f"{key}.png"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        img_names[key] = upload_input(p, f"mv_helmet/{a.tag}_{key}.png")
    prefix = f"Multiview/helmet/recon/{a.tag}"
    prompt = make_mv_workflow(
        front_name=img_names["front"], right_name=img_names["right"],
        back_name=img_names["back"], left_name=img_names["left"],
        seed=a.seed, prefix=prefix, pipeline_type=a.pipeline_type,
        sparse_steps=a.steps, shape_steps=a.steps, texture_steps=a.steps,
        target_face_num=a.face_num, generate_texture_slat=not a.no_texture,
    )
    t0 = time.time()
    res = run_and_collect(prompt, OUT / "logs", a.tag, timeout_s=14400)
    wall = time.time() - t0
    glbs = []
    for f in res["files"]:
        fp = Path(f) if Path(f).is_absolute() else (COMFY_ROOT / "output" / f)
        if fp.suffix.lower() == ".glb" and fp.exists():
            glbs.append(fp)
    if not glbs:
        cand = sorted((COMFY_ROOT / "output/Multiview/helmet/recon").glob(f"{a.tag}*.glb"))
        glbs = cand
    if not glbs:
        raise RuntimeError(f"no GLB produced; files={res['files']}")
    src = max(glbs, key=lambda p: p.stat().st_mtime)
    out_dir = OUT / "recon"; out_dir.mkdir(parents=True, exist_ok=True)
    dst = Path(a.out_glb) if a.out_glb else out_dir / f"{a.tag}.glb"
    shutil.copy2(src, dst)
    meta = {"tag": a.tag, "views_dir": str(vd), "seed": a.seed, "pipeline_type": a.pipeline_type,
            "steps": a.steps, "face_num": a.face_num, "texture": not a.no_texture,
            "glb": str(dst), "source_glb": str(src), "wall_s": wall,
            "prompt_id": res["prompt_id"], "files": res["files"]}
    (out_dir / f"{a.tag}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
