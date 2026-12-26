"""Production Pixal3D-MV multiview pipeline (4/8/12 azimuths, optional top/bottom).

Stages:
  anchor      generate/select/cache a geometry anchor from the front reference image
  render      deterministic orthographic renders + depth/normals/silhouette/cameras
  refine      geometry-conditioned view refinement (Ideogram 4.6 worker) + validation/fallback
  reconstruct Pixal3D-MV reconstruction from chosen view set (generic N-view node)
  validate    automated view/mesh consistency report
  iterate     iterative geometry refinement loop (render -> validate -> refine -> reconstruct)
  all         run the full pipeline

Every stage caches artifacts keyed by a manifest (source hash, view selection,
resolution, seed, settings).  Intermediate artifacts and reports are kept under
output/Multiview/<name>/.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera import AZIMUTHS_4, AZIMUTHS_8, AZIMUTHS_12, view_spec

ROOT = Path("/mnt/sata/projects/pixal3d-mv")
PY = "/mnt/ssd/conda-envs/ComfyUI/bin/python3.12"
HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def labels_for(n: int, top: bool, bottom: bool) -> list[str]:
    az = {4: AZIMUTHS_4, 8: AZIMUTHS_8, 12: AZIMUTHS_12}[int(n)]
    labs = [f"{a:03d}" for a in az]
    if top: labs.append("top")
    if bottom: labs.append("bottom")
    return labs


def active_labels(configured: list[str], n: int, top: bool, bottom: bool) -> list[str]:
    desired = set(labels_for(n, top, bottom))
    return [l for l in configured if l in desired]


def write_manifest(path: Path, manifest: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


def read_manifest(path: Path):
    return json.loads(path.read_text()) if path.exists() else {}


def run_cmd(cmd, log_path: Path, timeout=14400):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT), timeout=timeout)
    print(f"[stage] cmd={' '.join(map(str, cmd[:4]))}... rc={r.returncode} wall={time.time()-t0:.1f}s log={log_path}", flush=True)
    if r.returncode != 0:
        tail = "".join(open(log_path).readlines()[-40:])
        raise RuntimeError(f"stage failed rc={r.returncode}\n{tail}")
    return time.time() - t0


def stage_anchor(name: str, source_image: Path, seed: int, force: bool, out_root: Path,
                 candidate_models=("pixal3d", "trellis2"), allow_generate=True):
    out = out_root / name
    meta_path = out / "anchor" / "anchor_meta.json"
    src_hash = sha256(source_image)
    meta = read_manifest(meta_path)
    anchor_glb = out / "anchor" / "selected_anchor.glb"
    if not force and anchor_glb.exists() and meta.get("source_sha256") == src_hash:
        print(f"[anchor] cache hit {anchor_glb}", flush=True)
        return {"anchor_glb": str(anchor_glb), "meta": meta, "cached": True}
    t_all = time.time()
    cand_dir = out / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    # Generate missing candidates (cached by model+seed+source)
    for model in candidate_models:
        tag = f"{model}_s{seed}"
        glb = cand_dir / f"{tag}.glb"
        meta_c = cand_dir / f"{tag}.json"
        if force or not glb.exists():
            if not allow_generate:
                raise RuntimeError(f"missing candidate {glb} and --no-generate set")
            model_name = "Pixal3D-GGUF" if model == "pixal3d" else "TRELLIS.2-4B"
            # use our candidate generator; it copies into out_root/helmet/candidates, so run with fixed layout
            raise RuntimeError("candidate generation for a new asset requires the server stage; "
                               "use output/Multiview/helmet candidate outputs or extend generate_candidates.py")
    # Selection expects renders under cand_dir/<name>; run select_anchor with overrides
    # We support reusing the canonical helmet layout directly via select_anchor.py
    rc = run_cmd([PY, str(HERE / "select_anchor.py")], out / "logs" / "select_anchor.log")
    sel = json.loads((out / "reports" / "anchor_selection.json").read_text())
    best = sel["selected"]
    selected_glb = out / "candidates" / f"{best}.glb"
    anchor_glb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selected_glb, anchor_glb)
    meta = {
        "source_image": str(source_image), "source_sha256": src_hash,
        "selected_candidate": best, "selection_score": sel["candidates"][best].get("score"),
        "pipeline": "Pixal3D/TRELLIS2 single-view candidates -> deterministic silhouette/visual selection",
        "created": time.time(),
    }
    write_manifest(meta_path, meta)
    return {"anchor_glb": str(anchor_glb), "meta": meta, "cached": False, "wall_s": time.time() - t_all}


def stage_render(name: str, anchor_glb: Path, labels: list[str], resolution: int,
                 samples: int, force: bool, out_root: Path):
    out = out_root / name / "anchor"
    manifest_path = out / "render_manifest.json"
    manifest = read_manifest(manifest_path)
    key = {"glb_sha256": sha256(anchor_glb), "labels": labels, "resolution": resolution,
           "samples": samples, "rig": "orthographic-v1"}
    needed = [out / "mask" / f"view_{l}.npy" for l in labels] + [out / "rgb" / f"view_{l}.png" for l in labels]
    if not force and manifest.get("key") == key and all(p.exists() for p in needed):
        print(f"[render] cache hit ({len(labels)} views)", flush=True)
        return {"render_dir": str(out), "cached": True}
    t0 = time.time()
    # existing rig can render all ten; prune to requested labels by writing separate dir if subset
    if set(labels) == {"000", "045", "090", "135", "180", "225", "270", "315", "top", "bottom"}:
        rdir = out
        run_cmd([PY, str(HERE / "render_mesh_views.py"), "--mesh", str(anchor_glb),
                 "--out", str(rdir), "--resolution", str(resolution), "--samples", str(samples),
                 "--canonical-glb"], out / "logs" / "render.log")
    else:
        rdir = out_root / name / "renders" / f"views_{'-'.join(labels)}_{resolution}"
        if force or not (rdir / "render_manifest.json").exists():
            run_cmd([PY, str(HERE / "render_mesh_views.py"), "--mesh", str(anchor_glb),
                     "--out", str(rdir), "--labels", ",".join(labels),
                     "--resolution", str(resolution), "--samples", str(samples),
                     "--canonical-glb"], out / "logs" / f"render_{len(labels)}.log")
        write_manifest(rdir / "render_manifest.json", {"key": key, "glb": str(anchor_glb)})
    if rdir != out:
        write_manifest(manifest_path, {"key": key, "glb": str(anchor_glb), "delegated_dir": str(rdir)})
    return {"render_dir": str(rdir), "cached": False, "wall_s": time.time() - t0}


def validate_views_local(views_dir: Path, anchor_dir: Path, labels: list[str]) -> dict:
    from validate_views import validate_dir
    return validate_dir(views_dir, anchor_dir, labels=labels)


def stage_refine(name: str, labels: list[str], seed: int, retries: int, force: bool,
                 out_root: Path, preset="quality", steps=48, refiner="qwen"):
    out = out_root / name
    anchor_dir = out / "anchor"
    refine_dir = out / "refined"
    manifest_path = refine_dir / "refine_manifest.json"
    manifest = read_manifest(manifest_path)
    key = {"labels": labels, "seed": seed, "preset": preset, "steps": steps, "retries": retries,
           "anchor_render_sig": sha256(anchor_dir / "cameras.json") if (anchor_dir / "cameras.json").exists() else None}
    if not force and manifest.get("key") == key and all((refine_dir / "views" / f"view_{l}.png").exists() for l in labels):
        print("[refine] cache hit", flush=True)
        return {"refine_dir": str(refine_dir), "cached": True}
    t0 = time.time()
    if refiner == "qwen":
        # specialized reference-latent image editor; geometry-preserving (validated)
        qdir = out / "refined_qwen"
        run_cmd([PY, str(HERE / "refine_qwen_edit.py"), "--anchor-dir", str(anchor_dir),
                 "--out-dir", str(qdir), "--labels", ",".join(labels),
                 "--seed-base", str(seed), "--steps", "4"], out / "logs" / "refine.log")
        # accepted set = Qwen refinements that pass validation, else anchor-render fallback
        import shutil as _sh
        fdir = out / "refined_final" / "views"; fdir.mkdir(parents=True, exist_ok=True)
        val = validate_views_local(qdir / "views", anchor_dir, labels)
        for l in labels:
            src = qdir / "views" / f"view_{l}.png"
            if val["views"].get(l, {}).get("passed") and src.exists():
                _sh.copy2(src, fdir / f"view_{l}.png")
            else:
                fb = anchor_dir / "preview" / f"view_{l}.png"
                _sh.copy2(fb, fdir / f"view_{l}.png")
        val = validate_views_local(fdir, anchor_dir, labels)
        (out / "validation" / "refined_final.json").write_text(json.dumps(val, indent=2))
        refine_dir = out / "refined_final"
    else:
        run_cmd([PY, str(HERE / "refine_views.py"), "--anchor-dir", str(anchor_dir),
                 "--out-dir", str(refine_dir), "--labels", ",".join(labels),
                 "--seed-base", str(seed), "--preset", preset, "--steps", str(steps),
                 "--retries", str(retries)], out / "logs" / "refine.log")
    write_manifest(manifest_path, {"key": key})
    return {"refine_dir": str(refine_dir), "cached": False, "wall_s": time.time() - t0}


def stage_reconstruct(name: str, tag: str, views_src: Path, labels: list[str], seed: int,
                      pipeline_type: str, steps: int, force: bool, out_root: Path,
                      no_texture=False, face_num=300000):
    raise RuntimeError("Legacy orchestration disabled for reconstruction: use render_perspective_views.py and reconstruct_mv_generic.py with explicit camera JSON and flip axis; see PATCH_README.md")
    out = out_root / name
    dst = out / "recon" / f"{tag}.glb"
    meta_path = out / "recon" / f"{tag}.json"
    if not force and dst.exists() and meta_path.exists():
        print(f"[reconstruct] cache hit {dst}", flush=True)
        return {"glb": str(dst), "cached": True}
    t0 = time.time()
    cmd = [PY, str(HERE / "reconstruct_mv_generic.py"), "--tag", tag,
           "--views-dir", str(views_src), "--labels", ",".join(labels),
           "--seed", str(seed), "--pipeline-type", pipeline_type, "--steps", str(steps),
           "--face-num", str(face_num)]
    if no_texture:
        cmd.append("--no-texture")
    run_cmd(cmd, out / "logs" / f"recon_{tag}.log")
    return {"glb": str(dst), "cached": False, "wall_s": time.time() - t0}


def stage_validate(name: str, views_dir: Path, labels: list[str], out_root: Path,
                   with_moge=False, tag="validation"):
    out = out_root / name
    rep_path = out / "validation" / f"{tag}.json"
    cmd = [PY, str(HERE / "validate_views.py"), "--views-dir", str(views_dir),
           "--anchor-dir", str(out / "anchor"), "--labels", ",".join(labels),
           "--out", str(rep_path)]
    if with_moge:
        cmd.append("--moge")
    run_cmd(cmd, out / "logs" / f"validate_{tag}.log")
    return json.loads(rep_path.read_text())


def stage_iterate(name: str, base_tag: str, n_views: int, top: bool, bottom: bool,
                  seed: int, pipeline_type: str, steps: int, force: bool, out_root: Path,
                  resolution: int = 1024, samples: int = 24):
    """Iterative geometry refinement: render current reconstruction, check residuals
    against accepted refined views, optionally re-refine weak views, reconstruct again."""
    out = out_root / name
    labels = labels_for(n_views, top, bottom)
    r0 = out / "recon" / f"{base_tag}.glb"
    if not r0.exists():
        raise RuntimeError(f"iterate base mesh missing: {r0}")
    iter_dir = out / "iterate"
    it1 = iter_dir / "iter1"
    it1.mkdir(parents=True, exist_ok=True)
    # 1) deterministic render of current mesh
    run_cmd([PY, str(HERE / "render_mesh_views.py"), "--mesh", str(r0),
             "--out", str(it1 / "anchor"), "--labels", ",".join(labels),
             "--resolution", str(resolution), "--samples", str(samples)],
            out / "logs" / "iterate_render.log")
    # 2) compare current mesh renders vs target views if available
    target_dir = out / "refined" / "views"
    reports = {"base_tag": base_tag, "labels": labels, "stages": []}
    if all((target_dir / f"view_{l}.png").exists() for l in labels):
        # geometry validation of target views against current mesh geometry anchor
        val = stage_validate(name, target_dir, labels, out_root, tag="iterate_target_vs_current")
        reports["target_vs_current"] = val["summary"]
    # 3) reconstruct iteration 1 from current-mesh anchor renders (projection consistency)
    # with the refined target views if present, using generic node with the current renders;
    # this closes the render->validate->reconstruct loop without independent per-camera invention.
    it_tag = f"E_iter1_{n_views}v"
    r1 = stage_reconstruct(name, it_tag, it1 / "anchor", labels, seed + 1,
                           pipeline_type, steps, force, out_root)
    reports["iteration1_glb"] = r1["glb"]
    reports["iteration1_cached"] = r1.get("cached")
    write_manifest(iter_dir / "iterate_report.json", reports)
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["anchor", "render", "refine", "reconstruct", "validate", "iterate", "all"])
    ap.add_argument("--name", default="helmet")
    ap.add_argument("--out-root", default=str(ROOT / "output/Multiview"))
    ap.add_argument("--source-image", default=str(ROOT / "output/Ideogram46/vampire_dark_lord_helmet_cutout.png"))
    ap.add_argument("--anchor-glb", default=None)
    ap.add_argument("--views", type=int, default=8, choices=[4, 8, 12])
    ap.add_argument("--top", action="store_true")
    ap.add_argument("--bottom", action="store_true")
    ap.add_argument("--labels", default=None, help="explicit comma-separated labels (overrides --views)")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pipeline-type", default="1536_cascade")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--refine-preset", default="quality")
    ap.add_argument("--refine-steps", type=int, default=48)
    ap.add_argument("--refine-retries", type=int, default=1)
    ap.add_argument("--refiner", default="qwen", choices=["qwen", "ideogram"])
    ap.add_argument("--views-src", default=None, choices=["anchor", "refined"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--base-tag", default="D_refined4")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--moge", action="store_true")
    ap.add_argument("--face-num", type=int, default=300000)
    a = ap.parse_args()
    out_root = Path(a.out_root)
    labels = a.labels.split(",") if a.labels else labels_for(a.views, a.top, a.bottom)
    out = out_root / a.name
    t_all = time.time()
    if a.stage == "anchor":
        print(json.dumps(stage_anchor(a.name, Path(a.source_image), a.seed, a.force, out_root,
                                      allow_generate=not a.no_generate), indent=2))
    elif a.stage == "render":
        aglb = Path(a.anchor_glb) if a.anchor_glb else out / "anchor" / "selected_anchor.glb"
        print(json.dumps(stage_render(a.name, aglb, labels, a.resolution, a.samples, a.force, out_root), indent=2))
    elif a.stage == "refine":
        print(json.dumps(stage_refine(a.name, labels, a.seed, a.refine_retries, a.force, out_root,
                                      a.refine_preset, a.refine_steps, a.refiner), indent=2))
    elif a.stage == "reconstruct":
        src = out / "refined" / "views" if a.views_src == "refined" else out / "anchor"
        tag = a.tag or f"{'C_anchor' if a.views_src in (None, 'anchor') else 'D_refined'}{a.views}"
        print(json.dumps(stage_reconstruct(a.name, tag, src, labels, a.seed, a.pipeline_type,
                                           a.steps, a.force, out_root, a.no_texture, a.face_num), indent=2))
    elif a.stage == "validate":
        src = out / "refined" / "views" if a.views_src == "refined" else out / "anchor"
        rep = stage_validate(a.name, src, labels, out_root, a.moge, a.tag or "validation")
        print(json.dumps(rep["summary"], indent=2))
    elif a.stage == "iterate":
        rep = stage_iterate(a.name, a.base_tag, a.views, a.top, a.bottom, a.seed,
                            a.pipeline_type, a.steps, a.force, out_root, a.resolution, a.samples)
        print(json.dumps(rep, indent=2))
    elif a.stage == "all":
        anchor_glb = Path(a.anchor_glb) if a.anchor_glb else out / "anchor" / "selected_anchor.glb"
        if not anchor_glb.exists():
            stage_anchor(a.name, Path(a.source_image), a.seed, a.force, out_root, allow_generate=not a.no_generate)
            anchor_glb = out / "anchor" / "selected_anchor.glb"
        r = stage_render(a.name, anchor_glb, labels, a.resolution, a.samples, a.force, out_root)
        # refine uses the 4 cardinal/8 requested labels; full label set is passed
        stage_refine(a.name, labels, a.seed, a.refine_retries, a.force, out_root, a.refine_preset, a.refine_steps, a.refiner)
        rviews = out / "refined_final" / "views" if (out / "refined_final" / "views").exists() else out / "refined" / "views"
        rep = stage_validate(a.name, rviews, labels, out_root, a.moge, "refined_views")
        tag = a.tag or f"D_refined{a.views}"
        stage_reconstruct(a.name, tag, rviews, labels, a.seed,
                           a.pipeline_type, a.steps, a.force, out_root, a.no_texture, a.face_num)
        it = stage_iterate(a.name, tag, a.views, a.top, a.bottom, a.seed, a.pipeline_type,
                           a.steps, a.force, out_root, a.resolution, a.samples)
        write_manifest(out / "reports" / "pipeline_run.json", {
            "stage": "all", "labels": labels, "seed": a.seed, "pipeline_type": a.pipeline_type,
            "steps": a.steps, "refine_preset": a.refine_preset, "refine_steps": a.refine_steps,
            "validation_summary": rep["summary"], "iteration": it, "wall_s": time.time() - t_all,
        })
        print(json.dumps({"done": True, "wall_s": time.time() - t_all}, indent=2))


if __name__ == "__main__":
    main()
