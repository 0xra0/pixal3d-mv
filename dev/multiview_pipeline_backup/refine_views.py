"""Geometry-conditioned refinement of anchor renders with Ideogram 4.6 (fast native worker).

Each view uses the deterministic orthographic geometry-anchor RGB render as its
reference image. Ideogram 4.6's installed conditioning is Qwen3-VL vision/text
conditioning (no VAE reference latents, no depth/normal/camera tensor input), so
it is used only for material/detail refinement. Geometry preservation is enforced
by (a) passing the anchor render as reference, and (b) automated validation +
rejection/fallback to the exact anchor render.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_views import validate_dir

ROOT = Path("/mnt/sata/projects/pixal3d-mv")
OUT = ROOT / "output/Multiview/helmet"
PY = "/mnt/ssd/conda-envs/ComfyUI/bin/python3.12"
WORKER = ROOT / "dev/ideogram_bench/persistent_worker.py"

REFINE_PROMPT = (
    "Refine this exact 3D render of the ancient vampire dark lord full-face helmet into a photorealistic "
    "production asset render. Preserve the input image's EXACT pose, camera angle, silhouette, framing, "
    "scale, proportions, horn curvature and placement, visor geometry, eye openings, cheek guards, "
    "ornament layout, and all object boundaries. Enhance ONLY material realism and fine surface detail: "
    "blackened forged steel plates, intricate antique gold filigree, elegant bat-wing motifs, deep crimson "
    "forehead gemstone, realistic metal thickness and micro-scratches. Do NOT rotate, mirror, redesign, "
    "add, remove, or move any feature. Keep the same solid medium-gray background, uniform soft studio "
    "lighting, and generous empty margins. No checkerboard, no text, no pedestal, no character."
)


def prepare_anchor_reference(anchor_dir: Path, label: str, ref_dir: Path) -> Path:
    ref_dir.mkdir(parents=True, exist_ok=True)
    # Prefer the neutral-gray composited preview so color/brightness match the dataset.
    p = anchor_dir / "preview" / f"view_{label}.png"
    if not p.exists():
        rgba = np.asarray(Image.open(anchor_dir / "rgb" / f"view_{label}.png").convert("RGBA"))
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        comp = rgba[..., :3].astype(np.float32) * a + 128.0 * (1.0 - a)
        p = ref_dir / f"anchor_view_{label}.png"
        Image.fromarray(comp.astype(np.uint8)).save(p)
    dst = ref_dir / f"anchor_view_{label}.png"
    if Path(p).resolve() != dst.resolve():
        shutil.copy2(p, dst)
    return dst


def run_worker(requests, run_dir: Path, cache_dir: Path, tag: str):
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    req_path = run_dir / f"{tag}_requests.json"
    req_path.write_text(json.dumps(requests, indent=2))
    cmd = [
        PY, str(WORKER), "--requests", str(req_path), "--out-dir", str(run_dir),
        "--cache-dir", str(cache_dir), "--model-dir", "/mnt/ssd/ComfyUI/models",
        "--fused-q8", "--act-mode", "exact", "--fast-attn", "--fast-ops",
        "--decode-vae", "--gpu-vae",
    ]
    log = run_dir / f"{tag}.log"
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    print(f"[refine] worker tag={tag} rc={r.returncode} wall={time.time()-t0:.1f}s log={log}", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"persistent_worker failed rc={r.returncode}; see {log}")
    rep = json.load(open(run_dir / "report.json"))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-dir", default=str(OUT / "anchor"))
    ap.add_argument("--out-dir", default=str(OUT / "refined"))
    ap.add_argument("--labels", default="000,090,180,270")
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--preset", default="quality")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--cache-dir", default="/tmp/opencode/mv_cond_cache")
    ap.add_argument("--prompt-file", default=None)
    a = ap.parse_args()
    anchor_dir = Path(a.anchor_dir); out_dir = Path(a.out_dir)
    labels = a.labels.split(",")
    views_dir = out_dir / "views"; views_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = out_dir / "refs"; ref_dir.mkdir(parents=True, exist_ok=True)
    prompt = open(a.prompt_file).read() if a.prompt_file else REFINE_PROMPT
    cache_dir = Path(a.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)

    status = {"prompt": prompt, "labels": labels, "attempts": {}, "fallbacks": {}, "accepted": {}}
    # Attempt 0
    refs = {lab: prepare_anchor_reference(anchor_dir, lab, ref_dir) for lab in labels}
    reqs = [{"id": f"refine_{lab}_a0", "prompt": prompt, "ref": str(refs[lab]),
             "seed": int(a.seed_base + int(lab) if lab.isdigit() else a.seed_base + 900),
             "preset": a.preset, "steps": a.steps, "size": 1024}
            for lab in labels]
    rep0 = run_worker(reqs, out_dir / "runs" / "attempt0", cache_dir, "attempt0")
    for i, lab in enumerate(labels):
        run = next((r for r in rep0["runs"] if r["request"] == i), None)
        img_out = run.get("image_out") if run else None
        if img_out and Path(img_out).exists():
            shutil.copy2(img_out, views_dir / f"view_{lab}.png")
        status["attempts"].setdefault(lab, []).append({"attempt": 0, "seed": reqs[i]["seed"],
                                                       "image_out": img_out, "ok": bool(img_out)})
    val = validate_dir(views_dir, anchor_dir, labels=labels)
    (out_dir / "validation_attempt0.json").write_text(json.dumps(val, indent=2))
    for lab in labels:
        v = val["views"].get(lab, {})
        if v.get("passed"):
            status["accepted"][lab] = {"source": "ideogram_refined", "attempt": 0, "metrics": v}
        else:
            status["attempts"][lab].append({"validation_attempt0": {"passed": False, "reasons": v.get("reasons")}})

    # Retries for failed views with new seeds (same prompt/reference -> conditioning cache reused)
    pending = [lab for lab in labels if lab not in status["accepted"]]
    for attempt in range(1, a.retries + 1):
        if not pending:
            break
        reqs_r = [{"id": f"refine_{lab}_a{attempt}", "prompt": prompt, "ref": str(refs[lab]),
                   "seed": int(a.seed_base + 137 * attempt + (int(lab) if lab.isdigit() else 900)),
                   "preset": a.preset, "steps": a.steps, "size": 1024}
                  for lab in pending]
        rep = run_worker(reqs_r, out_dir / "runs" / f"attempt{attempt}", cache_dir, f"attempt{attempt}")
        for i, lab in enumerate(pending):
            run = next((r for r in rep["runs"] if r["request"] == i), None)
            img_out = run.get("image_out") if run else None
            status["attempts"].setdefault(lab, []).append({"attempt": attempt, "seed": reqs_r[i]["seed"],
                                                           "image_out": img_out, "ok": bool(img_out)})
            if img_out and Path(img_out).exists():
                shutil.copy2(img_out, views_dir / f"view_{lab}.png")
        val = validate_dir(views_dir, anchor_dir, labels=labels)
        (out_dir / f"validation_attempt{attempt}.json").write_text(json.dumps(val, indent=2))
        still = []
        for lab in pending:
            v = val["views"].get(lab, {})
            if v.get("passed"):
                status["accepted"][lab] = {"source": f"ideogram_refined_attempt{attempt}", "metrics": v}
            else:
                still.append(lab)
                status["attempts"][lab].append({"validation_attempt": attempt, "passed": False, "reasons": v.get("reasons")})
        pending = still

    # Fallback: keep geometry-exact anchor render for rejected views (no geometry loss)
    for lab in pending:
        src = anchor_dir / "preview" / f"view_{lab}.png"
        if not src.exists():
            src = refs[lab]
        shutil.copy2(src, views_dir / f"view_{lab}.png")
        status["fallbacks"][lab] = {"source": "anchor_render_fallback", "reason": "geometry validation failed",
                                    "attempts": status["attempts"].get(lab, [])}
        status["accepted"][lab] = {"source": "anchor_render_fallback"}

    # Final validation on the assembled accepted/fallback view set
    final_val = validate_dir(views_dir, anchor_dir, labels=labels)
    (out_dir / "validation_final.json").write_text(json.dumps(final_val, indent=2))
    status["validation_summary"] = final_val["summary"]
    status["worker_reports"] = [str(out_dir / "runs" / "attempt0" / "report.json")]
    (out_dir / "refinement_status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps({"summary": final_val["summary"], "accepted": {k: v.get("source") for k, v in status["accepted"].items()},
                      "fallbacks": list(status["fallbacks"].keys())}, indent=2))


if __name__ == "__main__":
    main()
