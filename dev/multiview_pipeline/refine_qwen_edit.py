"""Geometry-preserving view refinement using Qwen-Image-Edit-2511 (reference latent).

Unlike Ideogram 4.6's vision-prompt-only conditioning, Qwen-Image-Edit-2511
encodes the anchor render into the latent/image-reference path
(TextEncodeQwenImageEditPlus + FluxKontextMultiReferenceLatentMethod + VAEEncode),
so the output stays aligned to the anchor render geometry.

Uses the official 4-step Lightning LoRA on the local Q3_K_M GGUF model.
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_client import COMFY_ROOT, queue_prompt, wait_for, upload_input
from validate_views import validate_dir

ROOT = Path("/mnt/sata/projects/pixal3d-mv")
OUT = ROOT / "output/Multiview/helmet"

PROMPT = (
    "Photorealistic production asset render of the exact ancient vampire dark lord full-face helmet "
    "in this image. Keep the EXACT same camera angle, pose, silhouette, framing, proportions, horn shape "
    "and placement, visor/eye openings, cheek guards, ornament layout and object boundaries. Only refine "
    "materials and surface detail: blackened forged steel plates, intricate antique gold filigree, bat-wing "
    "motifs, deep crimson forehead gemstone, realistic metal thickness, fine micro-scratches, crisp studio "
    "lighting on a solid medium-gray background. No rotation, no redesign, no added or moved features, no "
    "checkerboard, no text, no pedestal."
)
NEG = "blurry, low quality, artifacts, checkerboard background, text, watermark, extra horns, rotated, deformed, changed design, cropped"


def build_workflow(image_name: str, prefix: str, seed: int, steps: int = 4,
                   cfg: float = 1.0, lora: bool = True):
    p = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-edit-2511-Q3_K_M.gguf"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["4", 0]}},
        "6": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["2", 0], "prompt": PROMPT, "vae": ["3", 0], "image1": ["5", 0]}},
        "7": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["2", 0], "prompt": NEG, "vae": ["3", 0], "image1": ["5", 0]}},
        "8": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["6", 0], "reference_latents_method": "index_timestep_zero"}},
        "9": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["7", 0], "reference_latents_method": "index_timestep_zero"}},
        "10": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "11": {"class_type": "CFGNorm", "inputs": {"model": ["10", 0], "strength": 1.0}},
        "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["3", 0]}},
        "13": {"class_type": "KSampler", "inputs": {"model": ["11", 0], "seed": int(seed), "steps": int(steps),
                                                     "cfg": float(cfg), "sampler_name": "euler", "scheduler": "simple",
                                                     "positive": ["8", 0], "negative": ["9", 0], "latent_image": ["12", 0], "denoise": 1.0}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}},
    }
    if lora:
        p["16"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0],
            "lora_name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
            "strength_model": 1.0}}
        p["10"]["inputs"]["model"] = ["16", 0]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-dir", default=str(OUT / "anchor"))
    ap.add_argument("--out-dir", default=str(OUT / "refined_qwen"))
    ap.add_argument("--labels", default="000,090,180,270")
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--no-lora", action="store_true")
    a = ap.parse_args()
    anchor_dir = Path(a.anchor_dir)
    out_dir = Path(a.out_dir); views_dir = out_dir / "views"; views_dir.mkdir(parents=True, exist_ok=True)
    labels = a.labels.split(",")
    status = {"labels": labels, "runs": [], "steps": a.steps, "cfg": a.cfg, "lora": not a.no_lora}
    for lab in labels:
        src = anchor_dir / "preview" / f"view_{lab}.png"
        if not src.exists():
            src = anchor_dir / "rgb" / f"view_{lab}.png"
        img_name = upload_input(src, f"mv_helmet/qwen_ref_{lab}.png")
        wf = build_workflow(img_name, f"Multiview/helmet/refined_qwen/q_{lab}",
                            a.seed_base + (int(lab) if lab.isdigit() else 0), a.steps, a.cfg, not a.no_lora)
        t0 = time.time()
        pid = queue_prompt(wf)
        print(f"[qwen] {lab} queued {pid}", flush=True)
        try:
            h = wait_for(pid, timeout_s=1800)
            files = []
            for o in h.get("outputs", {}).values():
                for it in o.get("images", []):
                    files.append(it.get("filename") if not it.get("subfolder") else f"{it['subfolder']}/{it['filename']}")
            pngs = [COMFY_ROOT / "output" / f for f in files]
            pngs = [p for p in pngs if p.exists()]
            if not pngs:
                # fallback glob
                pngs = sorted((COMFY_ROOT / "output/Multiview/helmet/refined_qwen").glob(f"q_{lab}_*.png"))
            if not pngs:
                raise RuntimeError(f"no output for {lab}; history={h}")
            shutil.copy2(max(pngs, key=lambda p: p.stat().st_mtime), views_dir / f"view_{lab}.png")
            status["runs"].append({"label": lab, "prompt_id": pid, "wall_s": time.time() - t0, "image": str(views_dir / f"view_{lab}.png")})
            print(f"[qwen] {lab} done in {time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            status["runs"].append({"label": lab, "prompt_id": pid, "error": str(e)})
            print(f"[qwen] {lab} FAILED: {e}", flush=True)
    (out_dir / "qwen_status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
