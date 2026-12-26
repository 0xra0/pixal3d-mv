"""Image-conditioned Ideogram 4.6 Dev multiview generation for a reference object.

Uses the installed Qwen3-VL-8B vision tower as image conditioning (via
FL_QwenImageEditStrength with no VAE reference latents) so rotated views keep
the exact helmet design instead of drifting from text-only prompts.

Usage:
  python3 dev/ideogram_multiview.py vampire_dark_lord_helmet \
      output/Ideogram46/vampire_dark_lord_helmet_gray.png 45 90 135 180 225 270 315 \
      --preset quality --seed 2026
"""

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import pa  # noqa: E402

DESC = ("the exact ancient vampire dark lord full-face helmet: monumental medieval gothic design, "
        "blackened forged steel plates, intricate antique gold filigree, angular intimidating visor, "
        "elegant swept-back horns integrated into the helmet shell, subtle bat-wing motifs, "
        "deep crimson gemstone embedded in the forehead, realistic metal thickness, "
        "eye openings and cheek guards")

ANGLE_CUES = {
    45: ("Three-quarter front-left view, NOT a front view. The helmet is rotated 45 degrees to the viewer's right: "
         "the left horn is closer and larger, the right horn is farther away and foreshortened; the crimson diamond "
         "forehead gem is off-center toward the right; the left cheek guard is broad and fully visible while the right "
         "cheek guard is foreshortened; the left eye opening is wide, the right eye opening is partly occluded by the "
         "central brow point; the right side of the dome recedes in depth."),
    90: ("Exact left side profile, NOT a front or three-quarter view. Only one horn is visible, sweeping backward in "
         "profile; the crimson forehead gem is hidden on the far side; one eye slit and one cheek guard are seen "
         "edge-on; the angular visor projects forward in silhouette; the gothic dome sweeps back, revealing the "
         "hollow lower rim and realistic metal wall thickness."),
    135: ("Three-quarter rear-left view, NOT a front view. The back of the dome and the backs of both swept-back horns "
          "dominate; the crimson gem and eye openings are not visible; the cheek guards are seen from behind at an "
          "angle; the open hollow helmet interior and thick lower rim are clearly visible."),
    180: ("Exact rear view, NOT a front view. Symmetric back of the gothic blackened-steel dome with both horns "
          "sweeping outward and curving away from the viewer; no visor, no eye openings, no forehead gem visible; "
          "the rear lower rim and dark hollow interior are visible from slightly below."),
    225: ("Three-quarter rear-right view, NOT a front view. The back of the dome and the backs of both swept-back horns "
          "dominate; the crimson gem and eye openings are not visible; the right cheek guard is closer and the left "
          "cheek guard is foreshortened; the open hollow helmet interior and thick lower rim are clearly visible."),
    270: ("Exact right side profile, NOT a front or three-quarter view. Only one horn is visible, sweeping backward in "
          "profile; the crimson forehead gem is hidden on the far side; one eye slit and one cheek guard are seen "
          "edge-on; the angular visor projects forward in silhouette; the gothic dome sweeps back, revealing the "
          "hollow lower rim and realistic metal wall thickness."),
    315: ("Three-quarter front-right view, NOT a front view. The helmet is rotated 45 degrees to the viewer's left: "
          "the right horn is closer and larger, the left horn is farther away and foreshortened; the crimson diamond "
          "forehead gem is off-center toward the left; the right cheek guard is broad and fully visible while the left "
          "cheek guard is foreshortened; the right eye opening is wide, the left eye opening is partly occluded by the "
          "central brow point; the left side of the dome recedes in depth."),
}

ANGLE_PROMPT = (
    "Generate a precise orthographic {angle}-degree rotated view of the exact helmet from the reference image. "
    "{cue} "
    "Preserve the original helmet design, identical horn curvature, proportions, blackened steel plates, "
    "antique gold filigree, bat-wing ornaments, crimson forehead gemstone, metal thickness, eye openings "
    "and cheek guards. Rotate the entire helmet around its vertical axis by exactly {angle} degrees; the camera "
    "is stationary, the helmet turns, with consistent object scale and camera elevation. "
    "Physically coherent three-dimensional geometry, realistic hollow helmet interior, uniform diffuse studio "
    "lighting, solid neutral gray background, generous empty margins around the entire object. "
    "No redesign, no additional ornaments, no new horns, no character, no checkerboard pattern, no text, no pedestal."
)

TOP_BOTTOM_PROMPT = (
    "Generate a precise orthographic {where} view of the exact helmet from the reference image. "
    "Preserve the original helmet design, identical horn curvature, proportions, blackened steel plates, "
    "antique gold filigree, bat-wing ornaments, crimson forehead gemstone, metal thickness, eye openings "
    "and cheek guards. Maintain consistent object scale. Physically coherent three-dimensional geometry, "
    "realistic hollow helmet interior and visible metal wall thickness, uniform diffuse studio lighting, "
    "solid neutral gray background, generous empty margins around the entire object. "
    "No redesign, no additional ornaments, no new horns, no character, no checkerboard pattern, no text, no pedestal."
)

EXTRA_PROMPT = (
    "Generate a precise orthographic {angle} view of the exact helmet from the reference image. "
    "Preserve the original helmet design, identical horn curvature, proportions, blackened steel plates, "
    "antique gold filigree, bat-wing ornaments, crimson forehead gemstone, metal thickness, eye openings "
    "and cheek guards. Maintain consistent object scale and camera elevation. Physically coherent "
    "three-dimensional geometry, realistic hollow helmet interior, uniform diffuse studio lighting, "
    "solid neutral gray background, generous empty margins around the entire object. "
    "No redesign, no additional ornaments, no new horns, no character, no checkerboard pattern, no text, no pedestal."
)


def build(name, image, angle, seed, preset, size, steps=None, unet=None, prompt=None):
    p = pa.wf("ideogram46_t2i.json")
    dst = f"pa_{name}_ref.png"
    shutil.copy(image, os.path.join(pa.COMFY, "input", dst))
    p["14"] = {"class_type": "LoadImage", "inputs": {"image": dst}}
    p["4"] = {
        "class_type": "FL_QwenImageEditStrength",
        "inputs": {
            "clip": ["2", 0],
            "prompt": prompt or ANGLE_PROMPT.format(angle=angle),
            "image1": ["14", 0],
            "interpolation_method": "weighted_sum",
        },
    }
    p["7"]["inputs"]["noise_seed"] = int(seed)
    pst, mu, std = pa.IDEOGRAM_PRESETS[preset]
    p["10"]["inputs"]["steps"] = int(steps) if steps is not None else pst
    p["10"]["inputs"]["mu"] = mu
    p["10"]["inputs"]["std"] = std
    for nid in ("9", "10"):
        p[nid]["inputs"]["width"] = int(size)
        p[nid]["inputs"]["height"] = int(size)
    if unet:
        p["1"]["inputs"]["unet_name"] = unet
    p["13"]["inputs"]["filename_prefix"] = f"Ideogram46/{name}_{angle:03d}"
    return p


def run_robust(p, stage="ideo"):
    """pa.run with retries on transient /history timeouts during long quality runs."""
    pa.prepare_stage(stage)
    req = urllib.request.Request(pa.URL + "/prompt", json.dumps({"prompt": p}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req, timeout=30))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(5)
        try:
            h = json.load(urllib.request.urlopen(f"{pa.URL}/history/{pid}", timeout=30))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
            if time.time() - t0 > pa.MAX_WAIT:
                raise
            print(f"\r  poll retry ({type(e).__name__}) {time.time() - t0:.0f}s", end="", flush=True)
            continue
        if pid in h:
            break
        elapsed = time.time() - t0
        if elapsed > pa.MAX_WAIT:
            sys.exit(f"no result after {elapsed:.0f}s for {pid}")
        print(f"\r  running {elapsed:.0f}s", end="", flush=True)
    st = h[pid]["status"]
    print(f"\r  {st.get('status_str')} in {time.time() - t0:.0f}s", flush=True)
    for m in st.get("messages", []):
        if m[0] == "execution_error":
            sys.exit(json.dumps(m[1])[:2000])
    files = []
    for o in h[pid]["outputs"].values():
        for k in ("images", "3d", "result"):
            for it in o.get(k) or []:
                if isinstance(it, dict) and "filename" in it:
                    files.append(os.path.join(pa.COMFY, it.get("type", "output"), it.get("subfolder", ""), it["filename"]))
    for f in files:
        print("  ->", f)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("image")
    ap.add_argument("angles", nargs="+", help="yaw angles in degrees, or 'top' / 'bottom'")
    ap.add_argument("--preset", default="quality", choices=list(pa.IDEOGRAM_PRESETS))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--unet", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    out_dir = a.out_dir or os.path.join(ROOT, "output", "Ideogram46", a.name + "_views")
    os.makedirs(out_dir, exist_ok=True)
    for spec in a.angles:
        special = spec.lower() in ("top", "bottom")
        angle = 0 if special else int(spec)
        seed = a.seed + (997 if spec.lower() == "top" else 998 if spec.lower() == "bottom" else angle)
        prompt = (TOP_BOTTOM_PROMPT.format(where=spec.lower() + "-down")
                  if special else ANGLE_PROMPT.format(angle=angle, cue=ANGLE_CUES[angle]))
        label = spec.lower() if special else f"{angle:03d}"
        print(f"=== view {label} | seed {seed} | {a.preset} {a.steps or pa.IDEOGRAM_PRESETS[a.preset][0]} steps", flush=True)
        p = build(a.name, a.image, angle, seed, a.preset, a.size, a.steps, a.unet, prompt)
        p["13"]["inputs"]["filename_prefix"] = f"Ideogram46/{a.name}_{label}"
        files = run_robust(p, "ideo")
        pngs = [f for f in files if f.endswith(".png")]
        if not pngs:
            sys.exit(f"no PNG for view {label}")
        out = os.path.join(out_dir, f"view_{label}.png")
        shutil.copy2(pngs[-1], out)
        print("  saved:", out, flush=True)


if __name__ == "__main__":
    main()
