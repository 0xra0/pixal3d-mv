"""Evaluate 5-way image/latent quality for Ideogram 4.6 backend variants.

Usage:
  PYTHONPATH=/tmp/opencode/lpips_pkg python eval_quality.py \
    --runs bf16=dir1,stable=dir2,exact=dir3,row=dir4,hybrid=dir5 \
    --baseline bf16 --out quality_metrics.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim_metric
import torch


def find_pairs(run_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "latent_*.pt"))):
        m = re.search(r"latent_(\d+)\.pt$", p)
        if not m:
            continue
        idx = int(m.group(1))
        imgs = sorted(glob.glob(os.path.join(run_dir, f"image_{idx:02d}_seed*.png")))
        out[idx] = (p, imgs[0] if imgs else None)
    return out


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


def load_latent(path):
    t = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(t, dict) and "samples" in t:
        t = t["samples"]
    return t.float().reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="name=dir,name2=dir2,...")
    ap.add_argument("--baseline", default="bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    runs = {}
    for part in a.runs.split(","):
        name, d = part.split("=", 1)
        runs[name] = d

    lpips_model = None
    if not a.no_lpips:
        import lpips
        lpips_model = lpips.LPIPS(net="alex", verbose=False).to(a.device).eval()

    data = {}
    pairs = {}
    for name, d in runs.items():
        pairs[name] = find_pairs(d)
        data[name] = {}
        for idx, (lat, img) in pairs[name].items():
            rec = {}
            if lat and os.path.isfile(lat):
                rec["latent"] = load_latent(lat)
            if img and os.path.isfile(img):
                rec["image"] = load_rgb(img)
            data[name][idx] = rec

    idxs = sorted(set().union(*[set(pairs[n].keys()) for n in runs]))
    common_idxs = [i for i in idxs if all("image" in data[n].get(i, {}) for n in runs)]
    print(f"[eval] prompts present={len(idxs)} common_with_images={len(common_idxs)}")

    per_prompt = []
    for idx in common_idxs:
        row = {"prompt_index": idx, "variants": {}}
        for name in runs:
            row["variants"][name] = {"vs_baseline": {}}
        base = data[a.baseline][idx]
        for name in runs:
            rec = data[name][idx]
            if name == a.baseline:
                continue
            cmp = row["variants"][name]["vs_baseline"]
            img_a, img_b = rec["image"], base["image"]
            if img_a.shape == img_b.shape:
                cmp["psnr_db"] = psnr(img_a, img_b)
                cmp["ssim"] = float(ssim_metric(img_a, img_b, channel_axis=2, data_range=1.0))
                if lpips_model is not None:
                    ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).to(a.device) * 2 - 1
                    tb = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0).to(a.device) * 2 - 1
                    with torch.inference_mode():
                        cmp["lpips"] = float(lpips_model(ta, tb).item())
            la, lb = rec.get("latent"), base.get("latent")
            if la is not None and lb is not None and la.shape == lb.shape:
                diff = la - lb
                rel = float(diff.norm() / (lb.norm() + 1e-12))
                cmp["latent_rel_l2"] = rel
                cmp["latent_cos"] = float(torch.dot(la, lb) / (la.norm() * lb.norm() + 1e-12))
                cmp["latent_maxabs"] = float(diff.abs().max())
                cmp["latent_rms"] = float(diff.pow(2).mean().sqrt())
        per_prompt.append(row)

    summary = {}
    for name in runs:
        summary[name] = {}
        if name != a.baseline:
            for key in ["psnr_db", "ssim", "lpips", "latent_rel_l2", "latent_cos", "latent_maxabs", "latent_rms"]:
                vals = [row["variants"][name]["vs_baseline"][key]
                        for row in per_prompt if key in row["variants"][name]["vs_baseline"]]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    summary[name][f"{key}_mean"] = float(arr.mean())
                    summary[name][f"{key}_median"] = float(np.median(arr))
                    summary[name][f"{key}_min"] = float(arr.min())
                    summary[name][f"{key}_max"] = float(arr.max())
    # timing metadata
    for name, d in runs.items():
        rp = os.path.join(d, "report.json")
        if os.path.isfile(rp):
            try:
                r = json.load(open(rp))
                runs_meta = r.get("runs", [])
                if runs_meta:
                    summary[name]["step_median_s"] = float(np.median([x.get("step_median_s", 0) for x in runs_meta]))
                    summary[name]["vae_s_mean"] = float(np.mean([x.get("vae_decode_s", 0) for x in runs_meta]))
            except Exception:
                pass
    result = {
        "baseline": a.baseline,
        "num_common_prompts": len(common_idxs),
        "summary": summary,
        "per_prompt": per_prompt,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"num_common_prompts": len(common_idxs), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
