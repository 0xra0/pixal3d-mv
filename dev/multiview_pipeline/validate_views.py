"""Automated multi-view consistency validation for geometry-anchored views.

Metrics implemented:
  * silhouette IoU against anchor geometry mask (direct canvas and bbox-normalized)
  * framing / proportion metrics (bbox, area ratio, aspect, centroid)
  * occlusion-aware landmark visibility (crimson gem, gold trim, dark steel palette)
  * cross-view camera / front-rear duplication detection (SIFT foreground matching)
  * optional independent monocular depth consistency via MoGe (depth correlation)
  * material / palette statistics
  * per-view accept/reject decision with reasons
"""
from __future__ import annotations
import argparse, json, os, sys, math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage

# --- segmentation -----------------------------------------------------------

def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(bool)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == idx


def fill_holes(mask: np.ndarray) -> np.ndarray:
    ff = (mask.astype(np.uint8) * 255)
    h, w = ff.shape
    pad = cv2.copyMakeBorder(ff, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = pad.copy()
    maskff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, maskff, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return (ff | holes) > 127


def _rembg_mask(rgb: np.ndarray) -> np.ndarray | None:
    try:
        os.environ.setdefault("U2NET_HOME", "/mnt/ssd/ComfyUI/models/background_removal")
        from rembg import remove, new_session
        pil = Image.fromarray(rgb)
        out = remove(pil, session=new_session("isnet-general-use", providers=["CPUExecutionProvider"]),
                     only_mask=True, post_process_mask=True)
        return np.asarray(out) > 127
    except Exception:
        return None


def _uniform_bg_mask(rgb: np.ndarray) -> np.ndarray | None:
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float32)
    # Background palette sampled from a 6 px border.
    border = np.concatenate([arr[:6].reshape(-1, 3), arr[-6:].reshape(-1, 3),
                             arr[:, :6].reshape(-1, 3), arr[:, -6:].reshape(-1, 3)], axis=0)
    med = np.median(border, axis=0)
    # distance to median background color OR nearest of 2 border cluster centers
    # (handles checkerboards / vertical gradients poorly; fallback triggers later)
    d = np.abs(arr - med).max(axis=2)
    # robust spread of border
    spread = np.percentile(np.abs(border - med).max(axis=1), 90)
    thr = max(16.0, min(60.0, spread * 2.5 + 8.0))
    bg_cand = d < thr
    # connected region from the border
    border_seed = np.zeros((h, w), bool)
    border_seed[0, :] = bg_cand[0, :]; border_seed[-1, :] = bg_cand[-1, :]
    border_seed[:, 0] = bg_cand[:, 0]; border_seed[:, -1] = bg_cand[:, -1]
    bg = ndimage.binary_propagation(border_seed, mask=bg_cand, structure=np.ones((3, 3), bool))
    fg = ~bg
    fg = largest_component(fg)
    fg = fill_holes(fg)
    return fg


def segment_image(path_or_arr, use_rembg_fallback: bool = True) -> np.ndarray:
    if isinstance(path_or_arr, (str, Path)):
        im = Image.open(path_or_arr)
        arr = np.asarray(im)
    else:
        arr = np.asarray(path_or_arr)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        a = arr[..., 3]
        if a.min() < 250 and (a > 127).mean() > 0.01:
            return a > 127
    rgb = arr[..., :3] if arr.ndim == 3 else np.stack([arr] * 3, -1)
    # 1) region-grow uniform/checkerboard-ish background
    fg = _uniform_bg_mask(rgb)
    cov = float(fg.mean())
    if 0.04 <= cov <= 0.72:
        return fg
    # 2) rembg fallback
    if use_rembg_fallback:
        m = _rembg_mask(rgb)
        if m is not None:
            m = fill_holes(largest_component(m))
            if 0.03 <= m.mean() <= 0.8:
                return m
    return fg


# --- feature / color helpers ------------------------------------------------

def red_gem_mask(rgb: np.ndarray, fg: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    r = rgb[..., 0].astype(np.float32); g = rgb[..., 1].astype(np.float32); b = rgb[..., 2].astype(np.float32)
    red = (((h < 14) | (h > 168)) & (s > 0.42) & (v > 0.12) & (r > 1.35 * g) & (r > 1.25 * b))
    return red & fg


def gold_mask(rgb: np.ndarray, fg: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    return ((h >= 12) & (h <= 45) & (s > 0.28) & (v > 0.30)) & fg


def bbox_of(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def mask_metrics(mask: np.ndarray, ref: np.ndarray):
    inter = np.logical_and(mask, ref).sum()
    union = np.logical_or(mask, ref).sum()
    iou = float(inter / union) if union else 0.0
    # bbox-normalized IoU
    bm, br = bbox_of(mask), bbox_of(ref)
    norm_iou = 0.0
    if bm and br:
        cm = mask[bm[1]:bm[3] + 1, bm[0]:bm[2] + 1]
        cr = ref[br[1]:br[3] + 1, br[0]:br[2] + 1]
        cm = cv2.resize(cm.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
        cr = cv2.resize(cr.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
        norm_iou = float(np.logical_and(cm, cr).sum() / max(1, np.logical_or(cm, cr).sum()))
    out = {
        "silhouette_iou": iou,
        "silhouette_iou_bbox_norm": norm_iou,
        "coverage": float(mask.mean()),
        "area_ratio": float(mask.mean() / max(1e-6, ref.mean())),
    }
    if bm and br:
        w, h = bm[2] - bm[0] + 1, bm[3] - bm[1] + 1
        rw, rh = br[2] - br[0] + 1, br[3] - br[1] + 1
        out.update({
            "bbox": [bm[0], bm[1], w, h],
            "ref_bbox": [br[0], br[1], rw, rh],
            "bbox_center_offset_px": [float((bm[0] + bm[2]) / 2 - (br[0] + br[2]) / 2),
                                      float((bm[1] + bm[3]) / 2 - (br[1] + br[3]) / 2)],
            "width_ratio": float(w / max(1, rw)),
            "height_ratio": float(h / max(1, rh)),
            "aspect_ratio": float(w / max(1, h)),
            "ref_aspect_ratio": float(rw / max(1, rh)),
        })
    return out


def foreground_sift(rgb: np.ndarray, fg: np.ndarray, max_side: int = 512):
    gray = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        fg = cv2.resize(fg.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    # suppress background influence on edges
    g = gray.copy()
    g[~fg] = int(np.median(gray[fg])) if fg.any() else 128
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)
    try:
        sift = cv2.SIFT_create(nfeatures=700, contrastThreshold=0.03)
    except Exception:
        return np.zeros((0, 128), np.float32), None
    kp, des = sift.detectAndCompute(g, fg.astype(np.uint8) * 255)
    return des, kp


def sift_match_score(des_a, des_b, kp_a=None, kp_b=None) -> float:
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    try:
        matches = bf.knnMatch(des_a, des_b, k=2)
    except cv2.error:
        return 0.0
    good = []
    for m_n in matches:
        if len(m_n) == 2 and m_n[0].distance < 0.72 * m_n[1].distance:
            good.append(m_n[0])
    return float(len(good) / max(1, min(len(des_a), len(des_b))))



class DinoRunner:
    """DINOv3 ViT-L/16 local embedding for cross-view semantic/camera consistency."""
    def __init__(self):
        self.model = None
        self.tf = None

    def load(self):
        if self.model is not None:
            return
        from transformers import DINOv3ViTModel
        import torch
        from torchvision import transforms
        path = "/mnt/sata/projects/pixal3d-mv/ComfyUI/models/Pixal3D-GGUF/dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m"
        self.model = DINOv3ViTModel.from_pretrained(path)
        self.model.eval()
        self.tf = transforms.transforms.Compose([
            transforms.transforms.Resize((224, 224)),
            transforms.transforms.ToTensor(),
            transforms.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def embed(self, rgb: np.ndarray, mask: np.ndarray):
        self.load()
        import torch
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return np.zeros(1024, dtype=np.float32)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0) * 1.12
        bx0 = int(round(cx - side / 2)); bx1 = int(round(cx + side / 2))
        by0 = int(round(cy - side / 2)); by1 = int(round(cy + side / 2))
        canvas = np.full((max(1, by1 - by0), max(1, bx1 - bx0), 3), 128, dtype=np.uint8)
        sx0, sy0 = max(0, bx0), max(0, by0)
        sx1, sy1 = min(rgb.shape[1], bx1), min(rgb.shape[0], by1)
        if sx1 > sx0 and sy1 > sy0:
            sub = rgb[sy0:sy1, sx0:sx1].copy()
            sm = mask[sy0:sy1, sx0:sx1]
            sub[~sm] = 128
            canvas[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0] = sub
        im = Image.fromarray(canvas.astype(np.uint8))
        t = self.tf(im).unsqueeze(0)
        with torch.no_grad():
            out = self.model(pixel_values=t)
        v = out.last_hidden_state[0, 0].detach().cpu().numpy().astype(np.float32)
        n = np.linalg.norm(v)
        return v / max(n, 1e-9)


# --- optional MoGe depth ----------------------------------------------------

class MogeRunner:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = None

    def load(self):
        if self.model is not None:
            return
        sys.path.insert(0, "/mnt/ssd/ComfyUI/custom_nodes/ComfyUI-Trellis2")
        import torch
        from moge.model import import_model_class_by_version
        cls = import_model_class_by_version("v2")
        model = cls.from_pretrained("/mnt/ssd/ComfyUI/models/Ruicheng/moge-2-vitl/model.pt")
        self.model = model.to(self.device).eval()

    def infer(self, rgb: np.ndarray, size: int = 1024):
        self.load()
        import torch
        im = cv2.resize(rgb[..., :3], (size, size), interpolation=cv2.INTER_AREA)
        t = torch.tensor(im / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        with torch.no_grad():
            out = self.model.infer(t, resolution_level=9)
        depth = out["depth"].detach().cpu().numpy().astype(np.float32)
        mask = out["mask"].detach().cpu().numpy().astype(bool)
        return depth, mask


def depth_consistency(pred_depth: np.ndarray, pred_mask: np.ndarray, ref_depth: np.ndarray,
                      ref_mask: np.ndarray) -> dict:
    # resize pred to ref shape
    H, W = ref_depth.shape
    if pred_depth.shape != (H, W):
        pred_depth = cv2.resize(pred_depth, (W, H), interpolation=cv2.INTER_AREA)
        pred_mask = cv2.resize(pred_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    valid = ref_mask & pred_mask & (ref_depth > 0) & np.isfinite(pred_depth) & (pred_depth > 0)
    if valid.sum() < 500:
        return {"valid_px": int(valid.sum()), "depth_corr": None, "depth_aligned_nmae": None}
    x = pred_depth[valid].astype(np.float64)
    y = ref_depth[valid].astype(np.float64)
    # affine align predicted depth to anchor depth: y ~ a*x + b (positive scale)
    A = np.stack([x, np.ones_like(x)], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    if a <= 0:
        # try scale-shift inverse via correlation sign
        a = float(abs(np.corrcoef(x, y)[0, 1]) * (y.std() / max(1e-9, x.std())))
        b = float(y.mean() - a * x.mean())
    yhat = a * x + b
    corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-9 and y.std() > 1e-9 else 0.0
    nmae = float(np.median(np.abs(yhat - y)) / max(1e-6, y.max() - y.min()))
    return {
        "valid_px": int(valid.sum()),
        "depth_corr": corr,
        "depth_aligned_nmae": nmae,
        "scale": a, "shift": b,
        "pred_mask_iou": float(np.logical_and(pred_mask, ref_mask).sum() / max(1, np.logical_or(pred_mask, ref_mask).sum())),
    }


# --- main validation --------------------------------------------------------

def validate_dir(views_dir, anchor_dir, labels=None, cameras_json=None,
                 orig_front_mask_path=None, with_moge=False, moge_device="cpu",
                 thresholds=None, with_dino=True) -> dict:
    views_dir = Path(views_dir); anchor_dir = Path(anchor_dir)
    if labels is None:
        labels = [p.stem.replace("view_", "") for p in sorted((views_dir).glob("view_*.png"))]
    if cameras_json is None:
        cameras_json = anchor_dir / "cameras.json"
    cams = json.load(open(cameras_json)) if Path(cameras_json).exists() else {}
    thr = {
        "silhouette_iou": 0.80,
        "silhouette_iou_bbox_norm": 0.82,
        "bbox_center_offset_px": 90.0,
        "area_ratio_min": 0.70, "area_ratio_max": 1.40,
        "depth_corr": 0.45,
        "depth_nmae_max": 0.22,
        "rear_gem_leak_max": 0.004,
        "duplicate_sift_margin": 0.10,
        "duplicate_sift_ratio": 1.6,
        "duplicate_min_score": 0.10,
        "dino_duplicate_margin": 0.025,
        "dino_mismatch_margin": 0.035,
    }
    if thresholds:
        thr.update(thresholds)

    dino = DinoRunner() if with_dino else None
    moge = MogeRunner(moge_device) if with_moge else None
    # anchor passes
    anchor_views = {}
    for lab in labels:
        rgbp = anchor_dir / "rgb" / f"view_{lab}.png"
        maskp = anchor_dir / "mask" / f"view_{lab}.npy"
        depp = anchor_dir / "depth" / f"view_{lab}.npy"
        if not rgbp.exists() or not maskp.exists():
            continue
        rgba = np.asarray(Image.open(rgbp).convert("RGBA"))
        rgb = rgba[..., :3]
        amask = np.load(maskp).astype(bool)
        adepth = np.load(depp) if depp.exists() else None
        anchor_views[lab] = {
            "rgb": rgb, "mask": amask, "depth": adepth,
            "red": red_gem_mask(rgb, amask),
            "gold": gold_mask(rgb, amask),
            "sift": foreground_sift(rgb, amask),
            "hsv_mean": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[amask].mean(axis=0).tolist() if amask.any() else None,
        }
        if dino is not None:
            anchor_views[lab]["dino"] = dino.embed(rgb, amask)

    orig_front = None
    if orig_front_mask_path and Path(orig_front_mask_path).exists():
        orig_front = segment_image(orig_front_mask_path)

    out = {"views_dir": str(views_dir), "anchor_dir": str(anchor_dir),
           "thresholds": thr, "views": {}, "summary": {}}
    reasons_all = {}
    for lab in labels:
        paths = [views_dir / f"view_{lab}.png", views_dir / f"{lab}.png"]
        p = next((q for q in paths if q.exists()), None)
        if p is None:
            out["views"][lab] = {"exists": False, "passed": False, "reasons": ["missing_image"]}
            continue
        rgba = np.asarray(Image.open(p).convert("RGBA"))
        rgb = rgba[..., :3]
        mask = segment_image(rgba)
        ref = anchor_views.get(lab)
        if ref is None:
            out["views"][lab] = {"exists": True, "passed": False, "reasons": ["missing_anchor_view"]}
            continue
        v = {"exists": True, "path": str(p), "segmentation_coverage": float(mask.mean())}
        mask_eval = mask
        if mask.shape != ref["mask"].shape:
            mask_eval = cv2.resize(mask.astype(np.uint8), (ref["mask"].shape[1], ref["mask"].shape[0]),
                                   interpolation=cv2.INTER_NEAREST) > 0
        v.update(mask_metrics(mask_eval, ref["mask"]))

        # landmark / palette
        rim = red_gem_mask(rgb, mask)
        gim = gold_mask(rgb, mask)
        v["red_area_frac"] = float(rim.sum() / max(1, mask.sum()))
        v["red_area_frac_full"] = float(rim.mean())
        v["anchor_red_area_frac_full"] = float(ref["red"].mean())
        v["gold_area_frac"] = float(gim.sum() / max(1, mask.sum()))
        v["anchor_gold_area_frac"] = float(ref["gold"].sum() / max(1, ref["mask"].sum()))
        v["mean_rgb"] = rgb[mask].mean(axis=0).tolist() if mask.any() else None
        if rim.sum() > 10 and ref["red"].sum() > 10:
            cy, cx = np.where(rim)
            ry, rx = np.where(ref["red"])
            v["red_centroid_offset_px"] = [float(cx.mean() - rx.mean()), float(cy.mean() - ry.mean())]
        else:
            v["red_centroid_offset_px"] = None

        # cross-view duplication / camera identity via SIFT
        des = foreground_sift(rgb, mask)[0]
        sims = {}
        for alab, av in anchor_views.items():
            sims[alab] = sift_match_score(des, av["sift"][0], None, av["sift"][1])
        v["sift_scores"] = {k: round(float(s), 4) for k, s in sims.items()}
        best_lab = max(sims, key=sims.get) if sims else None
        v["best_anchor_match"] = best_lab
        v["expected_anchor_sift"] = float(sims.get(lab, 0.0))
        v["best_sift_score"] = float(sims.get(best_lab, 0.0)) if best_lab else 0.0
        if dino is not None:
            dv = dino.embed(rgb, mask)
            dsims = {alab: float(np.dot(dv, av["dino"])) for alab, av in anchor_views.items() if "dino" in av}
            v["dino_scores"] = {k: round(float(x), 4) for k, x in dsims.items()}
            d_best = max(dsims, key=dsims.get) if dsims else None
            v["best_dino_match"] = d_best
            v["expected_dino"] = float(dsims.get(lab, 0.0))
            v["best_dino"] = float(dsims.get(d_best, 0.0)) if d_best else 0.0
            v["dino_margin"] = float(v["best_dino"] - v["expected_dino"])
            if dsims:
                order = sorted(dsims, key=lambda k: -dsims[k])
                v["expected_dino_rank"] = int(order.index(lab) + 1) if lab in order else None
        else:
            d_best = best_lab
            v["best_dino_match"] = None
            v["dino_margin"] = 0.0
        # front duplication: rear/side view matches front anchor far better than its own
        rear_like = lab in ("135", "180", "225")
        near_front = best_lab in ("000", "045", "315", "270", "090")
        near_front_d = d_best in ("000", "045", "315", "270", "090")
        if dino is not None:
            v["front_duplicate_flag"] = bool(
                rear_like and near_front_d and
                v["dino_margin"] >= thr["dino_duplicate_margin"] and
                v["expected_dino_rank"] is not None and v["expected_dino_rank"] > 2)
            # camera mismatch: strong preference for a non-adjacent anchor view
            adj_ok = {
                "000": {"000", "045", "315", "270", "090"},
                "045": {"000", "045", "090", "315"},
                "090": {"000", "045", "090", "135", "270"},
                "135": {"045", "090", "135", "180", "225"},
                "180": {"135", "180", "225"},
                "225": {"135", "180", "225", "270", "315"},
                "270": {"090", "180", "225", "270", "315"},
                "315": {"000", "045", "225", "270", "315"},
            }.get(lab, {lab})
            v["dino_match_is_adjacent"] = bool(d_best in adj_ok)
            v["camera_mismatch_flag"] = bool(
                d_best is not None and d_best != lab and d_best not in adj_ok and
                v["dino_margin"] >= thr["dino_mismatch_margin"])
        else:
            v["front_duplicate_flag"] = bool(
                rear_like and near_front and
                v["best_sift_score"] >= thr["duplicate_min_score"] and
                v["best_sift_score"] >= thr["duplicate_sift_ratio"] * max(v["expected_anchor_sift"], 0.015) and
                v["best_sift_score"] - v["expected_anchor_sift"] >= thr["duplicate_sift_margin"])
            v["camera_mismatch_flag"] = bool(
                best_lab is not None and best_lab != lab and
                v["best_sift_score"] >= 0.16 and
                v["best_sift_score"] >= 1.8 * max(v["expected_anchor_sift"], 0.015))

        # rear gem leak: if anchor has no gem visible but generated rear view shows one
        rear_views = ("135", "180", "225")
        if lab in rear_views:
            v["rear_gem_leak"] = float(rim.mean())
            v["rear_gem_leak_flag"] = bool(v["rear_gem_leak"] > thr["rear_gem_leak_max"])
        else:
            v["rear_gem_leak_flag"] = False

        # independent front-reference silhouette check for view 0
        if lab == "000" and orig_front is not None:
            v["orig_front_bbox_norm_iou"] = mask_metrics(mask, orig_front)["silhouette_iou_bbox_norm"]

        # optional MoGe depth
        if moge is not None and ref["depth"] is not None:
            pd, pm = moge.infer(rgb)
            v.update({"moge": depth_consistency(pd, pm, ref["depth"], ref["mask"])})
        else:
            v["moge"] = None

        # decision
        reasons = []
        if v["silhouette_iou"] < thr["silhouette_iou"]:
            reasons.append(f"silhouette_iou<{thr['silhouette_iou']}")
        if v["silhouette_iou_bbox_norm"] < thr["silhouette_iou_bbox_norm"]:
            reasons.append(f"silhouette_iou_bbox_norm<{thr['silhouette_iou_bbox_norm']}")
        off = v.get("bbox_center_offset_px", [0, 0])
        if max(abs(off[0]), abs(off[1])) > thr["bbox_center_offset_px"]:
            reasons.append("bbox_center_offset")
        if not (thr["area_ratio_min"] <= v["area_ratio"] <= thr["area_ratio_max"]):
            reasons.append("area_ratio_out_of_range")
        if v.get("front_duplicate_flag"):
            reasons.append("front_duplication_or_wrong_camera")
        if v.get("camera_mismatch_flag"):
            reasons.append("camera_mismatch")
        if v.get("rear_gem_leak_flag"):
            reasons.append("rear_gem_leakage")
        if v.get("moge") and v["moge"].get("depth_corr") is not None:
            if v["moge"]["depth_corr"] < thr["depth_corr"]:
                reasons.append(f"depth_corr<{thr['depth_corr']}")
            if v["moge"].get("depth_aligned_nmae") is not None and v["moge"]["depth_aligned_nmae"] > thr["depth_nmae_max"]:
                reasons.append(f"depth_nmae>{thr['depth_nmae_max']}")
        v["reasons"] = reasons
        v["passed"] = len(reasons) == 0
        if lab == "000" and orig_front is not None:
            # independent evidence note (not part of hard gate)
            v["independent_front_note"] = {"orig_front_bbox_norm_iou": v["orig_front_bbox_norm_iou"]}
        out["views"][lab] = v
        reasons_all[lab] = reasons
        print(f"[validate] {lab}: iou={v['silhouette_iou']:.3f} norm={v['silhouette_iou_bbox_norm']:.3f} "
              f"best={best_lab}:{v['best_sift_score']:.2f} pass={v['passed']} {reasons}", flush=True)

    passed = [l for l, v in out["views"].items() if v.get("passed")]
    failed = [l for l, v in out["views"].items() if not v.get("passed")]
    ious = [v.get("silhouette_iou", 0.0) for v in out["views"].values() if "silhouette_iou" in v]
    norms = [v.get("silhouette_iou_bbox_norm", 0.0) for v in out["views"].values() if "silhouette_iou_bbox_norm" in v]
    out["summary"] = {
        "n_views": len(out["views"]),
        "n_passed": len(passed), "n_failed": len(failed),
        "passed_labels": passed, "failed_labels": failed,
        "mean_silhouette_iou": float(np.mean(ious)) if ious else None,
        "mean_silhouette_iou_bbox_norm": float(np.mean(norms)) if norms else None,
        "min_silhouette_iou": float(np.min(ious)) if ious else None,
        "front_duplication_labels": [l for l, v in out["views"].items() if v.get("front_duplicate_flag")],
        "rear_gem_leak_labels": [l for l, v in out["views"].items() if v.get("rear_gem_leak_flag")],
        "all_passed": len(failed) == 0 and len(out["views"]) > 0,
    }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--anchor-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--orig-front", default=None)
    ap.add_argument("--moge", action="store_true")
    ap.add_argument("--moge-device", default="cpu")
    ap.add_argument("--no-dino", action="store_true")
    a = ap.parse_args()
    labels = a.labels.split(",") if a.labels else None
    rep = validate_dir(a.views_dir, a.anchor_dir, labels=labels,
                       orig_front_mask_path=a.orig_front, with_moge=a.moge,
                       moge_device=a.moge_device, with_dino=not a.no_dino)
    out = a.out or str(Path(a.views_dir) / "validation.json")
    Path(out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep["summary"], indent=2))
