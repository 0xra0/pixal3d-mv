"""Silhouette IoU: rendered mesh views vs the reference image foreground.

Objective stand-in for visual QA: render each mesh front/left/back/right with the
same orthographic camera, extract the object silhouette (background is uniform),
crop+resize both to a common box and compute IoU against the reference view.
"""
import sys
import numpy as np
from PIL import Image

REF = "/mnt/ssd/ComfyUI/input/lantern_views/front.png"

def ref_mask(path=REF):
    rgba = Image.open(path).convert("RGBA")
    im = np.asarray(rgba).astype(np.float32) / 255.0
    # The pipeline views are RGBA alpha renders. The brass lantern is dark, so
    # brightness thresholding drops most of it; alpha is the foreground mask.
    fg = im[..., 3] > 0.5
    ys, xs = fg.nonzero()
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    fg = fg[y0:y1 + 1, x0:x1 + 1]
    return fg

def render_mask(path):
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    # uniform 0.749 Workbench background; object pixels differ
    obj = (np.abs(im - 0.749).max(axis=2) > 0.08)
    ys, xs = obj.nonzero()
    if len(ys) == 0:
        return None
    obj = obj[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return obj

def iou(a, b, size=256):
    ai = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((size, size))) > 127
    bi = np.asarray(Image.fromarray((b * 255).astype(np.uint8)).resize((size, size))) > 127
    return float((ai & bi).sum()) / float((ai | bi).sum())

if __name__ == "__main__":
    rm = ref_mask()
    print(f"reference front mask: {rm.shape}, coverage {rm.mean():.2f}")
    for tag in sys.argv[1:]:
        best = {}
        for view in ("front", "left", "back", "right"):
            try:
                m = render_mask(f"/mnt/sata/projects/pixal3d-mv/dev/hi3d_cmp/{tag}_{view}.png")
            except FileNotFoundError:
                continue
            if m is None:
                continue
            best[view] = iou(rm, m)
        print(f"{tag:10s}: " + "  ".join(f"{v}={s:.3f}" for v, s in best.items()) +
              f"   best={max(best.values()):.3f}")
