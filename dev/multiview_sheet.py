"""Assemble a turnaround contact sheet and report view scale/background consistency.

Usage: python3 dev/multiview_sheet.py <views_dir> [--out sheet.png]
"""

import argparse
import glob
import os
import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("views_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    labels = ["000", "045", "090", "135", "180", "225", "270", "315", "top", "bottom"]
    files = []
    for lab in labels:
        path = os.path.join(a.views_dir, f"view_{lab}.png")
        if os.path.isfile(path):
            files.append((lab, path))
    if not files:
        raise SystemExit(f"no view_*.png in {a.views_dir}")
    tile = 384
    pad = 12
    cols = 4
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + pad + 24) + pad), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)
    for i, (lab, path) in enumerate(files):
        im = Image.open(path).convert("RGB")
        arr = np.asarray(im)
        bg = np.median(np.concatenate([arr[:8].reshape(-1, 3), arr[-8:].reshape(-1, 3)]), axis=0)
        fg = (np.abs(arr.astype(np.float32) - bg).max(axis=2) > 22)
        ys, xs = np.where(fg)
        if len(xs):
            bbox = (xs.min(), ys.min(), xs.max(), ys.max())
            h, w = bbox[3] - bbox[1] + 1, bbox[2] - bbox[0] + 1
            print(f"{lab:>6}: bg {bg.astype(int).tolist()}  object {w}x{h} ({w/im.width:.2f} x {h/im.height:.2f})")
        im.thumbnail((tile, tile))
        x = pad + (i % cols) * (tile + pad)
        y = pad + (i // cols) * (tile + pad + 24)
        sheet.paste(im, (x, y))
        draw.text((x + 4, y + tile + 4), f"{lab} deg" if lab.isdigit() else lab, fill=(20, 20, 20))
    out = a.out or os.path.join(a.views_dir, "contact_sheet.png")
    sheet.save(out)
    print("sheet:", out)


if __name__ == "__main__":
    main()
