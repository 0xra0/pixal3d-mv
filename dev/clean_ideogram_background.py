"""Remove Ideogram 4.6's baked transparency checkerboard from a generated PNG.

The checkerboard is a regular two-tone neutral-gray grid; detect it by tile parity
and flood-fill from the border so dark metal details inside the object are preserved.
Writes <stem>_cutout.png (RGBA) and <stem>_gray.png (solid neutral gray RGB).
"""

import sys
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

TILE = 12
LIGHT = np.array([193.0, 193.0, 190.0])
DARK = np.array([168.0, 168.0, 165.0])


def main(src):
    rgb = np.asarray(Image.open(src).convert("RGB"))
    h, w = rgb.shape[:2]
    yy, xx = np.indices((h, w))
    parity = ((xx // TILE) + (yy // TILE)) % 2
    expected = np.where(parity[..., None] == 0, LIGHT, DARK)
    delta = np.abs(rgb.astype(np.float32) - expected).max(axis=2)
    neutral = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16) < 14
    bg_cand = ((delta < 22) & neutral).astype(np.uint8)

    # Reconstruction from the image border through checkerboard-colored pixels.
    border = np.zeros_like(bg_cand, dtype=bool)
    border[0, :] = bg_cand[0, :].astype(bool)
    border[-1, :] = bg_cand[-1, :].astype(bool)
    border[:, 0] = bg_cand[:, 0].astype(bool)
    border[:, -1] = bg_cand[:, -1].astype(bool)
    bg = ndimage.binary_propagation(border, mask=bg_cand.astype(bool),
                                    structure=np.ones((3, 3), bool)).astype(np.uint8) * 255

    # Keep the external silhouette, filling tiny checkerboard-colored holes inside it.
    fg = (bg == 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(fg)
    cv2.drawContours(solid, contours, -1, 255, thickness=cv2.FILLED)
    alpha = cv2.GaussianBlur(solid, (3, 3), 0.6)
    alpha[(solid == 0) & (alpha < 40)] = 0

    cutout = np.dstack([rgb, alpha])
    gray = np.full_like(rgb, 128)
    af = alpha.astype(np.float32)[..., None] / 255.0
    composed = (rgb.astype(np.float32) * af + gray.astype(np.float32) * (1 - af)).astype(np.uint8)

    stem = src.rsplit(".", 1)[0]
    Image.fromarray(cutout).save(f"{stem}_cutout.png")
    Image.fromarray(composed).save(f"{stem}_gray.png")
    print(f"cutout coverage: {(alpha > 127).mean():.3f}")
    print(f"{stem}_cutout.png\n{stem}_gray.png")


if __name__ == "__main__":
    main(sys.argv[1])
