# BEN3 on ROCm gfx1030

BEN3 (Background Erase Network, PramaLLC) — DINOv3-ViT-B/16 encoder + DPT head that
predicts three candidate foreground masks and a classifier that scores them.
Installed as the stock `ComfyUI-BEN3` node pack (visualbruno; **no local patch
needed** — commit `git`-clean), weights `PramaLLC/BEN3/ben3.pth` (0.46 GB) in
`models/BEN3/`. Wired as `pa.py cutout <name> [image.png]` ->
`input/<name>_cutout.png` (RGBA), workflow `workflows/ben3_cutout.json`.

## Why it matters here

BiRefNet (the segmenter inside VecShape/Direct3D-V3 and a common ComfyUI default)
is **broken on gfx1030**: NaN under fp16, degenerate masks in fp32, and
nondeterministic across identical GPU runs (CPU fp32 is perfect; see
`dev/D3DV3_ROCM.md`). BEN3 works on this GPU and fills the background-removal
role for everything that needs RGBA inputs (Direct3D-V3 refinement, VecShape,
`asset`, photobash clean-up).

## Quality (objective, vs known ground truth)

Lantern views with trusted alpha channels (`input/lantern_views/*.png`), model at
1024², best hypothesis, IoU of predicted mask vs alpha>0:

| view  | fp32 IoU | fp16 IoU |
|-------|----------|----------|
| front | 0.940    | 0.944    |
| left  | 0.853    | 0.853    |
| back  | 0.940    | 0.940    |
| right | 0.840    | 0.840    |

Through the actual ComfyUI server API on a hard test case (lantern composited on
random-noise background, `dev/d3dv3/test_ben3_server.py`): **IoU 0.926**.

## gfx1030 requirements (both are load-bearing)

1. **fp32, not fp16.** fp16 matches fp32 on IoU but is *nondeterministic* on some
   inputs (the lantern front view: rerun-diff 0.90). The model is tiny (0.46 GB),
   so fp32 costs nothing. `ben3_cutout.json` pins `"precision": "fp32"`.
2. **`MIOPEN_FIND_MODE=3`** (exported in `launch_comfy_qwen.sh`). With MIOpen's
   default find mode the DPT head's convolutions are silently corrupted: the
   *first* call per shape is exact (matches CPU to 1e-5), the *cached* algo is
   wrong by up to 3.37 and varies per process — the front view's mask
   disintegrates (IoU 0.25, rerun-diff 0.64-0.99) while the other three views
   stay perfect. `MIOPEN_FIND_MODE=3` (fast find) makes every view 0.84–0.94 IoU
   and rerun-identical. `MIOPEN_FIND_MODE=1` and
   `MIOPEN_DEBUG_DISABLE_FIND_DB=1` do **not** fix it. (BiRefNet stays broken
   even with FIND_MODE=3 — its failure is a different, still-open bug.)

## Diagnostics

- `dev/d3dv3/test_ben3.py [fp32|fp16]` — mask IoU vs alpha for the four lantern
  views, with a rerun-determinism check per view.
- `dev/d3dv3/test_ben3_server.py` — end-to-end ComfyUI API test: composite a
  known-alpha cutout onto a noise background, run the nodes, IoU the mask.
