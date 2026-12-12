# SAM 3.1 on the local ROCm ComfyUI rig

[SAM 3.1](https://huggingface.co/Comfy-Org/sam3.1) is Meta's open-vocabulary segment-anything model:
given an image and a short text phrase ("guitar", "cake:2, window:4"), it detects the matching objects and
returns pixel masks. This integration turns a text prompt into an RGBA cutout of the original image
(transparent everywhere except the detected object).

## One-time setup

```bash
./setup_sam31.sh        # downloads sam3.1_multiplex_fp16.safetensors (1.75 GB) into models/checkpoints/
# restart ComfyUI so CheckpointLoaderSimple sees the new checkpoint
```

No custom node pack is needed: the rig's ComfyUI 0.38.0 ships native SAM3 nodes (`SAM3_Detect`) and
detects the `image_model: SAM31` architecture from the checkpoint keys
(`detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight`). The model card's official
workflow uses a subgraph; `workflows/sam31_segment.json` is the equivalent flattened API workflow.

## Usage

```bash
pa.py sam31 guitar path/to/photo.jpg "guitar"
pa.py sam31 cakes photo.jpg "cake:2, window:4" --threshold=0.6 --refine=3
```

Result: `input/<name>_sam31.png` (RGBA; previous result backed up as `.prev`).

- `--threshold N` (default 0.5): detection confidence cutoff; raise it if unrelated regions are selected.
- `--refine N` (default 2): SAM decoder refinement passes on the detector mask; 0 uses the raw detector mask.
- `--ckpt NAME` selects a different SAM3/SAM3.1 checkpoint in `models/checkpoints/`.
- The CLIP text encoder has a 32-token limit. Multiple subjects are separated by commas, and `:N`
  after a phrase limits how many instances are detected — e.g. `cake:2, window:4`.

## Workflow data flow

```
LoadImage ─┬──────────────────────────────────────────────┐
           │                                              │
CheckpointLoaderSimple ─ MODEL ─> SAM3_Detect ─ MASK ─> InvertMask ─> JoinImageWithAlpha ─> SaveImage
                       └ CLIP ─> CLIPTextEncode ─ CONDITIONING ┘        ▲
                                                            original image ┘
```

`SAM3_Detect` returns a mask where 1 = detected object. `JoinImageWithAlpha` inverts its alpha input
internally, so `InvertMask` is applied first to keep the object opaque; this matches Comfy-Org's
official `utility_image_segment_sam3.json` template.

## Notes / limitations

- The checkpoint is fp16. This works on gfx1030 with the same MIOPEN_FIND_MODE=3 env as the rest of
  the rig's launch script; if a mask looks corrupt rather than merely imprecise, check the ComfyUI log.
- No video tracking here — the native `SAM3_VideoTrack`/`SAM3_TrackToMask` nodes are available in the
  same ComfyUI build if you need mask propagation across frames.
- Segmented objects are kept as an RGBA image, not a separate binary mask file. Use the alpha channel
  as the mask in downstream compositing.
