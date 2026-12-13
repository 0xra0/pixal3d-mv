"""Generate AI-free PBR maps with ComfyUI-PBR-Material-Generator, standalone.

Loads the pinned node file in the ComfyUI conda env with a `folder_paths` stub
(its only ComfyUI dependency), runs the tensor math on the given image, and
writes six maps plus a JSON manifest to the output directory. No ComfyUI server
and no model weights are involved; the browser-only Three.js preview is not used.
"""

import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MAPS = ("base_color", "depth", "normal", "roughness", "metalness", "ao")


def load_node(root, temp_dir):
    """Import the pinned node module, stubbing out ComfyUI's folder_paths."""
    stub = types.ModuleType("folder_paths")
    stub.__dict__["get_temp_directory"] = lambda: temp_dir
    sys.modules["folder_paths"] = stub
    path = root / "pbr_material_node.py"
    spec = importlib.util.spec_from_file_location("pbr_material_node", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import PBR node from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FullPBRThreeJSPreview()


def as_tensor(image):
    """RGBA image -> composited-on-white RGB tensor in ComfyUI's NCHW-last layout."""
    im = Image.open(image).convert("RGBA")
    rgba = np.asarray(im, dtype=np.float32) / 255.0
    rgb, a = rgba[..., :3], rgba[..., 3:4]
    rgb = rgb * a + (1.0 - a)  # transparent pixels shouldn't become black depth/metalness
    return torch.from_numpy(rgb[None]).contiguous()


def save(tensor, path):
    arr = tensor[0].detach().cpu().numpy()
    Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)).save(path)


def main(root, image, out, opts):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        # The node's process_and_preview saves six temp PNGs via folder_paths; keep
        # them in a scratch dir so nothing is left in the project root.
        node = load_node(Path(root), temp_dir)
        result = node.process_and_preview(
            as_tensor(image),
            delight_strength=opts["delight"],
            depth_contrast=opts["depth_contrast"],
            depth_smoothness=opts["depth_smooth"],
            invert_depth=opts["invert_depth"],
            normal_strength=opts["normal_strength"],
            normal_blur=opts["normal_blur"],
            detail_mix=opts["detail_mix"],
            invert_normal_y=opts["invert_normal_y"],
            roughness_base=opts["roughness_base"],
            roughness_contrast=opts["roughness_contrast"],
            invert_roughness=opts["invert_roughness"],
            metalness_threshold=opts["metalness_threshold"],
            metalness_strength=opts["metalness_strength"],
            ao_strength=opts["ao_strength"],
            ao_radius=opts["ao_radius"],
        )["result"]

    if len(result) != len(MAPS):
        raise RuntimeError(f"expected {len(MAPS)} maps, got {len(result)}")
    manifest = {"source": str(image), "maps": {}, "options": opts}
    for name, tensor in zip(MAPS, result):
        path = out / f"{name}.png"
        save(tensor, path)
        arr = tensor[0].detach().cpu().numpy()
        manifest["maps"][name] = {"file": str(path), "min": float(arr.min()),
                                  "max": float(arr.max()), "std": float(arr.std())}
        print(f"PBRGen: {name:10s} {path} (std {arr.std():.3f})", flush=True)
    with open(out / "pbrgen.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: pbrgen_runner.py <root> <image> <out>  (options via PBRGEN_OPTS json)")
    main(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(os.environ.get("PBRGEN_OPTS", "{}")))
