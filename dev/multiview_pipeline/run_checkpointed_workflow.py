"""Run an existing Pixal3D-MV or TRELLIS.2 API workflow with explicit latent reuse."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import time

from comfy_client import COMFY_ROOT, run_and_collect

PIXAL_NODE = "Trellis2MeshWithVoxelMultiViewGeneric_GGUF"
TRELLIS_NODE = "Trellis2MeshWithVoxelGenerator_GGUF"
EXPORT_NODE = "Trellis2ExportMesh_GGUF"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path, help="ComfyUI API workflow JSON")
    parser.add_argument("--mode", choices=("off", "save", "resume"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reuse-cpu-dino", action="store_true")
    parser.add_argument("--preserve-world-frame", action="store_true",
                        help="Export in the decoder frame without bbox scaling or grounding")
    parser.add_argument("--calibrated-output", type=Path,
                        help="Write the Pixal3D-MV GLB with the documented fixed basis conversion")
    parser.add_argument("--comfy-output-dir", type=Path, default=COMFY_ROOT / "output")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if args.mode != "off" and args.checkpoint is None:
        parser.error("--checkpoint is required with save or resume")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag must contain only letters, digits, underscores or hyphens")

    prompt = json.loads(args.prompt.read_text())
    nodes = [node for node in prompt.values() if node["class_type"] in (PIXAL_NODE, TRELLIS_NODE)]
    if len(nodes) != 1:
        parser.error("expected exactly one supported reconstruction node")
    node = nodes[0]
    if args.reuse_cpu_dino and node["class_type"] != PIXAL_NODE:
        parser.error("--reuse-cpu-dino requires the generic Pixal3D-MV node")
    node["inputs"]["latent_checkpoint_mode"] = args.mode
    if args.checkpoint is not None:
        node["inputs"]["latent_checkpoint_path"] = str(args.checkpoint.resolve())
    if node["class_type"] == PIXAL_NODE:
        node["inputs"]["reuse_cpu_dino"] = args.reuse_cpu_dino

    exports = [node for node in prompt.values() if node["class_type"] == EXPORT_NODE]
    if len(exports) != 1:
        parser.error("expected exactly one GLB export node")
    exports[0]["inputs"]["filename_prefix"] = args.tag
    if args.preserve_world_frame:
        exports[0]["inputs"]["preserve_world_frame"] = True
    if args.calibrated_output is not None:
        if node["class_type"] != PIXAL_NODE or not exports[0]["inputs"].get("preserve_world_frame"):
            parser.error("--calibrated-output requires a Pixal3D-MV workflow with world-frame export")
        if args.calibrated_output.exists() or args.calibrated_output.with_suffix(".glb.json").exists():
            parser.error("choose a new calibrated GLB filename")
        if args.calibrated_output.suffix != ".glb":
            parser.error("--calibrated-output must end in .glb")
        existing_glbs = set(args.comfy_output_dir.glob(f"{args.tag}_*.glb"))

    args.log_dir.mkdir(parents=True, exist_ok=True)
    timing_path = args.log_dir / f"{args.tag}.timing.json"
    if (args.log_dir / f"{args.tag}.prompt.json").exists() or timing_path.exists():
        parser.error("choose a new tag to preserve prior run logs")
    started = time.monotonic()
    result = run_and_collect(prompt, args.log_dir, args.tag, timeout_s=14400)
    timing = {"wall_s": time.monotonic() - started, "prompt_id": result["prompt_id"]}
    pipeline_type = node["inputs"]["pipeline_type"]
    timing["requested_pipeline"] = pipeline_type
    timing["requested_neural_resolution"] = int(pipeline_type.split("_", 1)[0])
    if node["class_type"] == PIXAL_NODE:
        specs = json.loads(node["inputs"]["views_json"])
        timing["conditioning_camera_ids"] = [
            spec.get("label", f"v{index}") for index, spec in enumerate(specs)
        ]
    elif not isinstance(node["inputs"].get("image"), list):
        timing["conditioning_input"] = node["inputs"].get("image")
    rasterizer = next((item for item in prompt.values()
                       if item["class_type"] == "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF"), None)
    if rasterizer is not None and rasterizer["inputs"].get("remesh"):
        timing["postprocess_dual_contouring_resolution"] = rasterizer["inputs"]["dual_contouring_resolution"]
    if args.mode != "off":
        import torch

        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        timing["effective_neural_resolution"] = state["effective_resolution"]
        timing["shape_tokens"] = len(state["shape"]["coords"])
        timing["shape_dtype"] = str(state["shape"]["feats"].dtype)
        if state["texture"] is not None:
            timing["texture_tokens"] = len(state["texture"]["coords"])
            timing["texture_dtype"] = str(state["texture"]["feats"].dtype)
    if args.calibrated_output is not None:
        from fix_export_frame import transform_glb

        new_glbs = set(args.comfy_output_dir.glob(f"{args.tag}_*.glb")) - existing_glbs
        if len(new_glbs) != 1:
            raise RuntimeError(f"Expected one new GLB in {args.comfy_output_dir}, found {len(new_glbs)}")
        source = new_glbs.pop()
        transform_glb(str(source), str(args.calibrated_output), source_up="z", flip_axis="x")
        timing["calibrated_glb"] = str(args.calibrated_output.resolve())
    timing_path.write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
