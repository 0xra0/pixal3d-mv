#!/usr/bin/env python3
"""Compare paired Direct3D-V3 SDFs and GLBs in their shared coordinate frame."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from PIL import Image
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from silhouette_iou import iou, ref_mask  # noqa: E402


def sdf_errors(x, y):
    err = np.abs(x - y)
    return dict(max_abs=float(err.max()), mean_abs=float(err.mean()),
                p95_abs=float(np.percentile(err, 95)), rmse=float(np.sqrt(np.mean(err ** 2))),
                exactly_equal_fraction=float((x == y).mean()),
                sign_flip_fraction=float(((x < 0) != (y < 0)).mean()))


def coordinate_rows(coords):
    array = coords.contiguous().numpy()
    return array.view(np.dtype((np.void, array.dtype.itemsize * array.shape[1]))).ravel()


def sdf_comparison(baseline, candidate):
    left = torch.load(baseline, map_location="cpu", weights_only=True)
    right = torch.load(candidate, map_location="cpu", weights_only=True)
    aligned = torch.equal(left["coords"], right["coords"])
    x, y = (item["sdf"].float().numpy() for item in (left, right))
    finite = np.isfinite(x), np.isfinite(y)
    report = {"coordinates_equal": aligned, "baseline_nonfinite": int((~finite[0]).sum()),
              "candidate_nonfinite": int((~finite[1]).sum()),
              "baseline_nan": int(np.isnan(x).sum()), "candidate_nan": int(np.isnan(y).sum()),
              "baseline_inf": int(np.isinf(x).sum()), "candidate_inf": int(np.isinf(y).sum())}
    if aligned and x.shape == y.shape and x.size and all(mask.all() for mask in finite):
        report.update(sdf_errors(x, y))
    elif not aligned:
        a, b = (coordinate_rows(item["coords"].to(torch.int64)) for item in (left, right))
        shared, left_indices, right_indices = np.intersect1d(a, b, return_indices=True)
        report["patch_counts"] = {"baseline": len(a), "candidate": len(b), "shared": len(shared)}
        if len(shared) and x.shape[1:] == y.shape[1:] and all(mask.all() for mask in finite):
            report["shared_patch_errors"] = sdf_errors(x[left_indices], y[right_indices])
    return report


def performance(timing, directory):
    stage = timing["stages"][-1]
    resolution = stage["resolution"]
    per_stage = {}
    for item in timing["stages"]:
        size = item["resolution"]
        stamps = timing["stage_steps"][str(size)]
        latencies = [second - first for first, second in zip(stamps, stamps[1:])]
        per_stage[size] = {
            "wall_seconds": item["wall_seconds"],
            "step_seconds": latencies,
            "steady_step_median_seconds": statistics.median(latencies[1:] or latencies),
            "peak_allocated_vram_bytes": item["peak_vram_allocated_bytes"],
            "peak_reserved_vram_bytes": item["peak_vram_reserved_bytes"],
            "tokens": item["tokens"],
        }
    stages = {size: item["wall_seconds"] for size, item in per_stage.items()}
    steps = per_stage[resolution]["step_seconds"]
    process_wall = json.loads((directory / "run.json").read_text())["wall_seconds"]
    with (directory / "telemetry.jsonl").open() as stream:
        samples = [json.loads(line) for line in stream]
    device_peak = max((sample.get("vram_used_bytes", 0) for sample in samples), default=0)
    process_swap = max((sample.get("process", {}).get("VmSwap", 0) for sample in samples), default=0)
    return {"wall_seconds": timing["wall_seconds"], "process_wall_seconds": process_wall,
            "stage_seconds": stage["wall_seconds"],
            "model_load_seconds": timing["events"]["model_load"],
            "per_stage_seconds": stages, "per_stage": per_stage, "cascade_stages_seconds": sum(stages.values()),
            "sampling_seconds": timing["gpu_kernel_ms"][f"stage_{resolution}_denoising"][0] / 1000,
            "first_step_seconds": steps[0], "steady_step_median_seconds": per_stage[resolution]["steady_step_median_seconds"],
            "step_seconds": steps,
            "stage_peak_vram_bytes": stage["peak_vram_allocated_bytes"],
            "run_peak_vram_bytes": max(s["peak_vram_allocated_bytes"] for s in timing["stages"]),
            "sampled_device_vram_peak_bytes": device_peak,
            "run_peak_vram_reserved_bytes": max(s["peak_vram_reserved_bytes"] for s in timing["stages"]),
            "max_rss_kib": timing["max_rss_kib"], "sampled_peak_process_swap_kib": process_swap}


def topology(mesh):
    incidence = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    components, labels = connected_components(mesh.edges_sparse.tocsr(), directed=False)
    return {"vertices": len(mesh.vertices), "faces": len(mesh.faces), "euler": int(mesh.euler_number),
            "boundary_edges": int((incidence == 1).sum()), "nonmanifold_edges": int((incidence > 2).sum()),
            "vertex_components": components, "largest_component_vertices": int(np.bincount(labels).max()),
            "watertight": bool(mesh.is_watertight), "bounds": mesh.bounds.tolist(), "area": float(mesh.area)}


def scene_for(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh.vertices, dtype=o3d.core.Dtype.Float32),
                        o3d.core.Tensor(mesh.faces, dtype=o3d.core.Dtype.UInt32))
    return scene


def deviation(source, target, count, bbox_diagonal):
    points, _ = trimesh.sample.sample_surface(source, count, seed=2026)
    distances = target.compute_distance(o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32)).numpy()
    return {"mean": float(distances.mean()), "median": float(np.median(distances)),
            "p95": float(np.percentile(distances, 95)), "p99": float(np.percentile(distances, 99)),
            "max": float(distances.max()), "p95_bbox_fraction": float(np.percentile(distances, 95) / bbox_diagonal)}


def shared_views(scenes, bounds, size, reference_image, output):
    center = bounds.mean(axis=0)
    extent = np.linalg.norm(bounds[1] - bounds[0])
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size - 0.5
    u, v = np.meshgrid(axis * extent, -axis * extent)
    up = np.array([0, 0, 1], dtype=np.float32)
    directions = {"front": [0, -1, 0], "left": [-1, 0, 0], "back": [0, 1, 0], "right": [1, 0, 0]}
    result = {}
    sheet = Image.new("RGB", (4 * size, 2 * size))
    for column, (name, direction) in enumerate(directions.items()):
        outward = np.array(direction, dtype=np.float32)
        right = np.cross(up, outward)
        origin = center + (extent * outward) + u[..., None] * right + v[..., None] * up
        rays = np.concatenate([origin, np.broadcast_to(-outward, origin.shape)], axis=-1)
        rays = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
        masks = []
        for row, scene in enumerate(scenes):
            hit = scene.cast_rays(rays)
            mask = np.isfinite(hit["t_hit"].numpy())
            masks.append(mask)
            normals = hit["primitive_normals"].numpy()
            light = outward * 0.82 + up * 0.45 - right * 0.30
            luminance = (64 + 174 * np.abs(normals @ light)).clip(0, 255).astype(np.uint8)
            luminance[~mask] = 40
            sheet.paste(Image.fromarray(luminance), (column * size, row * size))
        result[name] = {"paired_iou": float((masks[0] & masks[1]).sum() / (masks[0] | masks[1]).sum())}
        if name == "front":
            for label, mask in zip(("baseline", "candidate"), masks):
                ys, xs = mask.nonzero()
                result[name][f"{label}_reference_iou"] = iou(
                    ref_mask(reference_image), mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    sheet.save(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Directory from bench_phase4.py")
    parser.add_argument("candidate", type=Path, help="Directory from bench_phase4.py")
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=50_000)
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()
    pairs = (args.baseline, args.candidate)
    manifests = [json.loads((path / "run.json").read_text()) for path in pairs]
    for key in ("geometry_sha256", "image_sha256", "cached_1024"):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Runs differ on {key}; expected paired inputs")
    with args.image.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifests[0]["image_sha256"]:
            raise ValueError("Reference image differs from the image used by both runs")
    timing = [json.loads((path / "timings.json").read_text()) for path in pairs]
    stage_settings = [[{key: stage.get(key) for key in ("sampling", "resolution", "dtype", "trace_sampling_steps")}
                       for stage in run["stages"]] for run in timing]
    if (timing[0]["seed"] != timing[1]["seed"] or timing[0]["gpu"] != timing[1]["gpu"]
            or stage_settings[0] != stage_settings[1]):
        raise ValueError("Runs must use the same GPU, seed and sampler settings")
    baseline, candidate = (performance(run, path) for run, path in zip(timing, pairs))
    meshes = [trimesh.load(path / "mesh.glb", force="mesh", process=False) for path in pairs]
    topologies = []
    for mesh in meshes:
        topologies.append(topology(mesh))
        mesh._cache.clear()
    scenes = [scene_for(mesh) for mesh in meshes]
    bounds = np.stack([np.min([mesh.bounds[0] for mesh in meshes], axis=0),
                       np.max([mesh.bounds[1] for mesh in meshes], axis=0)])
    bbox = np.linalg.norm(bounds[1] - bounds[0])
    report = {"baseline": str(args.baseline), "candidate": str(args.candidate), "seed": timing[0]["seed"],
              "geometry_sha256": manifests[0]["geometry_sha256"], "samples_per_surface": args.samples,
              "baseline_performance": baseline, "candidate_performance": candidate,
              "speedup": {key: baseline[key] / candidate[key] for key in
                          ("wall_seconds", "process_wall_seconds", "cascade_stages_seconds", "stage_seconds", "sampling_seconds",
                           "steady_step_median_seconds")},
              "baseline_topology": topologies[0], "candidate_topology": topologies[1],
              "bbox_diagonal": bbox,
              "surface_deviation": {"baseline_to_candidate": deviation(meshes[0], scenes[1], args.samples, bbox),
                                    "candidate_to_baseline": deviation(meshes[1], scenes[0], args.samples, bbox)},
              "silhouettes": shared_views(scenes, bounds, args.size, args.image, args.output.with_suffix(".png"))}
    sdfs = [path / "sdf.pt" for path in pairs]
    if all(path.is_file() for path in sdfs):
        report["sdf"] = sdf_comparison(*sdfs)
    report["artifact_sha256"] = {}
    for name in ("mesh.glb", "sdf.pt"):
        paths = [path / name for path in pairs]
        if all(path.is_file() for path in paths):
            hashes = []
            for path in paths:
                with path.open("rb") as stream:
                    hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
            report["artifact_sha256"][name] = {
                "baseline": hashes[0], "candidate": hashes[1], "equal": hashes[0] == hashes[1],
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
