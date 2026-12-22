#!/usr/bin/env python3
"""Compare latents, exported PBR textures and timing for the MatLat benchmark pair."""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
import trimesh


def differences(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Array dimensions differ: {left.shape}, {right.shape}")
    left, right = left.astype(np.float32), right.astype(np.float32)
    delta = np.abs(left - right)
    return {"shape": list(delta.shape), "mean_abs": float(delta.mean()), "max_abs": float(delta.max()),
            "rmse": float(np.sqrt((delta ** 2).mean())), "exact_fraction": float((delta == 0).mean())}


def read_run(directory):
    profile = json.loads((directory / "profile.json").read_text())
    settings = json.loads((directory / "result/run.json").read_text())
    scene = trimesh.load(directory / "result" / settings["glb"], force="scene", process=False)
    latent = torch.load(directory / "latents.pt", map_location="cpu", weights_only=True).float().numpy()
    return settings, profile, scene, latent


def compare(a, b):
    run_a, profile_a, mesh_a, latent_a = read_run(a)
    run_b, profile_b, mesh_b, latent_b = read_run(b)
    keys = ("prompt", "negative", "steps", "guidance", "seed", "precision", "uv_size", "inpaint_size")
    if (any(run_a[key] != run_b[key] for key in keys)
            or profile_a["input_mesh_sha256"] != profile_b["input_mesh_sha256"]
            or profile_a["hardware"] != profile_b["hardware"]):
        raise ValueError("MatLat inputs, inference settings or hardware differ")
    if len(mesh_a.geometry) != len(mesh_b.geometry):
        raise ValueError("Exported GLBs have different primitive counts")
    geometry, textures = [], []
    for left, right in zip(mesh_a.geometry.values(), mesh_b.geometry.values()):
        geometry.append({
            "vertices_equal": bool(np.array_equal(left.vertices, right.vertices)),
            "faces_equal": bool(np.array_equal(left.faces, right.faces)),
            "uv_equal": bool(np.array_equal(left.visual.uv, right.visual.uv)),
        })
        for name in ("baseColorTexture", "metallicRoughnessTexture"):
            tex_a = getattr(left.visual.material, name)
            tex_b = getattr(right.visual.material, name)
            if tex_a is not None and tex_b is not None:
                textures.append({"map": name, **differences(np.array(tex_a), np.array(tex_b))})
            elif tex_a is not tex_b:
                raise ValueError(f"Only one GLB contains {name}")
    finite = [int((~np.isfinite(array)).sum()) for array in (latent_a, latent_b)]
    perf = []
    for profile in (profile_a, profile_b):
        steps = profile["forward_seconds"]
        perf.append({
            "transformer_step_seconds": steps,
            "steady_step_median_seconds": statistics.median(steps[1:] or steps),
            **{key: profile[key] for key in (
                "wall_seconds", "setup_transformer_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "max_rss_kib"
            )},
        })
    return {
        "settings": {key: run_a[key] for key in keys},
        "baseline_performance": perf[0], "candidate_performance": perf[1],
        "nonfinite_latents": finite,
        "latent_difference": differences(latent_a, latent_b) if finite == [0, 0] else None,
        "geometry": geometry, "textures": textures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.control, args.candidate), indent=2) + "\n")


if __name__ == "__main__":
    main()
