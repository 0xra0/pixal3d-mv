#!/usr/bin/env python3
"""Compare the A-F Phase 5.1 isolation runs against the A reference."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dev" / "d3dv3"))
from compare_phase4 import (deviation, performance, scene_for, sdf_comparison,  # noqa: E402
                            shared_views, topology)


def mesh_metrics(mesh):
    base = topology(mesh)
    faces = mesh.faces
    vertices = mesh.vertices
    edges = mesh.edges
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    areas = mesh.area_faces
    adjacency = mesh.face_adjacency
    normals = mesh.face_normals
    cosine = np.einsum("ij,ij->i", normals[adjacency[:, 0]], normals[adjacency[:, 1]])
    base.update({
        "degenerate_faces": int((areas < 1e-12).sum()),
        "normal_consistency_fraction": float((cosine > 0).mean()) if len(cosine) else None,
        "edge_length_percentiles": np.percentile(lengths, [10, 50, 90, 99]).tolist(),
        "face_area_percentiles": np.percentile(areas, [10, 50, 90, 99]).tolist(),
    })
    return base


def compare(reference, candidate, image, output, samples, matrix_dir):
    paths = [matrix_dir / reference, matrix_dir / candidate]
    manifests = [json.loads((p / "run.json").read_text()) for p in paths]
    for key in ("geometry_sha256", "image_sha256", "cached_1024"):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Unpaired inputs on {key}")
    timings = [json.loads((p / "timings.json").read_text()) for p in paths]
    meshes = [trimesh.load(p / "mesh.glb", force="mesh", process=False) for p in paths]
    bounds = np.stack([np.min([m.bounds[0] for m in meshes], axis=0),
                       np.max([m.bounds[1] for m in meshes], axis=0)])
    diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
    scenes = [scene_for(m) for m in meshes]
    report = {
        "reference": reference, "candidate": candidate,
        "variant": manifests[1].get("variant"),
        "performance": {"reference": performance(timings[0], paths[0]),
                        "candidate": performance(timings[1], paths[1])},
        "topology": {"reference": mesh_metrics(meshes[0]), "candidate": mesh_metrics(meshes[1])},
        "surface_deviation": {
            "reference_to_candidate": deviation(meshes[0], scenes[1], samples, diagonal),
            "candidate_to_reference": deviation(meshes[1], scenes[0], samples, diagonal),
        },
        "silhouettes": shared_views(scenes, bounds, 640, image, output),
        "bbox_diagonal": diagonal,
    }
    sdfs = [p / "sdf.pt" for p in paths]
    if all(p.is_file() for p in sdfs):
        report["sdf"] = sdf_comparison(*sdfs)
    if 512 in [stage["resolution"] for stage in timings[0]["stages"]]:
        stage512 = [p / "mesh_stage512.glb" for p in paths]
        if all(p.is_file() for p in stage512):
            left, right = (trimesh.load(p, force="mesh", process=False) for p in stage512)
            report["stage_512"] = {"reference": mesh_metrics(left), "candidate": mesh_metrics(right),
                                   "vertices_equal": np.array_equal(left.vertices, right.vertices),
                                   "faces_equal": np.array_equal(left.faces, right.faces)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help=".benchmarks/.../matrix.json")
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=50_000)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    reference = next(name for name in matrix if name.startswith("A-"))
    reports = {}
    for name in sorted(matrix):
        if name == reference:
            continue
        print(f"comparing {reference} -> {name}", flush=True)
        reports[name] = compare(reference, name, args.image,
                                args.output.parent / f"phase51-{reference}-vs-{name}.png",
                                args.samples, args.matrix.parent)
    args.output.write_text(json.dumps({"reference": reference, "comparisons": reports}, indent=2) + "\n")


if __name__ == "__main__":
    main()
