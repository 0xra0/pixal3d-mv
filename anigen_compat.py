"""CPU spatial queries and texture baking for AniGen inference on ROCm."""
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree
import torch


class Neighbors(NamedTuple):
    dists: torch.Tensor
    idx: torch.Tensor
    knn: None = None


def knn_points(p1, p2, K=1, norm=2, return_nn=False):
    """AniGen uses squared L2 distances and indices, with a single sample."""
    if norm != 2 or return_nn:
        raise ValueError("AniGen inference expects L2 indices and distances")
    query, = p1.detach().float().cpu().numpy()
    points, = p2.detach().float().cpu().numpy()
    distance, indices = cKDTree(points).query(query, k=list(range(1, K + 1)), workers=4)
    # PyTorch3D pads missing nearest neighbors with zero.
    missing = indices == len(points)
    indices[missing] = 0
    distance[missing] = 0
    return Neighbors(p1.new_tensor(distance[None] ** 2),
                     torch.as_tensor(indices[None], device=p1.device, dtype=torch.long))


def ball_query(p1, p2, K, radius):
    """Return the first K matches in input order. Unused indices are -1."""
    query, = p1.detach().float().cpu().numpy()
    points, = p2.detach().float().cpu().numpy()
    indices = np.full((len(query), K), -1, dtype=np.int64)
    groups = cKDTree(points).query_ball_point(query, radius, return_sorted=True)
    for i, group in enumerate(groups):
        matches = group[:K]
        indices[i, :len(matches)] = matches
    idx = torch.as_tensor(indices[None], device=p1.device)
    delta = p1[:, :, None] - p2[0, idx.clamp_min(0)]
    return Neighbors(delta.square().sum(-1).masked_fill(idx < 0, 0), idx)


def postprocess_mesh(vertices, faces, simplify, simplify_ratio, fill_holes, verbose):
    import open3d as o3d

    mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.int32)))
    if simplify:
        mesh = mesh.simplify_quadric_decimation(simplify_ratio)
    # VTK shares the input vertex buffer without retaining its owner. Keep
    # mesh alive until both arrays have been copied out of the result.
    result = mesh
    if fill_holes and not mesh.to_legacy().is_edge_manifold(allow_boundary_edges=False):
        result = mesh.fill_holes(hole_size=0.04)
    if verbose:
        print(f"AniGen mesh: {len(faces)} -> {len(result.triangle.indices)} faces")
    return result.vertex.positions.numpy().copy(), result.triangle.indices.numpy().copy()


def _scene(vertices, faces):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.ascontiguousarray(vertices, np.float32), np.ascontiguousarray(faces, np.uint32))
    return scene


def _interpolate(hit, faces, attrs):
    uv = hit["primitive_uvs"].numpy()
    indices = faces[hit["primitive_ids"].numpy()]
    weights = np.column_stack((1 - uv.sum(axis=1), uv))
    return np.einsum("ij,ijk->ik", weights, attrs[indices])


def barycentric_transfer_attributes(src_mesh, src_attrs, dst_vertices):
    scene = _scene(src_mesh.vertices, src_mesh.faces)
    hit = scene.compute_closest_points(np.ascontiguousarray(dst_vertices, np.float32))
    return _interpolate(hit, src_mesh.faces, src_attrs)


def parametrize_mesh(vertices, faces):
    import xatlas

    mapping, indices, uvs = xatlas.parametrize(vertices, faces)
    return vertices[mapping], indices, uvs, mapping


def bake_texture(dense_mesh, colors, vertices, faces, uvs, size):
    """Project each UV texel onto the dense colored surface before decimation."""
    import cv2

    # Trace from above the UV plane. glTF's first image row corresponds to v=1.
    plane = np.column_stack((uvs, np.zeros(len(uvs), np.float32)))
    scene = _scene(plane, faces)
    rays = np.zeros((size, size, 6), np.float32)
    uv = (np.arange(size, dtype=np.float32) + 0.5) / size
    rays[:, :, 0] = uv
    rays[:, :, 1] = uv[::-1, None]
    rays[:, :, 2] = 1
    rays[:, :, 5] = -1
    hit = scene.cast_rays(rays)
    mask = np.isfinite(hit["t_hit"].numpy())
    if not mask.any():
        raise ValueError("No mesh faces covered the UV map")
    covered = {key: hit[key][mask] for key in ("primitive_uvs", "primitive_ids")}
    positions = _interpolate(covered, faces, vertices)
    rgb = barycentric_transfer_attributes(dense_mesh, colors, positions)
    texture = np.zeros((size, size, 3), np.uint8)
    texture[mask] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    return cv2.inpaint(texture, (~mask).astype(np.uint8), 3, cv2.INPAINT_TELEA)
