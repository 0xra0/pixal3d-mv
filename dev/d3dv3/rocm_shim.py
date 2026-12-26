"""Pure-PyTorch fallbacks for the CUDA extensions used by Direct3D-V3 on ROCm.

Provides:
  voxelize(...)            drop-in for cudavoxelize.voxelize
  fill_hole_cuda1(...)     drop-in for fillhole_cpp.fill_hole_cuda1 (ear clipping)

Both match the CUDA semantics; see cudavoxelize_torch.py for the voxelizer notes.
"""
import torch

try:
    from .cudavoxelize_torch import (  # noqa: F401
        voxelize, voxelize_patches, voxelize_bitset, backend_report,
    )
except ImportError:  # standalone import
    from cudavoxelize_torch import (  # noqa: F401
        voxelize, voxelize_patches, voxelize_bitset, backend_report,
    )


def _boundary_loops(boundary_edges):
    """Chain directed boundary edges into closed loops. Returns list of index lists."""
    nxt = {}
    for a, b in boundary_edges.tolist():
        nxt[int(a)] = int(b)
    loops = []
    seen = set()
    for start in nxt:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        cur = nxt[start]
        while cur != start and cur not in seen and cur in nxt:
            loop.append(cur)
            seen.add(cur)
            cur = nxt[cur]
        if len(loop) >= 3 and cur == start:
            loops.append(loop)
    return loops


def _triangulate_loop_earclip(loop, verts2d):
    """Ear-clip a simple polygon; ``loop`` holds global ids, ``verts2d`` the
    projected 2D coords of the loop vertices in the same order ([n, 2])."""
    idx = list(range(len(loop)))  # local positions into loop/verts2d
    n = len(idx)
    if n < 3:
        return []
    # Reflect the projection if needed so the original winding stays intact.
    area2 = 0.0
    for i in range(n):
        x1, y1 = verts2d[idx[i]]
        x2, y2 = verts2d[idx[(i + 1) % n]]
        area2 += x1 * y2 - x2 * y1
    if area2 < 0:
        verts2d = verts2d.copy()
        verts2d[:, 1] *= -1
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        clipped = False
        m = len(idx)
        for i in range(m):
            a, b, c = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            ax, ay = verts2d[a]; bx, by = verts2d[b]; cx, cy = verts2d[c]
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1e-12:
                continue  # reflex or degenerate
            # any other vertex inside (a,b,c)?
            bad = False
            for j in idx:
                if j in (a, b, c):
                    continue
                px, py = verts2d[j]
                d1 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                d2 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
                d3 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
                if d1 >= -1e-12 and d2 >= -1e-12 and d3 >= -1e-12:
                    bad = True
                    break
            if not bad:
                tris.append((loop[a], loop[b], loop[c]))
                idx.remove(b)
                clipped = True
                break
        if not clipped:
            break  # degenerate loop; bail out with a fan
    if len(idx) >= 3:
        for k in range(1, len(idx) - 1):
            tris.append((loop[idx[0]], loop[idx[k]], loop[idx[k + 1]]))
    return tris


def fill_hole_cuda1(vertices, faces, boundary_edges, unique_edges, *, max_edge_length=None):
    """Triangulate the boundary loops of the mesh given its boundary half-edges.

    Matches the CUDA extension's contract: returns [M, 3] int32 new faces on CPU.
    """
    v = vertices.detach().cpu().double().numpy()
    be = boundary_edges.detach().cpu().int().numpy()
    loops = _boundary_loops(be)
    out = []
    for loop in loops:
        pts = v[loop]                                    # [n, 3]
        # best-fit plane via SVD for a stable 2D projection
        center = pts.mean(axis=0)
        q = pts - center
        _, _, vh = __import__("numpy").linalg.svd(q, full_matrices=False)
        basis = vh[:2]                                   # two in-plane axes
        verts2d = q @ basis.T
        triangles = _triangulate_loop_earclip(loop, verts2d)
        if max_edge_length is not None and triangles:
            corners = v[triangles, :]
            edges = corners - corners[:, [1, 2, 0], :]
            if (edges**2).sum(axis=2).max() > max_edge_length**2:
                continue
        out.extend(triangles)
    if not out:
        return torch.zeros(0, 3, dtype=torch.int32, device="cpu")
    return torch.tensor(out, dtype=torch.int32, device="cpu")
