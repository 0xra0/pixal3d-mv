"""Pure-PyTorch replacement for the cudavoxelize CUDA extension (Direct3D-V3).

The CUDA kernel (third_party/voxelization) marks every grid voxel whose unit cube
intersects a mesh triangle: per triangle it searches an AABB expanded by
(threshold + 1) cells and runs a 13-axis separating-axis test per candidate cube.
Because the SAT test is exact, the search expansion changes nothing about the
output — this module enumerates only the tight AABB (identical results, ~1000x
fewer candidates) and runs the same 13-axis test, vectorized:

  phase 1  the 3 cube-axis separations prune nearly all candidates cheaply
           (the triangle occupies a tiny corner of its expanded box)
  phase 2  the per-candidate axes (triangle normal + 9 edge crosses) in
           float64 run only on the survivors

Triangles whose AABB is still too large are split into sub-boxes (identical
union of candidates). API matches the pybind wrapper:

    voxelize(vertices, faces, voxel, numTriangles, DIM, threshold)

vertices [V, 3] float in [-0.5, 0.5], faces [F, 3] int, voxel flat bool [DIM**3].
"""
import torch

_SAT_EPS = 1e-12
_BOX_CAP = 1 << 18      # max candidate cells per sub-box
_BATCH_BUDGET = 2_000_000  # max candidates materialized at once


def _sat_overlap(tri, centers, half):
    """13-axis SAT. tri [T, 3, 3], centers [T, C, 3] (per-row candidates), half float.

    Returns [T, C] bool: cube (center, half) intersects triangle. Computed in
    float64 so near-boundary cubes decide identically regardless of call pattern.
    """
    tri = tri.double()
    centers = centers.double()
    tv = tri.unsqueeze(1) - centers.unsqueeze(2)                    # [T, C, 3, 3]
    e0 = tv[:, :, 1] - tv[:, :, 0]                                  # vertex diffs
    e1 = tv[:, :, 2] - tv[:, :, 1]
    e2 = tv[:, :, 0] - tv[:, :, 2]

    overlap = torch.ones(tri.shape[0], centers.shape[1], dtype=torch.bool,
                         device=tri.device)
    dev, dt = tri.device, tri.dtype

    def check(axis, r):
        # axis: [3] (cube axis) or [T, C, 3] (per-candidate axis); r broadcasts
        per = axis.dim() == 3
        zc = (axis.abs().sum(-1) == 0) if per else (axis.abs().sum() == 0)
        if per:
            axis = axis.unsqueeze(-2)                               # [T, C, 1, 3]
        p = (tv * axis).sum(-1)                                     # [T, C, 3]
        tmin, tmax = p.amin(-1), p.amax(-1)
        if not per:
            if zc:
                return
            overlap.__iand__((tmin <= r + _SAT_EPS) & (tmax >= -r - _SAT_EPS))
            return
        overlap.__iand__(zc | ((tmin <= r + _SAT_EPS) & (tmax >= -r - _SAT_EPS)))

    # 3 cube axes
    for i in range(3):
        a = torch.zeros(3, device=dev, dtype=dt)
        a[i] = 1.0
        check(a, half)
    # triangle normal (per triangle-candidate)
    n = torch.cross(e0, e1, dim=-1)
    check(n, (half * n.abs()).sum(-1))
    # 9 edge x cube-axis cross products
    for e in (e0, e1, e2):
        for i in range(3):
            a = torch.zeros_like(e)
            a[..., (i + 1) % 3] = -e[..., (i + 2) % 3]
            a[..., (i + 2) % 3] = e[..., (i + 1) % 3]
            check(a, (half * a.abs()).sum(-1))
    return overlap


def _split_box(lo, hi, cap):
    """Split an integer box [lo, hi] (inclusive, 3-vectors) into sub-boxes whose
    volume is at most `cap`. Returns a list of (lo, hi) int64 tensors."""
    out = []
    stack = [(lo.clone(), hi.clone())]
    while stack:
        a, b = stack.pop()
        vol = int((b - a + 1).prod().item())
        if vol <= cap:
            out.append((a, b))
            continue
        ax = int((b - a).argmax().item())
        mid = (int(a[ax]) + int(b[ax])) // 2
        h1 = b.clone(); h1[ax] = mid
        l2 = a.clone(); l2[ax] = mid + 1
        stack.append((a, h1))
        stack.append((l2, b))
    return out


def voxelize(vertices, faces, voxel, numTriangles, DIM=512, threshold=8.0):
    device = vertices.device
    vertices = vertices.detach().to(torch.float32).contiguous()
    faces = faces.long().contiguous()
    tri_all = vertices[faces]                                       # [F, 3, 3]
    numTriangles = min(int(numTriangles), tri_all.shape[0])
    tri_all = tri_all[:numTriangles]

    step = 1.0 / (DIM - 1)
    # CUDA test: cube centered at (i+0.5)/(DIM-1) - 0.5 with half 0.5/(DIM-1)
    centers_1d = ((torch.arange(DIM, device=device, dtype=torch.float32) + 0.5)
                  * step - 0.5)
    half = step * 0.5
    grid_lo = centers_1d[0] - half

    lo, hi = tri_all.amin(dim=1), tri_all.amax(dim=1)
    i0 = ((lo - half - grid_lo) / step).floor().long().clamp(0, DIM - 1)
    i1 = ((hi + half - grid_lo) / step).floor().long().clamp(0, DIM - 1)
    i0, i1 = i0.clamp_min(0), i1.clamp_max(DIM - 1)

    # box prep on CPU: tight AABBs rarely need splitting, and per-triangle GPU
    # ops here would mean hundreds of thousands of tiny allocations
    i0c = i0.cpu()
    i1c = i1.cpu()
    spans_c = (i1c - i0c + 1)
    totals_c = spans_c.prod(dim=1)
    big = (totals_c > _BOX_CAP).nonzero().flatten().tolist()
    # start from the vectorized whole range, override the few big triangles
    box_tri = torch.arange(tri_all.shape[0], dtype=torch.long)
    box_lo = i0c.clone()
    box_hi = i1c.clone()
    keep = torch.ones(tri_all.shape[0], dtype=torch.bool)
    extra_t, extra_lo, extra_hi = [], [], []
    for t in big:
        keep[t] = False
        for a, b in _split_box(i0c[t], i1c[t], _BOX_CAP):
            extra_t.append(t); extra_lo.append(a); extra_hi.append(b)
    box_tri = torch.cat([box_tri[keep]] +
                        [torch.tensor(extra_t, dtype=torch.long)]).to(device)
    box_lo = torch.cat([box_lo[keep]] +
                       [torch.stack(extra_lo) if extra_lo else
                        torch.zeros(0, 3, dtype=torch.long)]).to(device)
    box_hi = torch.cat([box_hi[keep]] +
                       [torch.stack(extra_hi) if extra_hi else
                        torch.zeros(0, 3, dtype=torch.long)]).to(device)
    spans = box_hi - box_lo + 1
    totals = spans.prod(dim=1)
    # largest boxes first: each batch then has near-uniform totals, so the
    # ragged padding to K=max(total) stays within a small factor of the budget
    order2 = torch.argsort(totals, descending=True)
    box_tri, box_lo, box_hi, totals = (box_tri[order2], box_lo[order2],
                                       box_hi[order2], totals[order2])

    start = 0
    T = box_lo.shape[0]
    while start < T:
        cum = torch.cumsum(totals[start:], dim=0)
        n = int((cum <= _BATCH_BUDGET).sum().item())
        # the ragged layout pads every row to K = max total in the batch; with
        # desc-sorted totals that is totals[start] — cap the batch by n * K too
        n = max(1, min(n, T - start, _BATCH_BUDGET // max(int(totals[start].item()), 1)))
        tri = tri_all[box_tri[start:start + n]]
        _enumerate(tri, box_lo[start:start + n], box_hi[start:start + n],
                   voxel, centers_1d, DIM, half)
        start += n


def _enumerate(tri, lo, hi, voxel, centers_1d, DIM, half, _dbg=[]):
    """Ragged cartesian enumeration of candidate cubes for paired (triangle, box)."""
    import os
    device = tri.device
    if os.environ.get('CVX_DEBUG'):
        spans_d = hi - lo + 1
        print(f"[cvx] batch T={tri.shape[0]} K={int(spans_d.prod(1).max())} "
              f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
    sx = hi[:, 0] - lo[:, 0] + 1
    sy = hi[:, 1] - lo[:, 1] + 1
    sz = hi[:, 2] - lo[:, 2] + 1
    total = sx * sy * sz
    K = int(total.max().item())
    off = torch.arange(K, device=device)
    m = off.unsqueeze(0) < total.unsqueeze(1)                       # [T, K]
    yz = (sy * sz).unsqueeze(1).int()
    xo = off // yz
    rem = off % yz
    yo = rem // sz.unsqueeze(1).int()
    zo = rem % sz.unsqueeze(1).int()
    ix = (lo[:, 0].unsqueeze(1) + xo).clamp(0, DIM - 1)
    iy = (lo[:, 1].unsqueeze(1) + yo).clamp(0, DIM - 1)
    iz = (lo[:, 2].unsqueeze(1) + zo).clamp(0, DIM - 1)
    centers = torch.stack([centers_1d[ix], centers_1d[iy], centers_1d[iz]], dim=-1)
    valid = m

    tri_f = tri.unsqueeze(1).expand(tri.shape[0], K, 3, 3)
    tri_flat = tri_f[valid]                                         # [N, 3, 3]
    cen_flat = centers[valid]                                       # [N, 3]
    tv = tri_flat - cen_flat.unsqueeze(1)                           # [N, 3, 3]

    # phase 1: cube axes (fp32, cheap)
    overlap = torch.ones(tv.shape[0], dtype=torch.bool, device=device)
    for i in range(3):
        a = torch.zeros(3, device=device, dtype=tv.dtype)
        a[i] = 1.0
        p = tv @ a
        overlap &= (p.amin(-1) <= half + _SAT_EPS) & (p.amax(-1) >= -half - _SAT_EPS)
    sel = overlap.nonzero().flatten()
    if sel.numel() == 0:
        return
    # phase 2: exact SAT on survivors
    hit = _sat_overlap(tri_flat[sel], cen_flat[sel].unsqueeze(1), half)[:, 0]
    flat = (ix * DIM + iy) * DIM + iz
    cells = flat[valid][sel[hit]]
    if cells.numel():
        voxel[cells] = True
