"""Minimal replacement for the one pytorch3d.ops call R-DMesh makes at inference.

sample_farthest_points(points=[B, N, C], lengths=[B], K) -> (None, indices[B, K]).
A Python loop over K keeps peak memory low on the 16 GB card.
"""
import torch


def sample_farthest_points(points, lengths=None, K=1):
    batch, count, _ = points.shape
    indices = torch.full((batch, K), -1, dtype=torch.long, device=points.device)
    for b in range(batch):
        size = int(lengths[b]) if lengths is not None else count
        cloud = points[b, :size]
        # PyTorch3D defaults to a deterministic start at point zero.
        distance = torch.full((size,), torch.inf, device=points.device)
        index = indices.new_zeros(1)
        for j in range(min(K, size)):
            indices[b, j] = index[0]
            delta = cloud - cloud.index_select(0, index)
            distance = torch.minimum(distance, delta.square().sum(dim=-1))
            index = distance.argmax().view(1)
    return None, indices
