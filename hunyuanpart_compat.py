"""Tensor operations for the pinned Hunyuan3D-Part inference code."""
import math

import numpy as np
import torch


def attention(q, k, v):
    """XPart uses unmasked attention in [batch, heads, tokens, channels] order."""
    if not torch.version.hip or not q.is_cuda:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)
    from flash_attn import flash_attn_func

    # Autocast can promote the normalized queries and keys to float32.
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    tensors = [x.transpose(1, 2).to(dtype) for x in (q, k, v)]
    return flash_attn_func(*tensors).transpose(1, 2)


def fps(points, batch, ratio, random_start=True):
    """XPart flattens consecutive clouds. Return indices into the flat tensor."""
    import fpsample

    xyz = points.detach().float().cpu().numpy()
    indices = []
    start = 0
    for count in torch.bincount(batch).tolist():
        initial = np.random.randint(count) if random_start else 0
        selected = fpsample.bucket_fps_kdline_sampling(
            xyz[start:start + count], math.ceil(count * ratio),
            h=min(5, count.bit_length() - 1), start_idx=initial)
        indices.append(selected.astype(np.int64) + start)
        start += count
    return torch.as_tensor(np.concatenate(indices), device=points.device)


def sample_in_box(mesh, box, count, seed):
    """Keep long triangles crossing a box from contributing out-of-box samples."""
    import trimesh

    points, faces = trimesh.sample.sample_surface(mesh, count, seed=seed)
    lo, hi = np.asarray(box)
    # XPart normalizes the mesh to [-0.8, 0.8] and casts boxes to float32.
    eps = np.finfo(np.float32).eps
    inside = ((points >= lo - eps) & (points <= hi + eps)).all(axis=1)
    if not inside.any():
        raise ValueError("XPart box contains no sampled surface")
    if not inside.all():
        refill = np.random.default_rng(seed).choice(np.flatnonzero(inside), size=(~inside).sum())
        points[~inside] = points[refill]
        faces[~inside] = faces[refill]
    return points, faces
