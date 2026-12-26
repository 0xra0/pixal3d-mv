// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Native gfx1030 Wave32 triangle/voxel SAT voxelizer for Direct3D-V3.
//
// Occupancy is kept as a 1-bit-per-voxel bitset (454 MB at 1536^3 instead of
// the 3.6 GB dense bool grid).  Triangle AABBs are computed once on the GPU;
// large AABBs are tiled into bounded work items so no warp can monopolize the
// GPU.  Each Wave32 warp owns one work item and enumerates only voxels in its
// tight AABB (x slowest / z fastest, matching the previous PyTorch order).
// The exact 13-axis SAT is evaluated in float64, as in the reference kernel.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>

namespace {

constexpr int VOX_WARPS_PER_BLOCK = 8;
constexpr int VOX_THREADS_PER_BLOCK = VOX_WARPS_PER_BLOCK * 32;
constexpr int VOX_CANDIDATE_CAP = 4096;
constexpr double VOX_SAT_EPS = 1e-12;

struct VoxWork {
    int tri;
    int lo[3];
    int hi[3];
};

struct D3 {
    double x, y, z;
};

__device__ __forceinline__ D3 make_d3(double x, double y, double z) {
    D3 v = {x, y, z};
    return v;
}

__device__ __forceinline__ D3 sub_d3(D3 a, D3 b) {
    return make_d3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ double dot_d3(D3 a, D3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ D3 cross_d3(D3 a, D3 b) {
    return make_d3(a.y * b.z - a.z * b.y,
                   a.z * b.x - a.x * b.z,
                   a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ bool axis_overlap(D3 v0, D3 v1, D3 v2, D3 axis, double r) {
    const double p0 = dot_d3(v0, axis);
    const double p1 = dot_d3(v1, axis);
    const double p2 = dot_d3(v2, axis);
    const double mn = fmin(fmin(p0, p1), p2);
    const double mx = fmax(fmax(p0, p1), p2);
    return mn <= r + VOX_SAT_EPS && mx >= -r - VOX_SAT_EPS;
}

// Exact 13-axis triangle/AABB SAT on float64 inputs.  Returns true when the
// cube centered at `center` with half-width `half` intersects the triangle.
__device__ __forceinline__ bool tri_box_overlap(D3 a, D3 b, D3 c, D3 center, double half) {
    const D3 v0 = sub_d3(a, center);
    const D3 v1 = sub_d3(b, center);
    const D3 v2 = sub_d3(c, center);

    // Three cube axes: the closest/fastest rejection test.
    if (v0.x > half + VOX_SAT_EPS && v1.x > half + VOX_SAT_EPS && v2.x > half + VOX_SAT_EPS) return false;
    if (v0.x < -half - VOX_SAT_EPS && v1.x < -half - VOX_SAT_EPS && v2.x < -half - VOX_SAT_EPS) return false;
    if (v0.y > half + VOX_SAT_EPS && v1.y > half + VOX_SAT_EPS && v2.y > half + VOX_SAT_EPS) return false;
    if (v0.y < -half - VOX_SAT_EPS && v1.y < -half - VOX_SAT_EPS && v2.y < -half - VOX_SAT_EPS) return false;
    if (v0.z > half + VOX_SAT_EPS && v1.z > half + VOX_SAT_EPS && v2.z > half + VOX_SAT_EPS) return false;
    if (v0.z < -half - VOX_SAT_EPS && v1.z < -half - VOX_SAT_EPS && v2.z < -half - VOX_SAT_EPS) return false;

    const D3 e0 = sub_d3(v1, v0);
    const D3 e1 = sub_d3(v2, v1);
    const D3 e2 = sub_d3(v0, v2);

    const D3 n = cross_d3(e0, e1);
    if (fabs(n.x) + fabs(n.y) + fabs(n.z) > 0.0) {
        const double rn = half * (fabs(n.x) + fabs(n.y) + fabs(n.z));
        if (!axis_overlap(v0, v1, v2, n, rn)) return false;
    }

    const D3 edges[3] = {e0, e1, e2};
    #pragma unroll
    for (int ei = 0; ei < 3; ++ei) {
        const double ev[3] = {edges[ei].x, edges[ei].y, edges[ei].z};
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            double av[3] = {0.0, 0.0, 0.0};
            const int j = (i + 1) % 3;
            const int k = (i + 2) % 3;
            av[j] = -ev[k];
            av[k] = ev[j];
            if (fabs(av[0]) + fabs(av[1]) + fabs(av[2]) == 0.0) continue;
            const double r = half * (fabs(av[0]) + fabs(av[1]) + fabs(av[2]));
            if (!axis_overlap(v0, v1, v2, make_d3(av[0], av[1], av[2]), r)) return false;
        }
    }
    return true;
}

// Compute the same float32 AABBs as cudavoxelize_torch.py and emit one or more
// bounded work items.  Tiling large boxes is deterministic and keeps every
// warp's candidate loop short (no pathological long-running kernel).
__launch_bounds__(256)
__global__ void voxel_prepare_kernel(
    const float* __restrict__ verts, const int* __restrict__ faces, int ntri, int dim,
    VoxWork* __restrict__ work, int* __restrict__ work_count, int* __restrict__ error,
    int max_work
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ntri) return;
    const float step = 1.0f / static_cast<float>(dim - 1);
    const float half = step * 0.5f;
    const float grid_lo = -0.5f;
    const int ia = faces[t * 3 + 0], ib = faces[t * 3 + 1], ic = faces[t * 3 + 2];
    float lo[3], hi[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        const float a = verts[ia * 3 + d];
        const float b = verts[ib * 3 + d];
        const float c = verts[ic * 3 + d];
        lo[d] = fminf(fminf(a, b), c);
        hi[d] = fmaxf(fmaxf(a, b), c);
    }
    int lo_i[3], hi_i[3], span[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        lo_i[d] = max(0, min(dim - 1, static_cast<int>(floorf((lo[d] - half - grid_lo) / step))));
        hi_i[d] = max(0, min(dim - 1, static_cast<int>(floorf((hi[d] + half - grid_lo) / step))));
        span[d] = hi_i[d] - lo_i[d] + 1;
    }
    const int count = span[0] * span[1] * span[2];

    auto emit = [&](int lx, int hx, int ly, int hy, int lz, int hz) {
        const int slot = atomicAdd(work_count, 1);
        if (slot >= max_work) {
            atomicExch(error, 1);
            return;
        }
        VoxWork w;
        w.tri = t;
        w.lo[0] = lx; w.lo[1] = ly; w.lo[2] = lz;
        w.hi[0] = hx; w.hi[1] = hy; w.hi[2] = hz;
        work[slot] = w;
    };

    if (count <= VOX_CANDIDATE_CAP) {
        emit(lo_i[0], hi_i[0], lo_i[1], hi_i[1], lo_i[2], hi_i[2]);
        return;
    }
    // Tile the AABB into sub-boxes of at most VOX_CANDIDATE_CAP cells; z is
    // the fastest-varying axis so consecutive lanes stay coalesced.
    int tile[3];
    tile[0] = min(span[0], VOX_CANDIDATE_CAP);
    tile[1] = min(span[1], max(1, VOX_CANDIDATE_CAP / tile[0]));
    tile[2] = min(span[2], max(1, VOX_CANDIDATE_CAP / (tile[0] * tile[1])));
    for (int x = lo_i[0]; x <= hi_i[0]; x += tile[0]) {
        for (int y = lo_i[1]; y <= hi_i[1]; y += tile[1]) {
            for (int z = lo_i[2]; z <= hi_i[2]; z += tile[2]) {
                emit(x, min(x + tile[0] - 1, hi_i[0]),
                     y, min(y + tile[1] - 1, hi_i[1]),
                     z, min(z + tile[2] - 1, hi_i[2]));
            }
        }
    }
}

__launch_bounds__(VOX_THREADS_PER_BLOCK)
__global__ void voxel_sat_kernel(
    const float* __restrict__ verts, const int* __restrict__ faces,
    const VoxWork* __restrict__ work, const int* __restrict__ work_count,
    int dim, int max_work, unsigned long long* __restrict__ bitset
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * VOX_WARPS_PER_BLOCK + warp;
    const int count_work = *work_count;
    // A short queue is used to size the retry. Never consume a partial queue.
    if (count_work > max_work || item >= count_work) return;
    const VoxWork w = work[item];
    const int sx = w.hi[0] - w.lo[0] + 1;
    const int sy = w.hi[1] - w.lo[1] + 1;
    const int sz = w.hi[2] - w.lo[2] + 1;
    const int yz = sy * sz;
    const int count = sx * yz;

    const int ia = faces[w.tri * 3 + 0], ib = faces[w.tri * 3 + 1], ic = faces[w.tri * 3 + 2];
    const D3 a = make_d3(verts[ia * 3], verts[ia * 3 + 1], verts[ia * 3 + 2]);
    const D3 b = make_d3(verts[ib * 3], verts[ib * 3 + 1], verts[ib * 3 + 2]);
    const D3 c = make_d3(verts[ic * 3], verts[ic * 3 + 1], verts[ic * 3 + 2]);
    const float step = 1.0f / static_cast<float>(dim - 1);
    // cudavoxelize_torch passes a Python float64 `half` into the float64 SAT,
    // even though AABBs/centers are float32. Preserve that exact boundary.
    const double half = 1.0 / (2.0 * static_cast<double>(dim - 1));

    for (int p = lane; p < count; p += 32) {
        const int ix = w.lo[0] + p / yz;
        const int rem = p % yz;
        const int iy = w.lo[1] + rem / sz;
        const int iz = w.lo[2] + rem % sz;
        // Same float32 center formula as centers_1d in the reference module.
        const float cx = (static_cast<float>(ix) + 0.5f) * step - 0.5f;
        const float cy = (static_cast<float>(iy) + 0.5f) * step - 0.5f;
        const float cz = (static_cast<float>(iz) + 0.5f) * step - 0.5f;
        if (!tri_box_overlap(a, b, c, make_d3(cx, cy, cz), half)) continue;
        const long long idx = (static_cast<long long>(ix) * dim + iy) * dim + iz;
        atomicOr(bitset + (idx >> 6), 1ull << (idx & 63));
    }
}

// Dilate occupied voxels into patch space exactly like the reference: for
// every hit voxel, set the patch containing both ix and ix+1 (clamped), etc.
__launch_bounds__(VOX_THREADS_PER_BLOCK)
__global__ void voxel_patch_kernel(
    const unsigned long long* __restrict__ voxel_bits, int dim, int patch_size,
    unsigned long long* __restrict__ patch_bits, int patch_words
) {
    (void)patch_words;
    const int grid = dim / patch_size;
    const long long total_words = (static_cast<long long>(dim) * dim * dim + 63) / 64;
    const long long voxel_words = total_words;

    for (long long wv = blockIdx.x * VOX_THREADS_PER_BLOCK + threadIdx.x;
         wv < voxel_words; wv += gridDim.x * VOX_THREADS_PER_BLOCK) {
        unsigned long long bits = voxel_bits[wv];
        while (bits) {
            const int b = __builtin_ctzll(bits);
            bits &= bits - 1;
            const long long idx = wv * 64 + b;
            const int ix = static_cast<int>(idx / (static_cast<long long>(dim) * dim));
            const int iy = static_cast<int>((idx / dim) % dim);
            const int iz = static_cast<int>(idx % dim);
            const int xs[2] = {ix / patch_size, min(ix + 1, dim - 1) / patch_size};
            const int ys[2] = {iy / patch_size, min(iy + 1, dim - 1) / patch_size};
            const int zs[2] = {iz / patch_size, min(iz + 1, dim - 1) / patch_size};
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int pid = (xs[i] * grid + ys[j]) * grid + zs[k];
                        atomicOr(patch_bits + (pid >> 6), 1ull << (pid & 63));
                    }
                }
            }
        }
    }
}

__launch_bounds__(256)
__global__ void bitset_to_dense_kernel(
    const unsigned long long* __restrict__ bits, const unsigned long long* __restrict__ counts,
    unsigned char* __restrict__ dense, int num_words
) {
    // `counts` is optional; when present it supplies per-word popcounts for a
    // balanced scan.  Here it is unused: plain word-parallel scan is enough.
    (void)counts;
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    unsigned long long bits_w = bits[w];
    while (bits_w) {
        const int b = __builtin_ctzll(bits_w);
        bits_w &= bits_w - 1;
        dense[static_cast<long long>(w) * 64 + b] = 1;
    }
}

}  // namespace

extern "C" {

int rdna2_voxel_prepare_launch(
    const float* verts, const int* faces, int ntri, int dim,
    VoxWork* work, int max_work, int* work_count, int* error, hipStream_t stream
) {
    if (!verts || !faces || !work || !work_count || !error ||
        ntri < 0 || dim < 2 || max_work < 1) return -1;
    const int blocks = (ntri + 255) / 256;
    hipLaunchKernelGGL(voxel_prepare_kernel, dim3(blocks), dim3(256), 0, stream,
                       verts, faces, ntri, dim, work, work_count, error, max_work);
    return static_cast<int>(hipGetLastError());
}

int rdna2_voxel_sat_launch(
    const float* verts, const int* faces,
    const VoxWork* work, const int* work_count,
    int dim, int max_work, unsigned long long* bitset, hipStream_t stream
) {
    if (!verts || !faces || !work || !work_count || !bitset || dim < 2 || max_work < 1) return -1;
    const int blocks = (max_work + VOX_WARPS_PER_BLOCK - 1) / VOX_WARPS_PER_BLOCK;
    hipLaunchKernelGGL(voxel_sat_kernel, dim3(blocks), dim3(VOX_THREADS_PER_BLOCK), 0, stream,
                       verts, faces, work, work_count, dim, max_work, bitset);
    return static_cast<int>(hipGetLastError());
}

int rdna2_voxelize_launch(
    const float* verts, const int* faces, int ntri, int dim,
    VoxWork* work, int max_work, int* work_count, int* error,
    unsigned long long* bitset, hipStream_t stream
) {
    int rc = rdna2_voxel_prepare_launch(verts, faces, ntri, dim, work, max_work,
                                        work_count, error, stream);
    if (rc != 0) return rc;
    return rdna2_voxel_sat_launch(verts, faces, work, work_count, dim, max_work, bitset, stream);
}

int rdna2_voxel_patch_launch(
    const unsigned long long* voxel_bits, int dim, int patch_size,
    unsigned long long* patch_bits, int patch_words, int blocks, hipStream_t stream
) {
    if (!voxel_bits || !patch_bits || dim < 2 || patch_size < 1 || blocks < 1) return -1;
    hipLaunchKernelGGL(voxel_patch_kernel, dim3(blocks), dim3(VOX_THREADS_PER_BLOCK), 0, stream,
                       voxel_bits, dim, patch_size, patch_bits, patch_words);
    return static_cast<int>(hipGetLastError());
}

int rdna2_bitset_to_dense_launch(
    const unsigned long long* bits, unsigned char* dense, int num_words,
    int blocks, hipStream_t stream
) {
    if (!bits || !dense || num_words < 0 || blocks < 1) return -1;
    hipLaunchKernelGGL(bitset_to_dense_kernel, dim3(blocks), dim3(256), 0, stream,
                       bits, nullptr, dense, num_words);
    return static_cast<int>(hipGetLastError());
}

int rdna2_voxelize_version() {
    return 2;
}

int rdna2_voxelize_wave_size() {
    int device = 0;
    int warp_size = 0;
    if (hipGetDevice(&device) != hipSuccess) return 0;
    if (hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, device) != hipSuccess) return 0;
    return warp_size;
}

}  // extern "C"
