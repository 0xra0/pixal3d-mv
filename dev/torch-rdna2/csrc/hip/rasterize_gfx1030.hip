// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Direct HIP Wave32 UV rasterizer for AMD RDNA2 (gfx1030).
//
// Drop-in replacement for the nvdiffrast rasterize() contract used by the
// SUPRA-Tex texture baker.  The local HIP nvdiffrast build emits an empty
// alpha channel; this kernel writes nvdiffrast's four-channel raster buffer
// directly on the GPU, with no CPU triangle walk and no device->host copies.
//
// Each Wave32 warp owns one triangle.  The depth/face winner is resolved with
// one 64-bit atomicMin per covered texel: high 32 bits are a monotonic
// ordering of z, low 32 bits are face_id + 1.  A second kernel decodes the
// winner and recomputes barycentrics, so the per-pixel state stays 8 bytes.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

namespace {

struct PixelTri {
    double ax, ay;
    double bx, by;
    double cx, cy;
    double z0, z1, z2;
    double denom;
    int x0, x1, y0, y1;
};

__device__ __forceinline__ PixelTri prepare_tri(
    const float4* __restrict__ pos, const int* __restrict__ tri, int face,
    int width, int height
) {
    const int ia = tri[face * 3 + 0];
    const int ib = tri[face * 3 + 1];
    const int ic = tri[face * 3 + 2];
    const float4 a = pos[ia];
    const float4 b = pos[ib];
    const float4 c = pos[ic];

    // Match supra_hip_raster._rasterize_cpu exactly: project in float64 from
    // the float32 clip-space vertices.
    PixelTri t;
    t.ax = (static_cast<double>(a.x) / static_cast<double>(a.w) * 0.5 + 0.5) * width - 0.5;
    t.ay = (0.5 - static_cast<double>(a.y) / static_cast<double>(a.w) * 0.5) * height - 0.5;
    t.bx = (static_cast<double>(b.x) / static_cast<double>(b.w) * 0.5 + 0.5) * width - 0.5;
    t.by = (0.5 - static_cast<double>(b.y) / static_cast<double>(b.w) * 0.5) * height - 0.5;
    t.cx = (static_cast<double>(c.x) / static_cast<double>(c.w) * 0.5 + 0.5) * width - 0.5;
    t.cy = (0.5 - static_cast<double>(c.y) / static_cast<double>(c.w) * 0.5) * height - 0.5;
    t.z0 = static_cast<double>(a.z) / static_cast<double>(a.w);
    t.z1 = static_cast<double>(b.z) / static_cast<double>(b.w);
    t.z2 = static_cast<double>(c.z) / static_cast<double>(c.w);
    t.denom = (t.by - t.cy) * (t.ax - t.cx) + (t.cx - t.bx) * (t.ay - t.cy);

    const double mnx = fmin(fmin(t.ax, t.bx), t.cx);
    const double mxx = fmax(fmax(t.ax, t.bx), t.cx);
    const double mny = fmin(fmin(t.ay, t.by), t.cy);
    const double mxy = fmax(fmax(t.ay, t.by), t.cy);
    t.x0 = max(static_cast<int>(floor(mnx)), 0);
    t.y0 = max(static_cast<int>(floor(mny)), 0);
    t.x1 = min(static_cast<int>(ceil(mxx)) + 1, width);
    t.y1 = min(static_cast<int>(ceil(mxy)) + 1, height);
    return t;
}

__device__ __forceinline__ void barycentric(const PixelTri& t, int px, int py,
                                            double& w0, double& w1) {
    const double x = static_cast<double>(px);
    const double y = static_cast<double>(py);
    w0 = ((t.by - t.cy) * (x - t.cx) + (t.cx - t.bx) * (y - t.cy)) / t.denom;
    w1 = ((t.cy - t.ay) * (x - t.cx) + (t.ax - t.cx) * (y - t.cy)) / t.denom;
}

// Total-order transform for IEEE-754 float bits; maps -inf..+inf monotonically
// onto 0..UINT32_MAX so atomicMin on the key implements the CPU depth test.
__device__ __forceinline__ uint32_t ordered_float(float z) {
    const uint32_t u = __float_as_uint(z);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float unordered_float(uint32_t u) {
    const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

constexpr unsigned long long EMPTY_KEY = ~0ull;
constexpr int WARPS_PER_BLOCK = 8;
constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;

__launch_bounds__(THREADS_PER_BLOCK)
__global__ void rasterize_depth_kernel(
    const float4* __restrict__ pos, const int* __restrict__ tri, int ntri,
    int width, int height, unsigned long long* __restrict__ keys
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int face = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (face >= ntri) return;

    const PixelTri t = prepare_tri(pos, tri, face, width, height);
    if (!(fabs(t.denom) > 1e-12) || t.x0 >= t.x1 || t.y0 >= t.y1) return;
    const int span = t.x1 - t.x0;
    const int count = span * (t.y1 - t.y0);

    for (int p = lane; p < count; p += 32) {
        const int px = t.x0 + (p % span);
        const int py = t.y0 + (p / span);
        double w0, w1;
        barycentric(t, px, py, w0, w1);
        if (w0 < -1e-6 || w1 < -1e-6 || w0 + w1 > 1.0 + 1e-6) continue;
        const double z = t.z0 * w0 + t.z1 * w1 + t.z2 * (1.0 - w0 - w1);
        const uint32_t fz = ordered_float(static_cast<float>(z));
        const unsigned long long key =
            (static_cast<unsigned long long>(fz) << 32) |
            static_cast<unsigned int>(face + 1);
        atomicMin(keys + static_cast<size_t>(py) * width + px, key);
    }
}

__launch_bounds__(THREADS_PER_BLOCK)
__global__ void rasterize_decode_kernel(
    const float4* __restrict__ pos, const int* __restrict__ tri,
    int width, int height, const unsigned long long* __restrict__ keys,
    float4* __restrict__ rast
) {
    const size_t pixel = static_cast<size_t>(blockIdx.x) * THREADS_PER_BLOCK + threadIdx.x;
    const size_t total = static_cast<size_t>(width) * height;
    if (pixel >= total) return;
    const unsigned long long key = keys[pixel];
    if (key == EMPTY_KEY) {
        rast[pixel] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const int face = static_cast<int>(static_cast<uint32_t>(key & 0xffffffffull)) - 1;
    const float z = unordered_float(static_cast<uint32_t>(key >> 32));
    const int px = static_cast<int>(pixel % static_cast<size_t>(width));
    const int py = static_cast<int>(pixel / static_cast<size_t>(width));
    const PixelTri t = prepare_tri(pos, tri, face, width, height);
    double w0, w1;
    barycentric(t, px, py, w0, w1);
    rast[pixel] = make_float4(static_cast<float>(w0), static_cast<float>(w1),
                              z, static_cast<float>(face + 1));
}

}  // namespace

extern "C" {

int rdna2_uv_raster_depth_launch(
    const float* pos, const int* tri, int ntri, int width, int height,
    unsigned long long* keys, hipStream_t stream
) {
    if (!pos || !tri || !keys || ntri < 0 || width <= 0 || height <= 0) return -1;
    const dim3 grid((ntri + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 1, 1);
    hipLaunchKernelGGL(rasterize_depth_kernel, grid, dim3(THREADS_PER_BLOCK), 0, stream,
                       reinterpret_cast<const float4*>(pos), tri, ntri, width, height, keys);
    return static_cast<int>(hipGetLastError());
}

int rdna2_uv_raster_decode_launch(
    const float* pos, const int* tri, int width, int height,
    const unsigned long long* keys, float* rast, hipStream_t stream
) {
    if (!pos || !tri || !keys || !rast || width <= 0 || height <= 0) return -1;
    const size_t pixels = static_cast<size_t>(width) * height;
    const dim3 grid((pixels + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, 1, 1);
    hipLaunchKernelGGL(rasterize_decode_kernel, grid, dim3(THREADS_PER_BLOCK), 0, stream,
                       reinterpret_cast<const float4*>(pos), tri, width, height, keys,
                       reinterpret_cast<float4*>(rast));
    return static_cast<int>(hipGetLastError());
}

int rdna2_uv_raster_launch(
    const float* pos, const int* tri, int ntri, int width, int height,
    unsigned long long* keys, float* rast, hipStream_t stream
) {
    int rc = rdna2_uv_raster_depth_launch(pos, tri, ntri, width, height, keys, stream);
    if (rc != 0) return rc;
    return rdna2_uv_raster_decode_launch(pos, tri, width, height, keys, rast, stream);
}

int rdna2_uv_raster_version() {
    return 1;
}

int rdna2_uv_raster_wave_size() {
    int device = 0;
    int warp_size = 0;
    if (hipGetDevice(&device) != hipSuccess) return 0;
    if (hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, device) != hipSuccess) return 0;
    return warp_size;
}

}  // extern "C"
