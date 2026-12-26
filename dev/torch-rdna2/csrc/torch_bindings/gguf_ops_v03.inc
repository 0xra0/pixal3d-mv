// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
extern "C" int rdna2_q8_1_quant_v03(const void*,int8_t*,void*,int,int,int,void*);
extern "C" int rdna2_gguf_gemm_v03(const int8_t*,const void*,const uint8_t*,void*,const float*,int,int,int,int,int,void*);
extern "C" int rdna2_q8_0_repack_v1(const uint8_t*,uint8_t*,int,int,void*);
extern "C" int rdna2_gguf_gemm_packed_v1(const int8_t*,const void*,const uint8_t*,void*,const float*,int,int,int,int,int,void*);
extern "C" int rdna2_silu_mul_f32_v1(const float*,const float*,float*,long long,void*);
extern "C" int rdna2_silu_mul_quant_f32_v1(const float*,const float*,int8_t*,void*,long long,long long,void*);
extern "C" int rdna2_rmsnorm_scale_f32_v1(const float*,const float*,const float*,float*,int,int,int,int,float,void*);
extern "C" int rdna2_residual_add_norm_scale_f32_v1(const float*,const float*,const float*,const float*,float*,int,int,int,int,float,void*);
extern "C" int rdna2_q8_0_row_quant_v1(const void*,int8_t*,float*,int,int,int,void*);
extern "C" int rdna2_gguf_gemm_packed_row_v1(const int8_t*,const float*,const uint8_t*,void*,const float*,int,int,int,int,int,void*);
extern "C" int rdna2_sdpa_ideogram_d256_launch(const void*,const void*,const void*,void*,void*,int,int,int,float,void*);
extern "C" int rdna2_sdpa_ideogram_d256_strided_f32_launch(const void*,const void*,const void*,void*,void*,void*,int,int,int,float,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,void*);

int64_t op_sdpa_ideogram_d256_strided_f32(const StableTensor& q, const StableTensor& k,
    const StableTensor& v, const StableTensor& out, const StableTensor& k16,
    const StableTensor& vp, double scale_log2e) {
    if (!q.is_cuda()) return -10;
    const int dev = q.get_device_index();
    if (!same_cuda_dev(k, dev) || !same_cuda_dev(v, dev) || !same_cuda_dev(out, dev) ||
        !same_cuda_dev(k16, dev) || !same_cuda_dev(vp, dev)) return -10;
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || out.dim() != 4) return -11;
    if (!out.is_contiguous() || !k16.is_contiguous() || !vp.is_contiguous()) return -12;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], N = qs[2], D = qs[3];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(N) || D != 256) return -13;
    if (ks[0] != B || ks[1] != H || ks[2] != N || ks[3] != D) return -13;
    if (vs[0] != B || vs[1] != H || vs[2] != N || vs[3] != D) return -13;
    if (os[0] != B || os[1] != N || os[2] != H || os[3] != D) return -13;
    if (tensor_scalar_type(q) != ScalarType::Float || tensor_scalar_type(k) != ScalarType::Float ||
        tensor_scalar_type(v) != ScalarType::Float || tensor_scalar_type(out) != ScalarType::Float ||
        tensor_scalar_type(k16) != ScalarType::Half ||
        !(tensor_scalar_type(vp) == ScalarType::Int || tensor_scalar_type(vp) == ScalarType::Char)) return -14;
    const auto qst = q.strides(), kst = k.strides(), vst = v.strides();
    if (qst[3] != 1 || kst[3] != 1 || vst[3] != 1) return -12;
    if (qst[0] < 0 || qst[1] < 0 || qst[2] < 0 || kst[0] < 0 || kst[1] < 0 || kst[2] < 0 ||
        vst[0] < 0 || vst[1] < 0 || vst[2] < 0) return -12;
    const int64_t NPp = ((N + 127) / 128) * 64;
    if (k16.numel() < B * N * H * D) return -13;
    if (vp.numel() < B * H * NPp * D) return -13;
    if (m3_overlap(out, 4u, q, 4u) || m3_overlap(out, 4u, k, 4u) || m3_overlap(out, 4u, v, 4u) ||
        m3_overlap(out, 4u, k16, 2u) || m3_overlap(out, 4u, vp, 4u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_sdpa_ideogram_d256_strided_f32_launch(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), k16.data_ptr(), vp.data_ptr(),
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(N), static_cast<float>(scale_log2e),
        qst[0], qst[1], qst[2], kst[0], kst[1], kst[2], vst[0], vst[1], vst[2],
        current_hip_stream(q));
}

int64_t op_sdpa_ideogram_d256(const StableTensor& q, const StableTensor& k, const StableTensor& v,
    const StableTensor& out, const StableTensor& vp, double scale_log2e) {
    if (!q.is_cuda()) return -10;
    const int dev = q.get_device_index();
    if (!same_cuda_dev(k, dev) || !same_cuda_dev(v, dev) || !same_cuda_dev(out, dev) || !same_cuda_dev(vp, dev)) return -10;
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || out.dim() != 4) return -11;
    if (!q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() || !out.is_contiguous() || !vp.is_contiguous()) return -12;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], N = qs[2], D = qs[3];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(N) || D != 256) return -13;
    if (ks[0] != B || ks[1] != H || ks[2] != N || ks[3] != D) return -13;
    if (vs[0] != B || vs[1] != H || vs[2] != N || vs[3] != D) return -13;
    if (os[0] != B || os[1] != H || os[2] != N || os[3] != D) return -13;
    if (tensor_scalar_type(q) != ScalarType::Half || tensor_scalar_type(k) != ScalarType::Half ||
        tensor_scalar_type(v) != ScalarType::Half || tensor_scalar_type(out) != ScalarType::Float ||
        !(tensor_scalar_type(vp) == ScalarType::Int || tensor_scalar_type(vp) == ScalarType::Char)) return -14;
    const int64_t NPp = ((N + 127) / 128) * 64;
    if (vp.numel() < B * H * NPp * D) return -13;
    if (m3_overlap(out, 4u, q, 2u) || m3_overlap(out, 4u, k, 2u) || m3_overlap(out, 4u, v, 2u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_sdpa_ideogram_d256_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(),
        out.data_ptr(), vp.data_ptr(), static_cast<int>(B), static_cast<int>(H), static_cast<int>(N),
        static_cast<float>(scale_log2e), current_hip_stream(q));
}
int64_t op_q8_1_quant_v03(const StableTensor& x,const StableTensor& q,const StableTensor& ds) {
    if(!x.is_cuda())return -10;
    const int dev=x.get_device_index();
    if(!same_cuda_dev(q,dev)||!same_cuda_dev(ds,dev))return -10;
    if(x.dim()!=2||q.dim()!=2||ds.dim()!=3)return -11;
    if(!x.is_contiguous()||!q.is_contiguous()||!ds.is_contiguous())return -12;
    const auto s=x.sizes(),qs=q.sizes(),ss=ds.sizes();
    const int dt=scalar_type_to_io_code(tensor_scalar_type(x));
    if(dt<0||tensor_scalar_type(q)!=ScalarType::Char||tensor_scalar_type(ds)!=ScalarType::Float)return -14;
    if(!valid_i32_pos(s[0])||!valid_i32_pos(s[1])||s[1]%32)return -13;
    if(qs[0]!=s[0]||qs[1]!=s[1]||ss[0]!=s[0]||ss[1]!=s[1]/32||ss[2]!=2)return -13;
    if(reinterpret_cast<uintptr_t>(ds.data_ptr())%8!=0)return -12;
    const size_t xeb=(dt==0)?4u:2u;
    if(m3_overlap(x,xeb,q,1u)||m3_overlap(x,xeb,ds,4u)||m3_overlap(q,1u,ds,4u))return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_q8_1_quant_v03(x.data_ptr(),static_cast<int8_t*>(q.data_ptr()),ds.data_ptr(),s[0],s[1],dt,current_hip_stream(x));
}
int64_t op_gguf_gemm_v03(const StableTensor& q,const StableTensor& ds,const StableTensor& w,
    const StableTensor& c,const std::optional<StableTensor>& bias,int64_t qt) {
    if(!q.is_cuda())return -10;
    const int dev=q.get_device_index();
    if(!same_cuda_dev(ds,dev)||!same_cuda_dev(w,dev)||!same_cuda_dev(c,dev))return -10;
    if(q.dim()!=2||ds.dim()!=3||c.dim()!=2)return -11;
    if(!q.is_contiguous()||!ds.is_contiguous()||!w.is_contiguous()||!c.is_contiguous())return -12;
    if(reinterpret_cast<uintptr_t>(q.data_ptr())%16!=0||reinterpret_cast<uintptr_t>(ds.data_ptr())%8!=0)return -12;
    const auto a=q.sizes(),s=ds.sizes(),o=c.sizes();
    const int64_t m=a[0],k=a[1],n=o[1];
    if(!valid_i32_pos(m)||!valid_i32_pos(n)||!valid_i32_pos(k)||k%32||o[0]!=m)return -13;
    if(s[0]!=m||s[1]!=k/32||s[2]!=2)return -13;
    if(qt!=2&&qt!=8&&qt!=12&&qt!=13)return -14;
    const int block=qt==2||qt==8?32:256,bytes=qt==2?18:qt==8?34:qt==12?144:176;
    if(k%block||w.numel()!=n*(k/block)*bytes)return -13;
    const int od=scalar_type_to_io_code(tensor_scalar_type(c));
    if(od<0||tensor_scalar_type(q)!=ScalarType::Char||tensor_scalar_type(ds)!=ScalarType::Float||tensor_scalar_type(w)!=ScalarType::Byte)return -14;
    const size_t ceb=(od==0)?4u:2u;
    if(m3_overlap(c,ceb,q,1u)||m3_overlap(c,ceb,ds,4u)||m3_overlap(c,ceb,w,1u))return -15;
    if(bias.has_value()&&(!same_cuda_dev(*bias,dev)||!bias->is_contiguous()||tensor_scalar_type(*bias)!=ScalarType::Float||bias->dim()!=1||bias->numel()!=n||m3_overlap(*bias,4u,c,ceb)))return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_gguf_gemm_v03(static_cast<const int8_t*>(q.data_ptr()),ds.data_ptr(),
        static_cast<const uint8_t*>(w.data_ptr()),c.data_ptr(),
        bias.has_value()?static_cast<const float*>(bias->data_ptr()):nullptr,m,n,k,qt,od,current_hip_stream(q));
}

int64_t op_q8_0_repack_v1(const StableTensor& raw, const StableTensor& packed, int64_t n, int64_t k) {
    if (!raw.is_cuda()) return -10;
    const int dev = raw.get_device_index();
    if (!same_cuda_dev(packed, dev)) return -10;
    if (raw.dim() != 1 || packed.dim() != 1) return -11;
    if (!raw.is_contiguous() || !packed.is_contiguous()) return -12;
    if (tensor_scalar_type(raw) != ScalarType::Byte || tensor_scalar_type(packed) != ScalarType::Byte) return -14;
    if (!valid_i32_pos(n) || !valid_i32_pos(k)) return -13;
    if (n % 32 || k % 32) return -13;
    if (raw.numel() != n * (k / 32) * 34 || packed.numel() != n * (k / 32) * 34) return -13;
    if (reinterpret_cast<uintptr_t>(packed.data_ptr()) % 16 != 0) return -12;
    if (m3_overlap(raw, 1u, packed, 1u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_q8_0_repack_v1(static_cast<const uint8_t*>(raw.data_ptr()),
        static_cast<uint8_t*>(packed.data_ptr()), static_cast<int>(n), static_cast<int>(k),
        current_hip_stream(raw));
}
int64_t op_gguf_gemm_packed_v1(const StableTensor& q, const StableTensor& ds, const StableTensor& w,
    const StableTensor& c, const std::optional<StableTensor>& bias, int64_t n, int64_t k,
    int64_t cand) {
    if (!q.is_cuda()) return -10;
    const int dev = q.get_device_index();
    if (!same_cuda_dev(ds, dev) || !same_cuda_dev(w, dev) || !same_cuda_dev(c, dev)) return -10;
    if (q.dim() != 2 || ds.dim() != 3 || c.dim() != 2 || w.dim() != 1) return -11;
    if (!q.is_contiguous() || !ds.is_contiguous() || !w.is_contiguous() || !c.is_contiguous()) return -12;
    if (reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 != 0 || reinterpret_cast<uintptr_t>(ds.data_ptr()) % 8 != 0) return -12;
    const auto a = q.sizes(), s = ds.sizes(), o = c.sizes();
    const int64_t m = a[0];
    if (!valid_i32_pos(m) || !valid_i32_pos(n) || !valid_i32_pos(k) || o[0] != m || o[1] != n) return -13;
    if (a[1] != k || k % 64 || n % 32) return -13;
    if (s[0] != m || s[1] != k / 32 || s[2] != 2) return -13;
    if (w.numel() != n * (k / 32) * 34) return -13;
    if (tensor_scalar_type(q) != ScalarType::Char || tensor_scalar_type(ds) != ScalarType::Float ||
        tensor_scalar_type(w) != ScalarType::Byte) return -14;
    const int od = scalar_type_to_io_code(tensor_scalar_type(c));
    if (od < 0) return -14;
    const size_t ceb = (od == 0) ? 4u : 2u;
    if (m3_overlap(c, ceb, q, 1u) || m3_overlap(c, ceb, ds, 4u) || m3_overlap(c, ceb, w, 1u)) return -15;
    if (bias.has_value() && (!same_cuda_dev(*bias, dev) || !bias->is_contiguous() ||
        tensor_scalar_type(*bias) != ScalarType::Float || bias->dim() != 1 || bias->numel() != n ||
        m3_overlap(*bias, 4u, c, ceb))) return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_gguf_gemm_packed_v1(static_cast<const int8_t*>(q.data_ptr()), ds.data_ptr(),
        static_cast<const uint8_t*>(w.data_ptr()), c.data_ptr(),
        bias.has_value() ? static_cast<const float*>(bias->data_ptr()) : nullptr,
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), od,
        static_cast<int>(cand), current_hip_stream(q));
}


int64_t op_q8_0_row_quant_v1(const StableTensor& x, const StableTensor& q, const StableTensor& scale) {
    if (!x.is_cuda()) return -10;
    const int dev = x.get_device_index();
    if (!same_cuda_dev(q, dev) || !same_cuda_dev(scale, dev)) return -10;
    if (x.dim() != 2 || q.dim() != 2 || scale.dim() != 1) return -11;
    if (!x.is_contiguous() || !q.is_contiguous() || !scale.is_contiguous()) return -12;
    const auto xs = x.sizes(), qs = q.sizes();
    const int dt = scalar_type_to_io_code(tensor_scalar_type(x));
    if (dt < 0 || tensor_scalar_type(q) != ScalarType::Char || tensor_scalar_type(scale) != ScalarType::Float) return -14;
    if (!valid_i32_pos(xs[0]) || !valid_i32_pos(xs[1])) return -13;
    if (qs[0] != xs[0] || qs[1] != xs[1] || scale.numel() != xs[0]) return -13;
    if (m3_overlap(x, 4u, q, 1u) || m3_overlap(x, 4u, scale, 4u) || m3_overlap(q, 1u, scale, 4u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_q8_0_row_quant_v1(x.data_ptr(), static_cast<int8_t*>(q.data_ptr()),
        static_cast<float*>(scale.data_ptr()), static_cast<int>(xs[0]), static_cast<int>(xs[1]), dt, current_hip_stream(x));
}
int64_t op_gguf_gemm_packed_row_v1(const StableTensor& q, const StableTensor& as, const StableTensor& w,
    const StableTensor& c, const std::optional<StableTensor>& bias, int64_t n, int64_t k, int64_t cand) {
    if (!q.is_cuda()) return -10;
    const int dev = q.get_device_index();
    if (!same_cuda_dev(as, dev) || !same_cuda_dev(w, dev) || !same_cuda_dev(c, dev)) return -10;
    if (q.dim() != 2 || as.dim() != 1 || c.dim() != 2 || w.dim() != 1) return -11;
    if (!q.is_contiguous() || !as.is_contiguous() || !w.is_contiguous() || !c.is_contiguous()) return -12;
    const auto qs = q.sizes(), cs = c.sizes();
    const int64_t m = qs[0];
    if (!valid_i32_pos(m) || !valid_i32_pos(n) || !valid_i32_pos(k) || cs[0] != m || cs[1] != n) return -13;
    if (qs[1] != k || k % 64 || n % 32 || as.numel() != m) return -13;
    if (w.numel() != n * (k / 32) * 34) return -13;
    if (tensor_scalar_type(q) != ScalarType::Char || tensor_scalar_type(as) != ScalarType::Float ||
        tensor_scalar_type(w) != ScalarType::Byte) return -14;
    const int od = scalar_type_to_io_code(tensor_scalar_type(c));
    if (od < 0) return -14;
    const size_t ceb = (od == 0) ? 4u : 2u;
    if (m3_overlap(c, ceb, q, 1u) || m3_overlap(c, ceb, as, 4u) || m3_overlap(c, ceb, w, 1u)) return -15;
    if (bias.has_value() && (!same_cuda_dev(*bias, dev) || !bias->is_contiguous() ||
        tensor_scalar_type(*bias) != ScalarType::Float || bias->dim() != 1 || bias->numel() != n ||
        m3_overlap(*bias, 4u, c, ceb))) return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_gguf_gemm_packed_row_v1(static_cast<const int8_t*>(q.data_ptr()),
        static_cast<const float*>(as.data_ptr()), static_cast<const uint8_t*>(w.data_ptr()), c.data_ptr(),
        bias.has_value() ? static_cast<const float*>(bias->data_ptr()) : nullptr,
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), od,
        static_cast<int>(cand), current_hip_stream(q));
}



int64_t op_silu_mul_quant_f32_v1(const StableTensor& x1, const StableTensor& x3,
    const StableTensor& q, const StableTensor& ds) {
    if (!x1.is_cuda()) return -10;
    const int dev = x1.get_device_index();
    if (!same_cuda_dev(x3, dev) || !same_cuda_dev(q, dev) || !same_cuda_dev(ds, dev)) return -10;
    if (x1.dim() != 2 || x3.dim() != 2 || q.dim() != 2 || ds.dim() != 3) return -11;
    if (!x1.is_contiguous() || !x3.is_contiguous() || !q.is_contiguous() || !ds.is_contiguous()) return -12;
    const auto s1 = x1.sizes(), s3 = x3.sizes(), qs = q.sizes(), ss = ds.sizes();
    if (s1[0] != s3[0] || s1[1] != s3[1]) return -13;
    if (!valid_i32_pos(s1[0]) || !valid_i32_pos(s1[1]) || (s1[1] & 31)) return -13;
    if (qs[0] != s1[0] || qs[1] != s1[1] || ss[0] != s1[0] || ss[1] != s1[1] / 32 || ss[2] != 2) return -13;
    if (tensor_scalar_type(x1) != ScalarType::Float || tensor_scalar_type(x3) != ScalarType::Float ||
        tensor_scalar_type(q) != ScalarType::Char || tensor_scalar_type(ds) != ScalarType::Float) return -14;
    if (m3_overlap(q, 1u, x1, 4u) || m3_overlap(q, 1u, x3, 4u) ||
        m3_overlap(ds, 4u, x1, 4u) || m3_overlap(ds, 4u, x3, 4u) || m3_overlap(q, 1u, ds, 4u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_silu_mul_quant_f32_v1(static_cast<const float*>(x1.data_ptr()),
        static_cast<const float*>(x3.data_ptr()), static_cast<int8_t*>(q.data_ptr()),
        ds.data_ptr(), s1[0], s1[1], current_hip_stream(x1));
}

int64_t op_rmsnorm_scale_f32_v1(const StableTensor& x, const StableTensor& w, const StableTensor& scale,
    const StableTensor& out, double eps, int64_t scale_rows, int64_t rows_per_scale) {
    if (!x.is_cuda()) return -10;
    const int dev = x.get_device_index();
    if (!same_cuda_dev(w, dev) || !same_cuda_dev(scale, dev) || !same_cuda_dev(out, dev)) return -10;
    if (x.dim() < 2 || w.dim() != 1 || out.dim() != x.dim()) return -11;
    if (!x.is_contiguous() || !w.is_contiguous() || !scale.is_contiguous() || !out.is_contiguous()) return -12;
    const auto xs = x.sizes();
    const int64_t d = xs[x.dim() - 1];
    int64_t rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= xs[i];
    if (w.numel() != d || out.numel() != x.numel() || d != 4608) return -13;
    if (scale_rows <= 0 || rows_per_scale <= 0 || scale.numel() < scale_rows * d) return -13;
    if (tensor_scalar_type(x) != ScalarType::Float || tensor_scalar_type(w) != ScalarType::Float ||
        tensor_scalar_type(scale) != ScalarType::Float || tensor_scalar_type(out) != ScalarType::Float) return -14;
    if (m3_overlap(out, 4u, x, 4u) || m3_overlap(out, 4u, w, 4u) || m3_overlap(out, 4u, scale, 4u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_rmsnorm_scale_f32_v1(static_cast<const float*>(x.data_ptr()),
        static_cast<const float*>(w.data_ptr()), static_cast<const float*>(scale.data_ptr()),
        static_cast<float*>(out.data_ptr()), static_cast<int>(rows), static_cast<int>(d),
        static_cast<int>(scale_rows), static_cast<int>(rows_per_scale), static_cast<float>(eps), current_hip_stream(x));
}
int64_t op_residual_add_norm_scale_f32_v1(const StableTensor& x, const StableTensor& y,
    const StableTensor& w, const StableTensor& gate, const StableTensor& out,
    double eps, int64_t scale_rows, int64_t rows_per_scale) {
    if (!x.is_cuda()) return -10;
    const int dev = x.get_device_index();
    if (!same_cuda_dev(y, dev) || !same_cuda_dev(w, dev) || !same_cuda_dev(gate, dev) || !same_cuda_dev(out, dev)) return -10;
    if (x.dim() < 2 || y.dim() != x.dim() || w.dim() != 1 || out.dim() != x.dim()) return -11;
    if (!x.is_contiguous() || !y.is_contiguous() || !w.is_contiguous() || !gate.is_contiguous() || !out.is_contiguous()) return -12;
    const auto xs = x.sizes();
    const int64_t d = xs[x.dim() - 1];
    int64_t rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= xs[i];
    if (y.numel() != x.numel() || w.numel() != d || out.numel() != x.numel() || d != 4608) return -13;
    if (scale_rows <= 0 || rows_per_scale <= 0 || gate.numel() < scale_rows * d) return -13;
    if (tensor_scalar_type(x) != ScalarType::Float || tensor_scalar_type(y) != ScalarType::Float ||
        tensor_scalar_type(w) != ScalarType::Float || tensor_scalar_type(gate) != ScalarType::Float ||
        tensor_scalar_type(out) != ScalarType::Float) return -14;
    if (m3_overlap(out, 4u, x, 4u) || m3_overlap(out, 4u, y, 4u) || m3_overlap(out, 4u, w, 4u) || m3_overlap(out, 4u, gate, 4u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_residual_add_norm_scale_f32_v1(static_cast<const float*>(x.data_ptr()),
        static_cast<const float*>(y.data_ptr()), static_cast<const float*>(w.data_ptr()),
        static_cast<const float*>(gate.data_ptr()), static_cast<float*>(out.data_ptr()),
        static_cast<int>(rows), static_cast<int>(d), static_cast<int>(scale_rows),
        static_cast<int>(rows_per_scale), static_cast<float>(eps), current_hip_stream(x));
}

int64_t op_silu_mul_f32_v1(const StableTensor& x1, const StableTensor& x3, const StableTensor& out) {
    if (!x1.is_cuda()) return -10;
    const int dev = x1.get_device_index();
    if (!same_cuda_dev(x3, dev) || !same_cuda_dev(out, dev)) return -10;
    if (x1.dim() < 1 || x1.numel() != x3.numel() || x1.numel() != out.numel()) return -13;
    if (!x1.is_contiguous() || !x3.is_contiguous() || !out.is_contiguous()) return -12;
    if (tensor_scalar_type(x1) != ScalarType::Float || tensor_scalar_type(x3) != ScalarType::Float ||
        tensor_scalar_type(out) != ScalarType::Float) return -14;
    if (m3_overlap(out, 4u, x1, 4u) || m3_overlap(out, 4u, x3, 4u)) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    return rdna2_silu_mul_f32_v1(static_cast<const float*>(x1.data_ptr()),
        static_cast<const float*>(x3.data_ptr()), static_cast<float*>(out.data_ptr()),
        static_cast<long long>(x1.numel()), current_hip_stream(x1));
}
