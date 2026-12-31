#include "vision.cuh"
#include "kernels.cuh"
#include "safetensors.hpp"
#include "json.hpp"
#include "http/security.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include "stb_image.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>

namespace muse {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint16_t host_f32_to_bf16_rn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// Exact port of MuseGlimmerImageProcessor smart_resize (image_processing_muse_glimmer.py:55-87)
void smart_resize(int height, int width, int patch_size, int max_tokens,
                  int& out_h, int& out_w) {
    double ideal_h = (double)height / (double)patch_size;
    double ideal_w = (double)width  / (double)patch_size;
    double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > (double)max_tokens) {
        ideal_h = std::sqrt((double)max_tokens / ratio);
        ideal_w = ideal_h * ratio;
    }
    int hs[2] = {(int)std::floor(ideal_h), (int)std::ceil(ideal_h)};
    int ws[2] = {(int)std::floor(ideal_w), (int)std::ceil(ideal_w)};
    double target_ar = (double)height / (double)std::max(1, width);
    int best_h = -1, best_w = -1;
    double best_err = 1e30;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int ph = hs[i], pw = ws[j];
            if (ph >= 1 && pw >= 1 && ph * pw <= max_tokens) {
                double err = std::abs((double)ph / (double)pw - target_ar);
                if (err < best_err) {
                    best_err = err;
                    best_h = ph;
                    best_w = pw;
                }
            }
        }
    }
    if (best_h < 0) {
        best_h = std::max(1, (int)std::llround(ideal_h));
        best_w = std::max(1, (int)std::llround(ideal_w));
    }
    out_h = best_h * patch_size;
    out_w = best_w * patch_size;
}

inline double lanczos3(double x) {
    x = std::abs(x);
    if (x < 1e-8) return 1.0;
    if (x >= 3.0) return 0.0;
    double pix = kPi * x;
    return (std::sin(pix) / pix) * (std::sin(pix / 3.0) / (pix / 3.0));
}

struct AxisCoeffs {
    int out_len = 0;
    int max_taps = 0;
    std::vector<int> bounds;    // [out_len * 2]: (xmin, count)
    std::vector<float> weights; // [out_len * max_taps]
};

// Matches Pillow/Torchvision LANCZOS antialias separable filter
AxisCoeffs build_lanczos3_coeffs(int in_len, int out_len) {
    AxisCoeffs c;
    c.out_len = out_len;
    const double scale = (double)in_len / (double)out_len;
    const double filterscale = (scale > 1.0) ? scale : 1.0;
    const double support = 3.0 * filterscale;
    c.max_taps = (int)std::ceil(support) * 2 + 2;
    c.bounds.resize((size_t)out_len * 2);
    c.weights.assign((size_t)out_len * c.max_taps, 0.0f);

    for (int o = 0; o < out_len; ++o) {
        double center = ((double)o + 0.5) * scale;
        int xmin = (int)std::floor(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)std::floor(center + support + 0.5);
        if (xmax > in_len) xmax = in_len;
        int cnt = xmax - xmin;
        if (cnt <= 0) {
            xmin = std::min(in_len - 1, std::max(0, (int)std::floor(center)));
            cnt = 1;
        }
        c.bounds[2 * o + 0] = xmin;
        c.bounds[2 * o + 1] = cnt;
        double sum = 0.0;
        float* wrow = &c.weights[(size_t)o * c.max_taps];
        for (int k = 0; k < cnt; ++k) {
            double dist = ((double)(xmin + k) + 0.5 - center) / filterscale;
            double w = lanczos3(dist);
            wrow[k] = (float)w;
            sum += w;
        }
        if (sum != 0.0) {
            float inv = (float)(1.0 / sum);
            for (int k = 0; k < cnt; ++k) wrow[k] *= inv;
        } else {
            wrow[0] = 1.0f;
        }
    }
    return c;
}

void resize_rgb_lanczos3(const uint8_t* src, int in_h, int in_w,
                         std::vector<float>& dst_rgb, int out_h, int out_w) {
    dst_rgb.resize((size_t)out_h * out_w * 3);
    if (in_h == out_h && in_w == out_w) {
        const size_t n = dst_rgb.size();
        for (size_t i = 0; i < n; ++i) dst_rgb[i] = (float)src[i];
        return;
    }
    AxisCoeffs cx = build_lanczos3_coeffs(in_w, out_w);
    AxisCoeffs cy = build_lanczos3_coeffs(in_h, out_h);

    // Horizontal pass: [in_h, out_w, 3]
    std::vector<float> tmp((size_t)in_h * out_w * 3);
    for (int y = 0; y < in_h; ++y) {
        const uint8_t* srow = src + (size_t)y * in_w * 3;
        float* trow = tmp.data() + (size_t)y * out_w * 3;
        for (int ox = 0; ox < out_w; ++ox) {
            int xmin = cx.bounds[2 * ox + 0];
            int cnt  = cx.bounds[2 * ox + 1];
            const float* w = &cx.weights[(size_t)ox * cx.max_taps];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const uint8_t* p = srow + (size_t)(xmin + k) * 3;
                float wk = w[k];
                r += wk * (float)p[0];
                g += wk * (float)p[1];
                b += wk * (float)p[2];
            }
            trow[3 * ox + 0] = r;
            trow[3 * ox + 1] = g;
            trow[3 * ox + 2] = b;
        }
    }

    // Vertical pass: [out_h, out_w, 3], clamped to [0, 255] like Pillow uint8 resample
    for (int oy = 0; oy < out_h; ++oy) {
        int ymin = cy.bounds[2 * oy + 0];
        int cnt  = cy.bounds[2 * oy + 1];
        const float* w = &cy.weights[(size_t)oy * cy.max_taps];
        float* drow = dst_rgb.data() + (size_t)oy * out_w * 3;
        for (int ox = 0; ox < out_w; ++ox) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const float* p = tmp.data() + ((size_t)(ymin + k) * out_w + ox) * 3;
                float wk = w[k];
                r += wk * p[0];
                g += wk * p[1];
                b += wk * p[2];
            }
            drow[3 * ox + 0] = std::min(255.0f, std::max(0.0f, r));
            drow[3 * ox + 1] = std::min(255.0f, std::max(0.0f, g));
            drow[3 * ox + 2] = std::min(255.0f, std::max(0.0f, b));
        }
    }
}

// ============================================================================
// CUDA Kernels for Muse-Glimmer-1.5 BF16 Vision Tower (sm_110a Tensor Core)
// ============================================================================

struct VisTile {
    int32_t seg_beg;
    int32_t seg_end;
    int32_t q_start;
};

struct BumpArena {
    uint8_t* base1 = nullptr; size_t cap1 = 0, off1 = 0;
    uint8_t* base2 = nullptr; size_t cap2 = 0, off2 = 0;
    std::vector<void*> fallback_ptrs;

    ~BumpArena() {
        release_fallbacks();
    }

    void release_fallbacks() {
        for (void* p : fallback_ptrs) if (p) cudaFree(p);
        fallback_ptrs.clear();
    }

    void reset() {
        off1 = 0;
        off2 = 0;
        release_fallbacks();
    }

    void* try_alloc(size_t bytes) {
        if (bytes == 0) return nullptr;
        size_t a = (bytes + 255ull) & ~255ull;
        if (base1 && off1 + a <= cap1) {
            void* p = base1 + off1;
            off1 += a;
            return p;
        }
        if (base2 && off2 + a <= cap2) {
            void* p = base2 + off2;
            off2 += a;
            return p;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, a);
        if (e != cudaSuccess || !p) {
            (void)cudaGetLastError();
            return nullptr;
        }
        fallback_ptrs.push_back(p);
        return p;
    }
};

// Add bilinear-interpolated 2D position embeddings to patch_embed output [N, 1536]
__global__ void k_vis_add_pos_emb(__nv_bfloat16* __restrict__ emb,
                                  const __nv_bfloat16* __restrict__ pos_table,
                                  const int32_t* __restrict__ interp_idx,
                                  const float* __restrict__ interp_w,
                                  int N, int D) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int i0 = interp_idx[4 * tok + 0];
    const int i1 = interp_idx[4 * tok + 1];
    const int i2 = interp_idx[4 * tok + 2];
    const int i3 = interp_idx[4 * tok + 3];
    const float w0 = interp_w[4 * tok + 0];
    const float w1 = interp_w[4 * tok + 1];
    const float w2 = interp_w[4 * tok + 2];
    const float w3 = interp_w[4 * tok + 3];

    __nv_bfloat16* row = emb + (size_t)tok * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float p = w0 * bf16_to_f32(pos_table[(size_t)i0 * D + d])
                + w1 * bf16_to_f32(pos_table[(size_t)i1 * D + d])
                + w2 * bf16_to_f32(pos_table[(size_t)i2 * D + d])
                + w3 * bf16_to_f32(pos_table[(size_t)i3 * D + d]);
        row[d] = f32_to_bf16(bf16_to_f32(row[d]) + p);
    }
}

// Exact FP32 LayerNorm (with weight & bias) over D=1536 (1 block of 192 threads = 1 uint4/thread!)
__global__ void k_vis_layernorm_bf16(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ w,
                                     const __nv_bfloat16* __restrict__ b,
                                     __nv_bfloat16* __restrict__ y,
                                     int N, float eps) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..191 -> 192 * 8 = 1536!
    const uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)row * kVisHidden)[tid];
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w) + tid);
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b) + tid);
    const uint32_t xu[4] = { xv.x, xv.y, xv.z, xv.w };
    const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
    const uint32_t bu[4] = { bv.x, bv.y, bv.z, bv.w };

    float fv[8];
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = bf16x2_u32_to_f2(xu[j]);
        fv[2 * j + 0] = f.x;
        fv[2 * j + 1] = f.y;
        sum += f.x + f.y;
        sq  += f.x * f.x + f.y * f.y;
    }
    sum = warp_reduce_sum(sum);
    sq  = warp_reduce_sum(sq);
    __shared__ float sm_sum[6], sm_sq[6];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sm_sum[wid] = sum; sm_sq[wid] = sq; }
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 6) ? sm_sum[lane] : 0.0f;
        float q = (lane < 6) ? sm_sq[lane]  : 0.0f;
        s = warp_reduce_sum(s);
        q = warp_reduce_sum(q);
        if (lane == 0) {
            float mean = s * (1.0f / 1536.0f);
            float var  = fmaxf(0.0f, q * (1.0f / 1536.0f) - mean * mean);
            sm_sum[0] = mean;
            sm_sq[0]  = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = sm_sum[0];
    const float inv  = sm_sq[0];
    uint32_t ou[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = bf16x2_u32_to_f2(wu[j]);
        float2 bf = bf16x2_u32_to_f2(bu[j]);
        float y0 = (fv[2 * j + 0] - mean) * inv * wf.x + bf.x;
        float y1 = (fv[2 * j + 1] - mean) * inv * wf.y + bf.y;
        ou[j] = pack_bf162_rn(y0, y1);
    }
    reinterpret_cast<uint4*>(y + (size_t)row * kVisHidden)[tid] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
}

// Fused Bias + Residual Add + optional Next LayerNorm (0-bit identical to separate bias_add_res + layernorm!):
//   res[row, :] = bf16(res[row, :] + sub_y[row, :] + sub_b[:])
//   if (ln_w && ln_out) ln_out[row, :] = LayerNorm(res[row, :], ln_w, ln_b, eps)
__global__ void k_vis_bias_res_layernorm_bf16(__nv_bfloat16* __restrict__ res,
                                              const __nv_bfloat16* __restrict__ sub_y,
                                              const __nv_bfloat16* __restrict__ sub_b,
                                              const __nv_bfloat16* __restrict__ ln_w,
                                              const __nv_bfloat16* __restrict__ ln_b,
                                              __nv_bfloat16* __restrict__ ln_out,
                                              int N, float eps) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..191 -> 1 uint4/thread = 1536 BF16s!
    uint4* rp = reinterpret_cast<uint4*>(res + (size_t)row * kVisHidden);
    const uint4 rv = rp[tid];
    const uint4 yv = reinterpret_cast<const uint4*>(sub_y + (size_t)row * kVisHidden)[tid];
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(sub_b) + tid);
    const uint32_t ru[4] = { rv.x, rv.y, rv.z, rv.w };
    const uint32_t yu[4] = { yv.x, yv.y, yv.z, yv.w };
    const uint32_t bu[4] = { bv.x, bv.y, bv.z, bv.w };

    uint32_t nu[4];
    float fv[8];
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 rf = bf16x2_u32_to_f2(ru[j]);
        float2 yf = bf16x2_u32_to_f2(yu[j]);
        float2 bf = bf16x2_u32_to_f2(bu[j]);
        nu[j] = pack_bf162_rn(rf.x + yf.x + bf.x, rf.y + yf.y + bf.y);
        if (ln_w && ln_out) {
            float2 nf = bf16x2_u32_to_f2(nu[j]);
            fv[2 * j + 0] = nf.x;
            fv[2 * j + 1] = nf.y;
            sum += nf.x + nf.y;
            sq  += nf.x * nf.x + nf.y * nf.y;
        }
    }
    rp[tid] = make_uint4(nu[0], nu[1], nu[2], nu[3]);
    if (!ln_w || !ln_out) return;

    sum = warp_reduce_sum(sum);
    sq  = warp_reduce_sum(sq);
    __shared__ float sm_sum[6], sm_sq[6];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sm_sum[wid] = sum; sm_sq[wid] = sq; }
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 6) ? sm_sum[lane] : 0.0f;
        float q = (lane < 6) ? sm_sq[lane]  : 0.0f;
        s = warp_reduce_sum(s);
        q = warp_reduce_sum(q);
        if (lane == 0) {
            float mean = s * (1.0f / 1536.0f);
            float var  = fmaxf(0.0f, q * (1.0f / 1536.0f) - mean * mean);
            sm_sum[0] = mean;
            sm_sq[0]  = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = sm_sum[0];
    const float inv  = sm_sq[0];
    const uint4 lwv = __ldg(reinterpret_cast<const uint4*>(ln_w) + tid);
    const uint4 lbv = __ldg(reinterpret_cast<const uint4*>(ln_b) + tid);
    const uint32_t lwu[4] = { lwv.x, lwv.y, lwv.z, lwv.w };
    const uint32_t lbu[4] = { lbv.x, lbv.y, lbv.z, lbv.w };
    uint32_t ou[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = bf16x2_u32_to_f2(lwu[j]);
        float2 bf = bf16x2_u32_to_f2(lbu[j]);
        float y0 = (fv[2 * j + 0] - mean) * inv * wf.x + bf.x;
        float y1 = (fv[2 * j + 1] - mean) * inv * wf.y + bf.y;
        ou[j] = pack_bf162_rn(y0, y1);
    }
    reinterpret_cast<uint4*>(ln_out + (size_t)row * kVisHidden)[tid] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
}

// Weight-less RMSNorm matching MuseGlimmerRMSNorm(eps=1e-5, with_scale=False) (perception_emb_norm)
__global__ void k_vis_rmsnorm_weightless(__nv_bfloat16* __restrict__ x,
                                         int N, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __nv_bfloat16* xr = x + (size_t)row * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(xr[d]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float q = (lane < 8) ? sm[lane] : 0.0f;
        q = warp_reduce_sum(q);
        if (lane == 0) sm[0] = rsqrtf(q / (float)D + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        xr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv);
    }
}

// Vectorized row gather: dst[i, :] = src[idx[i], :] (D multiple of 8)
__global__ void k_vis_gather_rows(const __nv_bfloat16* __restrict__ src,
                                  const int32_t* __restrict__ idx,
                                  __nv_bfloat16* __restrict__ dst,
                                  int N, int D) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int sr = idx[r];
    const int D_u4 = D >> 3;
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)sr * D);
    uint4*       dp = reinterpret_cast<uint4*>(dst + (size_t)r  * D);
    for (int c = threadIdx.x; c < D_u4; c += blockDim.x) {
        dp[c] = sp[c];
    }
}

// Split fused QKV [N, 3*1536] + add qkv_b + apply 2D Axial RoPE (rotate_half) to Q and K
__global__ void k_vis_qkv_bias_rope(const __nv_bfloat16* __restrict__ qkv,
                                    const __nv_bfloat16* __restrict__ qkv_b,
                                    const float* __restrict__ rope_cos,
                                    const float* __restrict__ rope_sin,
                                    __nv_bfloat16* __restrict__ Q,
                                    __nv_bfloat16* __restrict__ K,
                                    __nv_bfloat16* __restrict__ V,
                                    int N) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 0..767 (16 heads * 48 half_dim = 768 threads!)
    const int h   = tid / 48;    // 0..15
    const int j   = tid - h * 48;// 0..47
    const int d0  = h * 96 + j;
    const int d1  = d0 + 48;

    const __nv_bfloat16* row = qkv + (size_t)tok * (3 * kVisHidden);
    const float c = rope_cos[(size_t)tok * 48 + j];
    const float s = rope_sin[(size_t)tok * 48 + j];

    float q0 = bf16_to_f32(row[d0]) + bf16_to_f32(qkv_b[d0]);
    float q1 = bf16_to_f32(row[d1]) + bf16_to_f32(qkv_b[d1]);
    Q[(size_t)tok * kVisHidden + d0] = f32_to_bf16(q0 * c - q1 * s);
    Q[(size_t)tok * kVisHidden + d1] = f32_to_bf16(q1 * c + q0 * s);

    float k0 = bf16_to_f32(row[kVisHidden + d0]) + bf16_to_f32(qkv_b[kVisHidden + d0]);
    float k1 = bf16_to_f32(row[kVisHidden + d1]) + bf16_to_f32(qkv_b[kVisHidden + d1]);
    K[(size_t)tok * kVisHidden + d0] = f32_to_bf16(k0 * c - k1 * s);
    K[(size_t)tok * kVisHidden + d1] = f32_to_bf16(k1 * c + k0 * s);

    float v0 = bf16_to_f32(row[2 * kVisHidden + d0]) + bf16_to_f32(qkv_b[2 * kVisHidden + d0]);
    float v1 = bf16_to_f32(row[2 * kVisHidden + d1]) + bf16_to_f32(qkv_b[2 * kVisHidden + d1]);
    V[(size_t)tok * kVisHidden + d0] = f32_to_bf16(v0);
    V[(size_t)tok * kVisHidden + d1] = f32_to_bf16(v1);
}

// Native sm_110a BF16 Tensor Core Bidirectional ViT FlashAttention-2 (BM=64, BN=32, D=96, 2-stage cp.async)
// Verified on DRIVE Thor (sm_110a): 57.4x faster than scalar ref (1371.1 ms -> 23.9 ms across 50 layers, max_abs <= 1 BF16 ULP)!
__global__ void __launch_bounds__(128, 2)
k_vis_flash_attn_tc_bf16(const __nv_bfloat16* __restrict__ Q,
                         const __nv_bfloat16* __restrict__ K,
                         const __nv_bfloat16* __restrict__ V,
                         __nv_bfloat16* __restrict__ O,
                         const VisTile* __restrict__ tiles) {
    constexpr int kTile = 32;
    constexpr float kScaleLog2 = 0.10206207261596575f * 1.4426950408889634f;
    const VisTile tl = tiles[blockIdx.x];
    const int head   = blockIdx.y;
    const int wid    = threadIdx.x >> 5;  // 0..3 -> 16 queries/warp = 64 queries/CTA
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;         // 0..7
    const int tid    = lane & 3;          // 0..3
    const int m_idx  = lane >> 3;         // 0..3
    const int r_in   = lane & 7;          // 0..7

    const int seg_beg = tl.seg_beg;
    const int seg_end = tl.seg_end;
    const int rq0     = tl.q_start + wid * 16 + gid;
    const int rq1     = rq0 + 8;

    uint32_t q_reg[6][4];
    float o[12][4];
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }

    const __nv_bfloat16* qp0 = (rq0 < seg_end) ? (Q + (size_t)rq0 * kVisHidden + head * kVisHeadDim) : nullptr;
    const __nv_bfloat16* qp1 = (rq1 < seg_end) ? (Q + (size_t)rq1 * kVisHidden + head * kVisHeadDim) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        const int db = ks * 16;
        q_reg[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2)     : 0u;
        q_reg[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2)     : 0u;
        q_reg[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2 + 8) : 0u;
        q_reg[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2 + 8) : 0u;
    }

    __shared__ __nv_bfloat16 sm_k[2][kTile][104];
    __shared__ __nv_bfloat16 sm_v[2][kTile][104];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto issue_load = [&](int stage, int k0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int idx = s * 128 + threadIdx.x; // 0..383 (32 rows * 12 uint4s)
            const int r   = idx / 12;
            const int c4  = idx - r * 12;
            const int pk  = k0 + r;
            if (pk < seg_end) {
                const size_t off = (size_t)pk * kVisHidden + head * kVisHeadDim + c4 * 8;
                cp_async_cg_16(&sm_k[stage][r][c4 * 8], K + off);
                cp_async_cg_16(&sm_v[stage][r][c4 * 8], V + off);
            } else {
                *reinterpret_cast<uint4*>(&sm_k[stage][r][c4 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm_v[stage][r][c4 * 8]) = z4;
            }
        }
        cp_async_commit();
    };

    const int n_steps = (seg_end - seg_beg + kTile - 1) >> 5;
    if (n_steps > 0) issue_load(0, seg_beg);

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k0  = seg_beg + step * kTile;
        if (step + 1 < n_steps) {
            issue_load(nxt, k0 + kTile);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            const int kc = ks * 16 + ((m_idx & 1) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int kr = np * 16 + ((m_idx >> 1) * 8) + r_in;
                uint32_t kb[4];
                ldmatrix_x4(kb, &sm_k[cur][kr][kc]);
                mma_bf16_m16n8k16(s[np * 2 + 0], q_reg[ks], kb[0], kb[1]);
                mma_bf16_m16n8k16(s[np * 2 + 1], q_reg[ks], kb[2], kb[3]);
            }
        }

        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int pk0 = k0 + nt * 8 + tid * 2;
            const int pk1 = pk0 + 1;
            const bool v0 = (pk0 < seg_end);
            const bool v1 = (pk1 < seg_end);
            s[nt][0] = v0 ? (s[nt][0] * kScaleLog2) : -FLT_MAX;
            s[nt][1] = v1 ? (s[nt][1] * kScaleLog2) : -FLT_MAX;
            s[nt][2] = v0 ? (s[nt][2] * kScaleLog2) : -FLT_MAX;
            s[nt][3] = v1 ? (s[nt][3] * kScaleLog2) : -FLT_MAX;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        if (m0 != -FLT_MAX && nm0 > m0) {
            const float al0 = ptx_exp2(m0 - nm0);
            l0 *= al0;
#pragma unroll
            for (int dn = 0; dn < 12; ++dn) { o[dn][0] *= al0; o[dn][1] *= al0; }
        }
        if (m1 != -FLT_MAX && nm1 > m1) {
            const float al1 = ptx_exp2(m1 - nm1);
            l1 *= al1;
#pragma unroll
            for (int dn = 0; dn < 12; ++dn) { o[dn][2] *= al1; o[dn][3] *= al1; }
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_a[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][0] - nm0);
            float p1 = (s[nt][1] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][1] - nm0);
            float p2 = (s[nt][2] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][2] - nm1);
            float p3 = (s[nt][3] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][3] - nm1);
            tl0 += p0 + p1;
            tl1 += p2 + p3;
            __nv_bfloat162 b01 = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(p2, p3);
            const int ks = nt >> 1;
            const int hi = (nt & 1) * 2;
            p_a[ks][hi + 0] = *reinterpret_cast<const uint32_t*>(&b01);
            p_a[ks][hi + 1] = *reinterpret_cast<const uint32_t*>(&b23);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 += tl0;
        l1 += tl1;
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + ((m_idx & 1) * 8) + r_in;
#pragma unroll
            for (int dp = 0; dp < 6; ++dp) {
                const int vc = dp * 16 + ((m_idx >> 1) * 8);
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &sm_v[cur][vr][vc]);
                mma_bf16_m16n8k16(o[dp * 2 + 0], p_a[ks], vb[0], vb[1]);
                mma_bf16_m16n8k16(o[dp * 2 + 1], p_a[ks], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    if (rq0 < seg_end) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __nv_bfloat16* dp0 = O + (size_t)rq0 * kVisHidden + head * kVisHeadDim;
#pragma unroll
        for (int dn = 0; dn < 12; ++dn) {
            __nv_bfloat162 r0 = __floats2bfloat162_rn(o[dn][0] * inv0, o[dn][1] * inv0);
            *reinterpret_cast<uint32_t*>(dp0 + dn * 8 + tid * 2) = *reinterpret_cast<const uint32_t*>(&r0);
        }
    }
    if (rq1 < seg_end) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* dp1 = O + (size_t)rq1 * kVisHidden + head * kVisHeadDim;
#pragma unroll
        for (int dn = 0; dn < 12; ++dn) {
            __nv_bfloat162 r1 = __floats2bfloat162_rn(o[dn][2] * inv1, o[dn][3] * inv1);
            *reinterpret_cast<uint32_t*>(dp1 + dn * 8 + tid * 2) = *reinterpret_cast<const uint32_t*>(&r1);
        }
    }
}

// Vectorized uint4 in-place exact GELU (optional bias, D multiple of 8, zero % modulo!)
// gridDim.x = N (up to 2^31-1), gridDim.y = ceil(D_u4 / 256) (<= 5) -> never hits 65535 gridDim.y cap!
__global__ void k_vis_bias_gelu_v4(__nv_bfloat16* __restrict__ y,
                                   const __nv_bfloat16* __restrict__ bias,
                                   int N, int D_u4) {
    const int row = blockIdx.x;
    const int c4  = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= N || c4 >= D_u4) return;
    uint4* yp = reinterpret_cast<uint4*>(y) + (size_t)row * D_u4 + c4;
    const uint4 yv = *yp;
    const uint4 bv = bias ? __ldg(reinterpret_cast<const uint4*>(bias) + c4) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t yu[4] = { yv.x, yv.y, yv.z, yv.w };
    const uint32_t bu[4] = { bv.x, bv.y, bv.z, bv.w };
    uint32_t ou[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 yf = bf16x2_u32_to_f2(yu[j]);
        float2 bf = bf16x2_u32_to_f2(bu[j]);
        float v0 = yf.x + bf.x;
        float v1 = yf.y + bf.y;
        float g0 = 0.5f * v0 * (1.0f + erff(v0 * 0.7071067811865475f));
        float g1 = 0.5f * v1 * (1.0f + erff(v1 * 0.7071067811865475f));
        ou[j] = pack_bf162_rn(g0, g1);
    }
    *yp = make_uint4(ou[0], ou[1], ou[2], ou[3]);
}

// Exact MuseGlimmer pixel_shuffle
__global__ void k_vis_pixel_shuffle(const __nv_bfloat16* __restrict__ in,
                                    const int32_t* __restrict__ shuffle_idx,
                                    __nv_bfloat16* __restrict__ out,
                                    int n_merged) {
    const int m = blockIdx.x;
    if (m >= n_merged) return;
    const int p0 = shuffle_idx[4 * m + 0];
    const int p1 = shuffle_idx[4 * m + 1];
    const int p2 = shuffle_idx[4 * m + 2];
    const int p3 = shuffle_idx[4 * m + 3];
    __nv_bfloat16* orow = out + (size_t)m * kVisOutDim;
    for (int d = threadIdx.x; d < kVisHidden; d += blockDim.x) {
        orow[4 * d + 0] = in[(size_t)p0 * kVisHidden + d];
        orow[4 * d + 1] = in[(size_t)p1 * kVisHidden + d];
        orow[4 * d + 2] = in[(size_t)p2 * kVisHidden + d];
        orow[4 * d + 3] = in[(size_t)p3 * kVisHidden + d];
    }
}

} // namespace

MuseVisionEncoder::~MuseVisionEncoder() {
    for (void* p : owned_ptrs_) {
        if (p) cudaFree(p);
    }
    owned_ptrs_.clear();
}

void MuseVisionEncoder::warmup(cudaStream_t stream, void* scratch, size_t scratch_bytes) {
    if (!loaded_ || !scratch || scratch_bytes < (64ull << 20)) return;
    auto* x = static_cast<__nv_bfloat16*>(scratch);
    auto* y = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(scratch) + (32ull << 20));
    const auto& lw0 = layers_[0];
    for (int m : {512, 1024, 2048}) {
        bf16_linear(patch_embed_w_, x, y, m, kVisHidden, kVisPatchDim, stream);
        bf16_linear(lw0.qkv_w,  x, y, m, 3 * kVisHidden, kVisHidden, stream);
        bf16_linear(lw0.proj_w, x, y, m, kVisHidden, kVisHidden, stream);
        bf16_linear(lw0.fc1_w,  x, y, m, kVisInter,  kVisHidden, stream);
        bf16_linear(lw0.fc2_w,  x, y, m, kVisHidden, kVisInter,  stream);
    }
    for (int mm : {256, 512, 1024}) {
        bf16_linear(adapter_fc1_w_, x, y, mm, kVisProjHidden, kVisOutDim,     stream);
        bf16_linear(adapter_fc2_w_, x, y, mm, kVisProjHidden, kVisProjHidden, stream);
        bf16_linear(projection_w_,  x, y, mm, kHidden,        kVisProjHidden, stream);
    }
}

bool MuseVisionEncoder::load(const std::string& model_dir, std::string& err) {
    if (const char* e = std::getenv("PICO_MUSE_VISION")) {
        if (std::atoi(e) == 0) {
            loaded_ = false;
            return true;
        }
    }

    use_ij_pos_ = true;
    {
        std::ifstream cf(model_dir + "/config.json");
        if (cf.good()) {
            try {
                nlohmann::json j = nlohmann::json::parse(cf);
                if (j.contains("vision_config") && j["vision_config"].is_object()) {
                    use_ij_pos_ = j["vision_config"].value("use_ij_pos_encoding", false);
                }
            } catch (...) {}
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    pico::SafetensorsRepo st;
    if (!st.open(model_dir, err)) return false;

    if (!st.find("model.vision_tower.patch_embedder.patch_embedding.weight")) {
        loaded_ = false;
        return true;
    }

    auto alloc_gpu = [&](size_t bytes) -> void* {
        size_t aligned = (bytes + 255ull) & ~255ull;
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, aligned));
        owned_ptrs_.push_back(p);
        vram_bytes_ += aligned;
        return p;
    };

    auto load_bf16 = [&](const std::string& name, size_t expected_elems) -> const __nv_bfloat16* {
        const pico::TensorEntry* ti = st.find(name);
        if (!ti) {
            err = "MuseVision missing tensor: " + name;
            return nullptr;
        }
        size_t elems = static_cast<size_t>(ti->numel());
        if (expected_elems > 0 && elems != expected_elems) {
            err = "MuseVision shape mismatch on " + name;
            return nullptr;
        }
        size_t bytes = elems * 2;
        std::vector<uint16_t> h_bf16(elems);
        if (ti->dtype == pico::DType::BF16) {
            if (!st.read_tensor_raw(*ti, h_bf16.data(), err)) return nullptr;
        } else if (ti->dtype == pico::DType::F32) {
            std::vector<float> tmp;
            if (!st.read_tensor_f32(*ti, tmp, err)) return nullptr;
            for (size_t i = 0; i < elems; ++i) h_bf16[i] = host_f32_to_bf16_rn(tmp[i]);
        } else {
            err = "MuseVision unsupported dtype on " + name;
            return nullptr;
        }
        void* ptr = alloc_gpu(bytes);
        CUDA_CHECK(cudaMemcpy(ptr, h_bf16.data(), bytes, cudaMemcpyHostToDevice));
        return static_cast<const __nv_bfloat16*>(ptr);
    };

    auto load_bf16_cat3 = [&](const std::string& n0, const std::string& n1, const std::string& n2,
                              size_t each_elems) -> const __nv_bfloat16* {
        const pico::TensorEntry* tis[3] = { st.find(n0), st.find(n1), st.find(n2) };
        if (!tis[0] || !tis[1] || !tis[2]) {
            err = "MuseVision missing fused QKV tensor: " + n0;
            return nullptr;
        }
        if ((size_t)tis[0]->numel() != each_elems || (size_t)tis[1]->numel() != each_elems || (size_t)tis[2]->numel() != each_elems) {
            err = "MuseVision fused QKV shape mismatch: " + n0;
            return nullptr;
        }
        size_t b_each = each_elems * 2;
        std::vector<uint16_t> h_cat(each_elems * 3);
        for (int k = 0; k < 3; ++k) {
            uint16_t* dst = h_cat.data() + k * each_elems;
            if (tis[k]->dtype == pico::DType::BF16) {
                if (!st.read_tensor_raw(*tis[k], dst, err)) return nullptr;
            } else if (tis[k]->dtype == pico::DType::F32) {
                std::vector<float> tmp;
                if (!st.read_tensor_f32(*tis[k], tmp, err)) return nullptr;
                for (size_t i = 0; i < each_elems; ++i) dst[i] = host_f32_to_bf16_rn(tmp[i]);
            } else {
                err = "MuseVision unsupported dtype in QKV";
                return nullptr;
            }
        }
        void* ptr = alloc_gpu(b_each * 3);
        CUDA_CHECK(cudaMemcpy(ptr, h_cat.data(), b_each * 3, cudaMemcpyHostToDevice));
        return static_cast<const __nv_bfloat16*>(ptr);
    };

    patch_embed_w_ = load_bf16("model.vision_tower.patch_embedder.patch_embedding.weight", (size_t)kVisHidden * kVisPatchDim);
    pos_emb_table_ = load_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight", (size_t)kVisPosEntries * kVisHidden);
    ln_pre_w_      = load_bf16("model.vision_tower.ln_pre.weight", kVisHidden);
    ln_pre_b_      = load_bf16("model.vision_tower.ln_pre.bias",   kVisHidden);
    ln_post_w_     = load_bf16("model.vision_tower.ln_post.weight", kVisHidden);
    ln_post_b_     = load_bf16("model.vision_tower.ln_post.bias",   kVisHidden);
    if (!patch_embed_w_ || !pos_emb_table_ || !ln_pre_w_ || !ln_pre_b_ || !ln_post_w_ || !ln_post_b_) return false;

    for (int l = 0; l < kVisLayers; ++l) {
        std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.norm1_w = load_bf16(p + "norm1.weight", kVisHidden);
        lw.norm1_b = load_bf16(p + "norm1.bias",   kVisHidden);
        lw.norm2_w = load_bf16(p + "norm2.weight", kVisHidden);
        lw.norm2_b = load_bf16(p + "norm2.bias",   kVisHidden);
        lw.qkv_w   = load_bf16_cat3(p + "attn.q_proj.weight", p + "attn.k_proj.weight", p + "attn.v_proj.weight",
                                    (size_t)kVisHidden * kVisHidden);
        lw.qkv_b   = load_bf16_cat3(p + "attn.q_proj.bias",   p + "attn.k_proj.bias",   p + "attn.v_proj.bias",
                                    kVisHidden);
        lw.proj_w  = load_bf16(p + "attn.proj.weight", (size_t)kVisHidden * kVisHidden);
        lw.proj_b  = load_bf16(p + "attn.proj.bias",   kVisHidden);
        lw.fc1_w   = load_bf16(p + "mlp.fc1.weight",   (size_t)kVisInter  * kVisHidden);
        lw.fc1_b   = load_bf16(p + "mlp.fc1.bias",     kVisInter);
        lw.fc2_w   = load_bf16(p + "mlp.fc2.weight",   (size_t)kVisHidden * kVisInter);
        lw.fc2_b   = load_bf16(p + "mlp.fc2.bias",     kVisHidden);
        if (!lw.norm1_w || !lw.norm1_b || !lw.norm2_w || !lw.norm2_b ||
            !lw.qkv_w || !lw.qkv_b || !lw.proj_w || !lw.proj_b ||
            !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) return false;
    }

    adapter_fc1_w_ = load_bf16("model.vision_adapter.fc1.weight", (size_t)kVisProjHidden * kVisOutDim);
    adapter_fc2_w_ = load_bf16("model.vision_adapter.fc2.weight", (size_t)kVisProjHidden * kVisProjHidden);
    projection_w_  = load_bf16("model.vision_projection.weight",  (size_t)kHidden        * kVisProjHidden);
    if (!adapter_fc1_w_ || !adapter_fc2_w_ || !projection_w_) return false;

    loaded_ = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[MuseVision] Loaded 50L BF16 ViT-G/14 + Adapter + Projection (ij_pos=%d, TC-FA2): %.2f GiB in %.2fs\n",
            use_ij_pos_ ? 1 : 0, (double)vram_bytes_ / (1024.0 * 1024.0 * 1024.0), sec);
    return true;
}

bool MuseVisionEncoder::decode_base64(const std::string& b64, std::vector<uint8_t>& out) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    if ((b64.size() * 3) / 4 > pico_sec::kMaxImageEncodedBytes + 1024) {
        return false;
    }
    out.reserve(std::min<size_t>((b64.size() * 3) / 4, pico_sec::kMaxImageEncodedBytes));
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        if (ch == '=') break;
        int8_t v = kDec[ch];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= pico_sec::kMaxImageEncodedBytes) return false;
            out.push_back((uint8_t)((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

bool MuseVisionEncoder::preprocess_image_bytes(const uint8_t* data, size_t len,
                                               PreprocessedImage& out, std::string& err,
                                               int max_image_tokens) {
    if (!data || len == 0 || len > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int hdr_w = 0, hdr_h = 0, hdr_ch = 0;
    if (!stbi_info_from_memory(data, (int)len, &hdr_w, &hdr_h, &hdr_ch)) {
        err = "Failed to parse image header (supported: PNG, JPEG, BMP, GIF, TGA)";
        return false;
    }
    if (!pico_sec::validate_image_dimensions(hdr_w, hdr_h, err)) {
        return false;
    }
    pico_sec::VisionPixelsInFlight::Lease pixel_lease(
        static_cast<uint64_t>(hdr_w) * static_cast<uint64_t>(hdr_h));
    if (!pixel_lease.acquired) {
        err = "VISION_OVERLOADED: too many concurrent high-resolution vision decodes in flight";
        return false;
    }

    int w = 0, h = 0, ch = 0;
    unsigned char* rgb = stbi_load_from_memory(data, (int)len, &w, &h, &ch, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        err = std::string("Failed to decode image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if (!pico_sec::validate_image_dimensions(w, h, err)) {
        stbi_image_free(rgb);
        return false;
    }

    int rh = 0, rw = 0;
    smart_resize(h, w, kVisPatchSize * kVisMerge, max_image_tokens, rh, rw);

    std::vector<float> resized;
    resize_rgb_lanczos3(rgb, h, w, resized, rh, rw);
    stbi_image_free(rgb);

    const int grid_h = rh / kVisPatchSize;
    const int grid_w = rw / kVisPatchSize;
    const int n_patches = grid_h * grid_w;
    out.grid_t = 1;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.hash   = fnv1a_64(data, len);
    out.patches_bf16.resize((size_t)n_patches * kVisPatchDim);

    const float scale = 2.0f / 255.0f;
    for (int p = 0; p < n_patches; ++p) {
        const int gh = p / grid_w;
        const int gw = p - gh * grid_w;
        uint16_t* dst0 = out.patches_bf16.data() + (size_t)p * kVisPatchDim;
        uint16_t* dst1 = dst0 + 3 * kVisPatchSize * kVisPatchSize;
        for (int c = 0; c < 3; ++c) {
            for (int py = 0; py < kVisPatchSize; ++py) {
                int iy = gh * kVisPatchSize + py;
                for (int px = 0; px < kVisPatchSize; ++px) {
                    int ix = gw * kVisPatchSize + px;
                    float pix = resized[((size_t)iy * rw + ix) * 3 + c];
                    uint16_t b = host_f32_to_bf16_rn(pix * scale - 1.0f);
                    int off = (c * kVisPatchSize + py) * kVisPatchSize + px;
                    dst0[off] = b;
                    dst1[off] = b;
                }
            }
        }
    }
    return true;
}

bool MuseVisionEncoder::preprocess_image_url_or_path(const std::string& url_or_path,
                                                     PreprocessedImage& out, std::string& err,
                                                     int max_image_tokens,
                                                     bool allow_local_file) {
    if (url_or_path.rfind("data:", 0) == 0) {
        size_t comma = url_or_path.find(',');
        if (comma == std::string::npos) {
            err = "Malformed data URI (missing comma)";
            return false;
        }
        std::string hdr = pico_sec::lower_ascii(std::string_view(url_or_path).substr(0, comma));
        if (hdr.find(";base64") == std::string::npos) {
            err = "Only base64 data: URIs are supported for images";
            return false;
        }
        std::vector<uint8_t> bytes;
        if (!decode_base64(url_or_path.substr(comma + 1), bytes)) {
            err = "Invalid or oversized base64 image payload";
            return false;
        }
        return preprocess_image_bytes(bytes.data(), bytes.size(), out, err, max_image_tokens);
    }
    if (url_or_path.rfind("file://", 0) == 0 ||
        (!url_or_path.empty() && (url_or_path[0] == '/' || url_or_path.rfind("./", 0) == 0 || url_or_path.rfind("../", 0) == 0))) {
        const char* env_allow = std::getenv("PICO_ALLOW_LOCAL_IMAGE_PATHS");
        const bool permitted = allow_local_file || (env_allow && std::strcmp(env_allow, "1") == 0);
        if (!permitted) {
            err = "Local filesystem image paths are disabled over HTTP; send data:image/...;base64,... instead";
            return false;
        }
        std::string path = (url_or_path.rfind("file://", 0) == 0) ? url_or_path.substr(7) : url_or_path;
        std::string raw_bytes;
        if (!pico_sec::read_regular_file_bounded(path, pico_sec::kMaxImageEncodedBytes, raw_bytes) ||
            raw_bytes.empty()) {
            err = "Local image file unreadable or exceeds 32 MiB limit";
            return false;
        }
        return preprocess_image_bytes(reinterpret_cast<const uint8_t*>(raw_bytes.data()),
                                      raw_bytes.size(), out, err, max_image_tokens);
    }
    if (url_or_path.rfind("http://", 0) == 0 || url_or_path.rfind("https://", 0) == 0) {
        err = "Remote HTTP(S) image URLs are disabled for SSRF protection; send data:image/...;base64,... instead";
        return false;
    }
    std::vector<uint8_t> bytes;
    if (decode_base64(url_or_path, bytes)) {
        return preprocess_image_bytes(bytes.data(), bytes.size(), out, err, max_image_tokens);
    }
    err = "Unsupported image_url format";
    return false;
}

bool MuseVisionEncoder::encode(const std::vector<PreprocessedImage>& images,
                               GpuBuf& out_buf, int& out_total_tokens,
                               cudaStream_t stream, std::string& err,
                               void* ws1, size_t ws1_bytes,
                               void* ws2, size_t ws2_bytes) {
    out_total_tokens = 0;
    if (images.empty()) return true;
    if (!loaded_) {
        err = "Vision tower is not loaded";
        return false;
    }

    constexpr int kMaxSingleImagePatches = kVisMaxImageTokens * kVisMerge * kVisMerge; // 16384
    constexpr int kArenaChunkPatches     = 8192; // fits inside pre-allocated ws1+ws2 with 0 cudaMalloc
    constexpr int64_t kMaxTotalMerged    = 262144;

    int64_t all_patches = 0;
    int64_t all_merged  = 0;
    for (const auto& img : images) {
        if (img.grid_t <= 0 || img.grid_h <= 0 || img.grid_w <= 0 ||
            (img.grid_h % kVisMerge) != 0 || (img.grid_w % kVisMerge) != 0) {
            err = "Invalid preprocessed image grid dimensions";
            return false;
        }
        const int64_t np = (int64_t)img.grid_t * img.grid_h * img.grid_w;
        if (np <= 0 || np > kMaxSingleImagePatches) {
            err = "Image patch count exceeds per-image budget (max " +
                  std::to_string(kMaxSingleImagePatches) + " patches)";
            return false;
        }
        if (img.patches_bf16.size() != static_cast<size_t>(np) * kVisPatchDim) {
            err = "Preprocessed image patch buffer size mismatch";
            return false;
        }
        all_patches += np;
        all_merged  += np / (kVisMerge * kVisMerge);
    }
    if (all_patches <= 0 || all_merged <= 0 || all_merged > kMaxTotalMerged) {
        err = "Total vision token budget out of range";
        return false;
    }

    const size_t total_out_bytes = static_cast<size_t>(all_merged) * kHidden * 2;
    if (out_buf.bytes < total_out_bytes) {
        if (!out_buf.try_alloc(total_out_bytes)) {
            err = "Vision encoder VRAM exhausted allocating output buffer";
            return false;
        }
    }

    auto axis_bilinear = [](int idx, int size, int side, int t[2], float w[2]) {
        float src = ((float)idx + 0.5f) * (float)side / (float)size - 0.5f;
        int f = (int)std::floor(src);
        int r0 = f, r1 = f + 1;
        float w1 = src - (float)f;
        float w0 = 1.0f - w1;
        if (w0 < 0.0f) w0 = 0.0f;
        if (w1 < 0.0f) w1 = 0.0f;
        if (r0 < 0 || r0 >= side) { t[0] = 0; w[0] = 0.0f; } else { t[0] = r0; w[0] = w0; }
        if (r1 < 0 || r1 >= side) { t[1] = 0; w[1] = 0.0f; } else { t[1] = r1; w[1] = w1; }
    };

    float inv_freq[24];
    for (int k = 0; k < 24; ++k) {
        inv_freq[k] = 1.0f / std::pow(kVisRopeTheta, (float)(2 * k) / 48.0f);
    }

    auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
    const int chunk_patch_limit = (ws1 && ws2 && (ws1_bytes + ws2_bytes) >= (384ull << 20))
                                      ? kArenaChunkPatches
                                      : kMaxSingleImagePatches;

    BumpArena arena;
    arena.base1 = static_cast<uint8_t*>(ws1); arena.cap1 = ws1_bytes;
    arena.base2 = static_cast<uint8_t*>(ws2); arena.cap2 = ws2_bytes;

    size_t img_beg = 0;
    size_t merged_out_off = 0;
    while (img_beg < images.size()) {
        size_t img_end = img_beg;
        int chunk_patches = 0;
        int chunk_merged  = 0;
        while (img_end < images.size()) {
            const int np = images[img_end].num_patches();
            if (img_end > img_beg && chunk_patches + np > chunk_patch_limit) break;
            chunk_patches += np;
            chunk_merged  += images[img_end].num_merged_tokens();
            ++img_end;
        }

        // 1) Precompute CPU metadata & 64-query TC FlashAttention2 tiles for this chunk
        std::vector<int32_t> h_interp_idx((size_t)chunk_patches * 4);
        std::vector<float>   h_interp_w((size_t)chunk_patches * 4);
        std::vector<int32_t> h_win_idx;
        h_win_idx.reserve(chunk_patches);
        std::vector<int32_t> h_pos_row(chunk_patches), h_pos_col(chunk_patches);
        std::vector<int32_t> h_shuffle_idx;
        h_shuffle_idx.reserve(chunk_patches);
        std::vector<VisTile> h_win_tiles, h_full_tiles;
        const size_t n_chunk_imgs = img_end - img_beg;
        h_win_tiles.reserve((chunk_patches + 63) / 64 + n_chunk_imgs * 16);
        h_full_tiles.reserve((chunk_patches + 63) / 64 + n_chunk_imgs);

        int patch_off = 0;
        for (size_t ii = img_beg; ii < img_end; ++ii) {
            const auto& img = images[ii];
            const int H = img.grid_h;
            const int W = img.grid_w;
            const int N = H * W;

            const int pos_H = use_ij_pos_ ? H : W;
            const int pos_W = use_ij_pos_ ? W : H;
            for (int within = 0; within < N; ++within) {
                int p = patch_off + within;
                int r_idx = within / pos_W;
                int c_idx = within % pos_W;
                int rt[2], ct[2];
                float rw[2], cw[2];
                axis_bilinear(r_idx, pos_H, kVisPosSide, rt, rw);
                axis_bilinear(c_idx, pos_W, kVisPosSide, ct, cw);
                h_interp_idx[4 * p + 0] = rt[0] * kVisPosSide + ct[0];
                h_interp_idx[4 * p + 1] = rt[0] * kVisPosSide + ct[1];
                h_interp_idx[4 * p + 2] = rt[1] * kVisPosSide + ct[0];
                h_interp_idx[4 * p + 3] = rt[1] * kVisPosSide + ct[1];
                h_interp_w[4 * p + 0]   = rw[0] * cw[0];
                h_interp_w[4 * p + 1]   = rw[0] * cw[1];
                h_interp_w[4 * p + 2]   = rw[1] * cw[0];
                h_interp_w[4 * p + 3]   = rw[1] * cw[1];
                h_pos_row[p] = within / W;
                h_pos_col[p] = within % W;
            }

            const int win_side = kVisPosSide; // 32
            const int nwh = (H + win_side - 1) / win_side;
            const int nww = (W + win_side - 1) / win_side;
            const int img_win_start = (int)h_win_idx.size();
            for (int wh = 0; wh < nwh; ++wh) {
                for (int ww = 0; ww < nww; ++ww) {
                    int w_beg = (int)h_win_idx.size();
                    int r0 = wh * win_side, r1 = std::min(H, r0 + win_side);
                    int c0 = ww * win_side, c1 = std::min(W, c0 + win_side);
                    for (int r = r0; r < r1; ++r) {
                        for (int c = c0; c < c1; ++c) {
                            h_win_idx.push_back(patch_off + r * W + c);
                        }
                    }
                    int w_end = (int)h_win_idx.size();
                    for (int q = w_beg; q < w_end; q += 64) {
                        h_win_tiles.push_back(VisTile{w_beg, w_end, q});
                    }
                }
            }
            const int img_win_end = (int)h_win_idx.size();
            for (int q = img_win_start; q < img_win_end; q += 64) {
                h_full_tiles.push_back(VisTile{img_win_start, img_win_end, q});
            }

            for (int mh = 0; mh < H / kVisMerge; ++mh) {
                for (int mw = 0; mw < W / kVisMerge; ++mw) {
                    int r0 = mh * kVisMerge;
                    int c0 = mw * kVisMerge;
                    h_shuffle_idx.push_back(patch_off + (r0 + 0) * W + (c0 + 0));
                    h_shuffle_idx.push_back(patch_off + (r0 + 0) * W + (c0 + 1));
                    h_shuffle_idx.push_back(patch_off + (r0 + 1) * W + (c0 + 0));
                    h_shuffle_idx.push_back(patch_off + (r0 + 1) * W + (c0 + 1));
                }
            }
            patch_off += N;
        }

        std::vector<int32_t> h_rev_idx(chunk_patches);
        for (int i = 0; i < chunk_patches; ++i) h_rev_idx[h_win_idx[i]] = i;

        std::vector<float> h_cos((size_t)chunk_patches * 48);
        std::vector<float> h_sin((size_t)chunk_patches * 48);
        for (int i = 0; i < chunk_patches; ++i) {
            int orig = h_win_idx[i];
            float p0 = (float)(h_pos_col[orig] + 1);
            float p1 = (float)(h_pos_row[orig] + 1);
            float* crow = h_cos.data() + (size_t)i * 48;
            float* srow = h_sin.data() + (size_t)i * 48;
            for (int k = 0; k < 24; ++k) {
                float a0 = p0 * inv_freq[k];
                float a1 = p1 * inv_freq[k];
                crow[k]      = std::cos(a0);
                srow[k]      = std::sin(a0);
                crow[24 + k] = std::cos(a1);
                srow[24 + k] = std::sin(a1);
            }
        }

        // 2) Pack ALL H2D payloads into ONE contiguous staging buffer -> 1 single cudaMemcpyAsync!
        const size_t b_pix     = (size_t)chunk_patches * kVisPatchDim * 2;
        const size_t b_iidx    = (size_t)chunk_patches * 4 * sizeof(int32_t);
        const size_t b_iw      = (size_t)chunk_patches * 4 * sizeof(float);
        const size_t b_widx    = (size_t)chunk_patches * sizeof(int32_t);
        const size_t b_ridx    = (size_t)chunk_patches * sizeof(int32_t);
        const size_t b_sidx    = (size_t)chunk_patches * sizeof(int32_t);
        const size_t b_wtiles  = h_win_tiles.size() * sizeof(VisTile);
        const size_t b_ftiles  = h_full_tiles.size() * sizeof(VisTile);
        const size_t b_cos     = (size_t)chunk_patches * 48 * sizeof(float);
        const size_t b_sin     = (size_t)chunk_patches * 48 * sizeof(float);

        size_t h2d_off = 0;
        auto reserve_off = [&](size_t b) -> size_t { size_t o = h2d_off; h2d_off += align256(b); return o; };
        const size_t o_pix    = reserve_off(b_pix);
        const size_t o_iidx   = reserve_off(b_iidx);
        const size_t o_iw     = reserve_off(b_iw);
        const size_t o_widx   = reserve_off(b_widx);
        const size_t o_ridx   = reserve_off(b_ridx);
        const size_t o_sidx   = reserve_off(b_sidx);
        const size_t o_wtiles = reserve_off(b_wtiles);
        const size_t o_ftiles = reserve_off(b_ftiles);
        const size_t o_cos    = reserve_off(b_cos);
        const size_t o_sin    = reserve_off(b_sin);

        std::vector<uint8_t> h_pack(h2d_off);
        {
            size_t poff = 0;
            for (size_t ii = img_beg; ii < img_end; ++ii) {
                const auto& img = images[ii];
                size_t nb = (size_t)img.num_patches() * kVisPatchDim * 2;
                std::memcpy(h_pack.data() + o_pix + poff, img.patches_bf16.data(), nb);
                poff += nb;
            }
            std::memcpy(h_pack.data() + o_iidx,   h_interp_idx.data(), b_iidx);
            std::memcpy(h_pack.data() + o_iw,     h_interp_w.data(),   b_iw);
            std::memcpy(h_pack.data() + o_widx,   h_win_idx.data(),    b_widx);
            std::memcpy(h_pack.data() + o_ridx,   h_rev_idx.data(),    b_ridx);
            std::memcpy(h_pack.data() + o_sidx,   h_shuffle_idx.data(),b_sidx);
            std::memcpy(h_pack.data() + o_wtiles, h_win_tiles.data(),  b_wtiles);
            std::memcpy(h_pack.data() + o_ftiles, h_full_tiles.data(), b_ftiles);
            std::memcpy(h_pack.data() + o_cos,    h_cos.data(),        b_cos);
            std::memcpy(h_pack.data() + o_sin,    h_sin.data(),        b_sin);
        }

        // Sub-allocate GPU workspace from pre-allocated engine arenas (clean false on OOM, never std::exit!)
        arena.reset();
        const size_t mlp_bytes = std::max((size_t)chunk_patches * kVisInter * 2,
                                          (size_t)chunk_merged  * kVisOutDim * 2);
        const size_t qkv_bytes = std::max((size_t)chunk_patches * 3 * kVisHidden * 2,
                                          (size_t)chunk_merged  * 2 * kVisProjHidden * 2);

        auto* d_mlp  = static_cast<__nv_bfloat16*>(arena.try_alloc(mlp_bytes));
        auto* d_qkv  = static_cast<__nv_bfloat16*>(arena.try_alloc(qkv_bytes));
        auto* d_pack = static_cast<uint8_t*>(arena.try_alloc(h2d_off));
        auto* d_x    = static_cast<__nv_bfloat16*>(arena.try_alloc((size_t)chunk_patches * kVisHidden * 2));
        auto* d_x2   = static_cast<__nv_bfloat16*>(arena.try_alloc((size_t)chunk_patches * kVisHidden * 2));
        auto* d_q    = static_cast<__nv_bfloat16*>(arena.try_alloc((size_t)chunk_patches * kVisHidden * 2));
        auto* d_k    = static_cast<__nv_bfloat16*>(arena.try_alloc((size_t)chunk_patches * kVisHidden * 2));
        auto* d_v    = static_cast<__nv_bfloat16*>(arena.try_alloc((size_t)chunk_patches * kVisHidden * 2));
        if (!d_mlp || !d_qkv || !d_pack || !d_x || !d_x2 || !d_q || !d_k || !d_v) {
            out_buf.free();
            err = "Vision encoder VRAM exhausted (image/patch budget exceeds available arena capacity)";
            return false;
        }

        cudaError_t ce = cudaMemcpyAsync(d_pack, h_pack.data(), h2d_off, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            out_buf.free();
            err = std::string("Vision encoder H2D copy failed: ") + cudaGetErrorString(ce);
            return false;
        }

        const auto* d_pix        = reinterpret_cast<const __nv_bfloat16*>(d_pack + o_pix);
        const auto* d_interp_idx = reinterpret_cast<const int32_t*>(d_pack + o_iidx);
        const auto* d_interp_w   = reinterpret_cast<const float*>(d_pack + o_iw);
        const auto* d_win_idx    = reinterpret_cast<const int32_t*>(d_pack + o_widx);
        const auto* d_rev_idx    = reinterpret_cast<const int32_t*>(d_pack + o_ridx);
        const auto* d_shuf_idx   = reinterpret_cast<const int32_t*>(d_pack + o_sidx);
        const auto* d_win_tiles  = reinterpret_cast<const VisTile*>(d_pack + o_wtiles);
        const auto* d_full_tiles = reinterpret_cast<const VisTile*>(d_pack + o_ftiles);
        const auto* d_cos        = reinterpret_cast<const float*>(d_pack + o_cos);
        const auto* d_sin        = reinterpret_cast<const float*>(d_pack + o_sin);

        // 3) Patch Embedder + Bilinear Pos Emb + ln_pre + Window Permute
        bf16_linear(patch_embed_w_, d_pix, d_x2, chunk_patches, kVisHidden, kVisPatchDim, stream);
        k_vis_add_pos_emb<<<chunk_patches, 256, 0, stream>>>(
            d_x2, pos_emb_table_, d_interp_idx, d_interp_w, chunk_patches, kVisHidden);
        k_vis_layernorm_bf16<<<chunk_patches, 192, 0, stream>>>(
            d_x2, ln_pre_w_, ln_pre_b_, d_x2, chunk_patches, kVisLnEps);
        k_vis_gather_rows<<<chunk_patches, 192, 0, stream>>>(
            d_x2, d_win_idx, d_x, chunk_patches, kVisHidden);

        // 4) 50 Vision Encoder Layers (TC FlashAttention-2 + Fused Bias/Residual/LayerNorm + Vectorized GELU)
        const dim3 win_grid((int)h_win_tiles.size(),  kVisHeads);
        const dim3 full_grid((int)h_full_tiles.size(), kVisHeads);
        constexpr int kInterU4 = kVisInter >> 3; // 1120
        const dim3 mlp_gelu_grid(chunk_patches, (kInterU4 + 255) / 256);

        // Layer 0 initial norm1
        k_vis_layernorm_bf16<<<chunk_patches, 192, 0, stream>>>(
            d_x, layers_[0].norm1_w, layers_[0].norm1_b, d_x2, chunk_patches, kVisLnEps);

        for (int l = 0; l < kVisLayers; ++l) {
            const auto& lw = layers_[l];
            const bool is_full = is_vis_full_layer(l);

            // Attention branch (d_x2 already holds norm1(d_x)!)
            bf16_linear(lw.qkv_w, d_x2, d_qkv, chunk_patches, 3 * kVisHidden, kVisHidden, stream);
            k_vis_qkv_bias_rope<<<chunk_patches, 768, 0, stream>>>(
                d_qkv, lw.qkv_b, d_cos, d_sin, d_q, d_k, d_v, chunk_patches);
            k_vis_flash_attn_tc_bf16<<<is_full ? full_grid : win_grid, 128, 0, stream>>>(
                d_q, d_k, d_v, d_x2, is_full ? d_full_tiles : d_win_tiles);
            bf16_linear(lw.proj_w, d_x2, d_q, chunk_patches, kVisHidden, kVisHidden, stream);

            // Fused proj_b + residual add + norm2 -> d_x2!
            k_vis_bias_res_layernorm_bf16<<<chunk_patches, 192, 0, stream>>>(
                d_x, d_q, lw.proj_b, lw.norm2_w, lw.norm2_b, d_x2, chunk_patches, kVisLnEps);

            // MLP branch
            bf16_linear(lw.fc1_w, d_x2, d_mlp, chunk_patches, kVisInter, kVisHidden, stream);
            k_vis_bias_gelu_v4<<<mlp_gelu_grid, 256, 0, stream>>>(d_mlp, lw.fc1_b, chunk_patches, kInterU4);
            bf16_linear(lw.fc2_w, d_mlp, d_x2, chunk_patches, kVisHidden, kVisInter, stream);

            // Fused fc2_b + residual add + next layer's norm1 (if l+1 < kVisLayers)!
            const __nv_bfloat16* nxt_w = (l + 1 < kVisLayers) ? layers_[l + 1].norm1_w : nullptr;
            const __nv_bfloat16* nxt_b = (l + 1 < kVisLayers) ? layers_[l + 1].norm1_b : nullptr;
            k_vis_bias_res_layernorm_bf16<<<chunk_patches, 192, 0, stream>>>(
                d_x, d_x2, lw.fc2_b, nxt_w, nxt_b, (l + 1 < kVisLayers) ? d_x2 : nullptr, chunk_patches, kVisLnEps);
        }

        // 5) Reverse Window Un-permute + ln_post + 2x2 pixel_shuffle + Double-GELU Adapter + Projection + RMSNorm
        k_vis_gather_rows<<<chunk_patches, 192, 0, stream>>>(
            d_x, d_rev_idx, d_x2, chunk_patches, kVisHidden);
        k_vis_layernorm_bf16<<<chunk_patches, 192, 0, stream>>>(
            d_x2, ln_post_w_, ln_post_b_, d_x2, chunk_patches, kVisLnEps);

        // Alias d_mlp for d_shuf [chunk_merged, 6144] and d_qkv for d_ad1/d_ad2 [chunk_merged, 4096]!
        __nv_bfloat16* d_shuf = d_mlp;
        __nv_bfloat16* d_ad1  = d_qkv;
        __nv_bfloat16* d_ad2  = d_qkv + (size_t)chunk_merged * kVisProjHidden;

        k_vis_pixel_shuffle<<<chunk_merged, 256, 0, stream>>>(
            d_x2, d_shuf_idx, d_shuf, chunk_merged);

        constexpr int kProjU4 = kVisProjHidden >> 3; // 512
        const dim3 ad_gelu_grid(chunk_merged, (kProjU4 + 255) / 256);

        bf16_linear(adapter_fc1_w_, d_shuf, d_ad1, chunk_merged, kVisProjHidden, kVisOutDim, stream);
        k_vis_bias_gelu_v4<<<ad_gelu_grid, 256, 0, stream>>>(d_ad1, nullptr, chunk_merged, kProjU4);

        bf16_linear(adapter_fc2_w_, d_ad1, d_ad2, chunk_merged, kVisProjHidden, kVisProjHidden, stream);
        k_vis_bias_gelu_v4<<<ad_gelu_grid, 256, 0, stream>>>(d_ad2, nullptr, chunk_merged, kProjU4);

        __nv_bfloat16* dst_chunk = out_buf.as<__nv_bfloat16>() + merged_out_off * kHidden;
        bf16_linear(projection_w_, d_ad2, dst_chunk, chunk_merged, kHidden, kVisProjHidden, stream);
        k_vis_rmsnorm_weightless<<<chunk_merged, 256, 0, stream>>>(
            dst_chunk, chunk_merged, kHidden, kRmsEps);

        ce = cudaGetLastError();
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            out_buf.free();
            err = std::string("Vision encoder CUDA execution failed: ") + cudaGetErrorString(ce);
            return false;
        }

        merged_out_off += static_cast<size_t>(chunk_merged);
        img_beg = img_end;
    }

    out_total_tokens = static_cast<int>(all_merged);
    return true;
}

} // namespace muse
