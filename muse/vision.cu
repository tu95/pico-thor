#include "vision.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace muse {

namespace {

inline size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f; // 2^-127
    if (e == 255) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// 1) Dequantize MXFP8 weight[N, K] + E8M0 scale[N, K/32] -> BF16[N, K]
__global__ void k_mxfp8_dequant_bf16(const __nv_fp8_e4m3* __restrict__ W,
                                     const uint8_t* __restrict__ S,
                                     __nv_bfloat16* __restrict__ out,
                                     size_t total, int K) {
    const int KB = K >> 5;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int row = static_cast<int>(idx / static_cast<size_t>(K));
        int col = static_cast<int>(idx % static_cast<size_t>(K));
        float w = static_cast<float>(W[idx]);
        float s = e8m0_to_f32(__ldg(S + static_cast<size_t>(row) * KB + (col >> 5)));
        out[idx] = __float2bfloat16_rn(w * s);
    }
}

void mxfp8_dequant_to_bf16(const Mxfp8Mat& W, __nv_bfloat16* dst, cudaStream_t st) {
    const size_t total = static_cast<size_t>(W.N) * W.K;
    int blocks = static_cast<int>(std::min<size_t>((total + 255) / 256, 2048));
    k_mxfp8_dequant_bf16<<<blocks, 256, 0, st>>>(W.w, W.scales, dst, total, W.K);
}

void mxfp8_linear(const Mxfp8Mat& W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                  int M, __nv_bfloat16* w_scratch, cudaStream_t st) {
    mxfp8_dequant_to_bf16(W, w_scratch, st);
    bf16_linear_alpha(w_scratch, X, Y, M, W.N, W.K, 1.0f, st);
}

// 2) Add bilinearly-interpolated 2D position embedding (use_ij_pos_encoding=true) + ln_pre,
//    writing directly into window-sorted `out_win[N, 1536]` in one fused pass!
__global__ void k_vis_pos_lnpre_winperm(const __nv_bfloat16* __restrict__ patch_raster, // [N, D]
                                        const __nv_bfloat16* __restrict__ pos_table,    // [1024, D]
                                        const __nv_bfloat16* __restrict__ ln_w,         // [D]
                                        const __nv_bfloat16* __restrict__ ln_b,         // [D]
                                        const int32_t* __restrict__ row_win,            // [N]
                                        const int32_t* __restrict__ col_win,            // [N]
                                        __nv_bfloat16* __restrict__ out_win,            // [N, D]
                                        int N, int D, int gh, int gw, float eps) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int r = __ldg(row_win + tok);
    const int c = __ldg(col_win + tok);
    const int raster_idx = r * gw + c;

    const float h_grid = (static_cast<float>(r) + 0.5f) * (32.0f / static_cast<float>(gh)) - 0.5f;
    const float w_grid = (static_cast<float>(c) + 0.5f) * (32.0f / static_cast<float>(gw)) - 0.5f;
    const int h_floor = static_cast<int>(floorf(h_grid));
    const int w_floor = static_cast<int>(floorf(w_grid));
    const int h_ceil  = h_floor + 1;
    const int w_ceil  = w_floor + 1;
    const float hf = h_grid - static_cast<float>(h_floor);
    const float wf = w_grid - static_cast<float>(w_floor);

    const bool hfv = (h_floor >= 0 && h_floor < 32);
    const bool hcv = (h_ceil  >= 0 && h_ceil  < 32);
    const bool wfv = (w_floor >= 0 && w_floor < 32);
    const bool wcv = (w_ceil  >= 0 && w_ceil  < 32);

    const int hfc = max(0, min(31, h_floor));
    const int hcc = max(0, min(31, h_ceil));
    const int wfc = max(0, min(31, w_floor));
    const int wcc = max(0, min(31, w_ceil));

    const size_t i00 = static_cast<size_t>(hfc * 32 + wfc) * D;
    const size_t i01 = static_cast<size_t>(hfc * 32 + wcc) * D;
    const size_t i10 = static_cast<size_t>(hcc * 32 + wfc) * D;
    const size_t i11 = static_cast<size_t>(hcc * 32 + wcc) * D;

    const float w00 = (hfv && wfv) ? (1.0f - hf) * (1.0f - wf) : 0.0f;
    const float w01 = (hfv && wcv) ? (1.0f - hf) * wf : 0.0f;
    const float w10 = (hcv && wfv) ? hf * (1.0f - wf) : 0.0f;
    const float w11 = (hcv && wcv) ? hf * wf : 0.0f;

    const __nv_bfloat16* x_row = patch_raster + static_cast<size_t>(raster_idx) * D;
    __nv_bfloat16* y_row = out_win + static_cast<size_t>(tok) * D;

    extern __shared__ float smem[]; // [D] + [8]
    float* tmp = smem;
    float* red = smem + D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float p = w00 * __bfloat162float(__ldg(pos_table + i00 + i))
                + w01 * __bfloat162float(__ldg(pos_table + i01 + i))
                + w10 * __bfloat162float(__ldg(pos_table + i10 + i))
                + w11 * __bfloat162float(__ldg(pos_table + i11 + i));
        float v = __bfloat162float(__ldg(x_row + i)) + p;
        tmp[i] = v;
        sum += v;
    }
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = s / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = red[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = tmp[i] - mean;
        var += d * d;
    }
    var = warp_reduce_sum(var);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = red[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n = (tmp[i] - mean) * inv_std;
        float wv = __bfloat162float(__ldg(ln_w + i));
        float bv = __bfloat162float(__ldg(ln_b + i));
        y_row[i] = __float2bfloat16_rn(n * wv + bv);
    }
}

// 3) Standard LayerNorm over [N, D]
__global__ void k_vis_layernorm(const __nv_bfloat16* __restrict__ X,
                                const __nv_bfloat16* __restrict__ W,
                                const __nv_bfloat16* __restrict__ B,
                                __nv_bfloat16* __restrict__ Y,
                                int N, int D, float eps) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(tok) * D;
    __shared__ float red[8];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += __bfloat162float(__ldg(x_row + i));
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = s / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = red[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(__ldg(x_row + i)) - mean;
        var += d * d;
    }
    var = warp_reduce_sum(var);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = red[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n = (__bfloat162float(__ldg(x_row + i)) - mean) * inv_std;
        float wv = __bfloat162float(__ldg(W + i));
        float bv = __bfloat162float(__ldg(B + i));
        y_row[i] = __float2bfloat16_rn(n * wv + bv);
    }
}

// 4) Bias-add + NeoX 2D RoPE + transpose [N, 16, 96] -> head-major [16, N, 96]
//    Note: q_in/k_in/v_in are [N, 1536] and q_hm/k_hm/v_hm are SEPARATE head-major [16, N, 96] buffers!
__global__ void k_vis_qkv_bias_rope_to_hm(const __nv_bfloat16* __restrict__ q_in,
                                          const __nv_bfloat16* __restrict__ k_in,
                                          const __nv_bfloat16* __restrict__ v_in,
                                          const __nv_bfloat16* __restrict__ qb,
                                          const __nv_bfloat16* __restrict__ kb,
                                          const __nv_bfloat16* __restrict__ vb,
                                          const int32_t* __restrict__ row_win,
                                          const int32_t* __restrict__ col_win,
                                          __nv_bfloat16* __restrict__ q_hm,
                                          __nv_bfloat16* __restrict__ k_hm,
                                          __nv_bfloat16* __restrict__ v_hm,
                                          int N) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y; // 0..15
    if (tok >= N) return;
    const int d = threadIdx.x;  // 0..47 (NeoX half = 48)
    const int hd = h * 96;

    const float pos_w = static_cast<float>(__ldg(col_win + tok) + 1);
    const float pos_h = static_cast<float>(__ldg(row_win + tok) + 1);
    const int freq_idx = (d < 24) ? d : (d - 24);
    const float pos = (d < 24) ? pos_w : pos_h;
    const float inv_freq = 1.0f / powf(kVisRopeTheta, static_cast<float>(2 * freq_idx) / 48.0f);
    float sin_v, cos_v;
    __sincosf(pos * inv_freq, &sin_v, &cos_v);

    const size_t src_base = static_cast<size_t>(tok) * 1536 + hd;
    const size_t dst_base = (static_cast<size_t>(h) * N + tok) * 96;

    float q0 = __bfloat162float(__ldg(q_in + src_base + d))      + __bfloat162float(__ldg(qb + hd + d));
    float q1 = __bfloat162float(__ldg(q_in + src_base + d + 48)) + __bfloat162float(__ldg(qb + hd + d + 48));
    q_hm[dst_base + d]      = __float2bfloat16_rn(q0 * cos_v - q1 * sin_v);
    q_hm[dst_base + d + 48] = __float2bfloat16_rn(q1 * cos_v + q0 * sin_v);

    float k0 = __bfloat162float(__ldg(k_in + src_base + d))      + __bfloat162float(__ldg(kb + hd + d));
    float k1 = __bfloat162float(__ldg(k_in + src_base + d + 48)) + __bfloat162float(__ldg(kb + hd + d + 48));
    k_hm[dst_base + d]      = __float2bfloat16_rn(k0 * cos_v - k1 * sin_v);
    k_hm[dst_base + d + 48] = __float2bfloat16_rn(k1 * cos_v + k0 * sin_v);

    v_hm[dst_base + d]      = __float2bfloat16_rn(__bfloat162float(__ldg(v_in + src_base + d))      + __bfloat162float(__ldg(vb + hd + d)));
    v_hm[dst_base + d + 48] = __float2bfloat16_rn(__bfloat162float(__ldg(v_in + src_base + d + 48)) + __bfloat162float(__ldg(vb + hd + d + 48)));
}

// 5) Row-wise FP32 softmax -> BF16 for attention score matrix [H, Bq, L] (strided by ld_l)
__global__ void k_vis_softmax_f32_to_bf16(const float* __restrict__ S,
                                          __nv_bfloat16* __restrict__ P,
                                          int total_rows, int L, int ld_l) {
    const int row = blockIdx.x;
    if (row >= total_rows) return;
    const float* s_row = S + static_cast<size_t>(row) * ld_l;
    __nv_bfloat16* p_row = P + static_cast<size_t>(row) * ld_l;
    __shared__ float red[8];

    float rmax = -1e30f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) rmax = fmaxf(rmax, __ldg(s_row + j));
    rmax = warp_reduce_max(rmax);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float m = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : -1e30f;
        m = warp_reduce_max(m);
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    rmax = red[0];

    float rsum = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) rsum += expf(__ldg(s_row + j) - rmax);
    rsum = warp_reduce_sum(rsum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = rsum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = red[0];

    for (int j = threadIdx.x; j < ld_l; j += blockDim.x) {
        float v = (j < L) ? (expf(__ldg(s_row + j) - rmax) * inv_sum) : 0.0f;
        p_row[j] = __float2bfloat16_rn(v);
    }
}

// 6) Transpose head-major [16, N, 96] -> token-major [N, 1536]
__global__ void k_vis_hm_to_tm(const __nv_bfloat16* __restrict__ hm,
                               __nv_bfloat16* __restrict__ tm,
                               int N) {
    const size_t total = static_cast<size_t>(N) * 1536;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int tok = static_cast<int>(idx / 1536);
        int col = static_cast<int>(idx % 1536);
        int h   = col / 96;
        int d   = col % 96;
        tm[idx] = __ldg(hm + (static_cast<size_t>(h) * N + tok) * 96 + d);
    }
}

// 7) Residual add with bias: x[i] += y[i] + bias[col]
__global__ void k_vis_add_bias_residual(__nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ y,
                                        const __nv_bfloat16* __restrict__ bias,
                                        size_t total, int D) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = static_cast<int>(idx % static_cast<size_t>(D));
        float v = __bfloat162float(x[idx]) + __bfloat162float(__ldg(y + idx)) + __bfloat162float(__ldg(bias + col));
        x[idx] = __float2bfloat16_rn(v);
    }
}

// 8) Exact GeLU-erf with optional bias
__global__ void k_vis_bias_gelu_erf(__nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ bias,
                                    size_t total, int D) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = static_cast<int>(idx % static_cast<size_t>(D));
        float v = __bfloat162float(x[idx]);
        if (bias) v += __bfloat162float(__ldg(bias + col));
        x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// 9) Pixel shuffle 2x2 channel-outer + unpermute window -> raster:
//    out[o, c*4 + s] = in_win[inv_perm[raster_idx(o, s)], c] for c=0..1535, s=0..3
__global__ void k_vis_pixel_shuffle_channel_outer(const __nv_bfloat16* __restrict__ in_win, // [N, 1536]
                                                  const int32_t* __restrict__ inv_perm,     // [N]
                                                  __nv_bfloat16* __restrict__ out,          // [M, 6144]
                                                  int gh, int gw) {
    const int mw = gw >> 1;
    const int mh = gh >> 1;
    const int M  = mh * mw;
    const size_t total = static_cast<size_t>(M) * 6144;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int o = static_cast<int>(idx / 6144);
        const int col = static_cast<int>(idx % 6144);
        const int c = col >> 2;
        const int s = col & 3;
        const int r2 = o / mw;
        const int c2 = o % mw;
        const int r  = (r2 << 1) + (s >> 1);
        const int cc = (c2 << 1) + (s & 1);
        const int src_win_tok = __ldg(inv_perm + r * gw + cc);
        out[idx] = __ldg(in_win + static_cast<size_t>(src_win_tok) * 1536 + c);
    }
}

void run_segmented_attention(cublasHandle_t cublas,
                             const __nv_bfloat16* q_hm,
                             const __nv_bfloat16* k_hm,
                             const __nv_bfloat16* v_hm,
                             __nv_bfloat16* o_hm,
                             void* attn_sp,
                             size_t sp_budget,
                             int N,
                             const std::vector<int>& seg_offs,
                             cudaStream_t st) {
    CUBLAS_CHECK(cublasSetStream(cublas, st));
    const float scale = 1.0f / sqrtf(static_cast<float>(kVisHeadDim));
    const float beta0 = 0.0f;
    const float alpha1 = 1.0f;
    const long long stride_qkv = static_cast<long long>(N) * kVisHeadDim;

    for (size_t si = 0; si + 1 < seg_offs.size(); ++si) {
        const int seg_start = seg_offs[si];
        const int L         = seg_offs[si + 1] - seg_start;
        if (L <= 0) continue;
        const int ld_l = (L + 7) & ~7;
        const size_t bytes_per_qrow = static_cast<size_t>(kVisHeads) * ld_l * (sizeof(float) + sizeof(__nv_bfloat16));
        int Bq = L;
        if (static_cast<size_t>(L) * bytes_per_qrow > sp_budget) {
            int max_bq = static_cast<int>(sp_budget / bytes_per_qrow);
            Bq = std::max(1, std::min(L, max_bq));
        }
        const size_t bytes_S = align256(static_cast<size_t>(kVisHeads) * Bq * ld_l * sizeof(float));
        auto* S_buf = reinterpret_cast<float*>(attn_sp);
        auto* P_buf = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(attn_sp) + bytes_S);

        const __nv_bfloat16* K_seg = k_hm + static_cast<size_t>(seg_start) * kVisHeadDim;
        const __nv_bfloat16* V_seg = v_hm + static_cast<size_t>(seg_start) * kVisHeadDim;

        for (int q0 = 0; q0 < L; q0 += Bq) {
            const int bq = std::min(Bq, L - q0);
            const __nv_bfloat16* Q_sub = q_hm + static_cast<size_t>(seg_start + q0) * kVisHeadDim;
            __nv_bfloat16* O_sub       = o_hm + static_cast<size_t>(seg_start + q0) * kVisHeadDim;

            const long long stride_sp = static_cast<long long>(bq) * ld_l;

            // S[h, bq, L] = scale * Q_sub[h, bq, 96] @ K_seg[h, L, 96]^T
            // Column-major: S_cm[ld_l, bq] = scale * K_cm[96, L]^T @ Q_cm[96, bq]
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                L, bq, kVisHeadDim,
                &scale,
                K_seg, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                Q_sub, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                &beta0,
                S_buf, CUDA_R_32F, ld_l, stride_sp,
                kVisHeads, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

            const int total_rows = kVisHeads * bq;
            k_vis_softmax_f32_to_bf16<<<total_rows, 256, 0, st>>>(S_buf, P_buf, total_rows, L, ld_l);

            // O_sub[h, bq, 96] = P[h, bq, L] @ V_seg[h, L, 96]
            // Column-major: O_cm[96, bq] = V_cm[96, L] @ P_cm[ld_l, bq]
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                kVisHeadDim, bq, L,
                &alpha1,
                V_seg, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                P_buf, CUDA_R_16BF, ld_l, stride_sp,
                &beta0,
                O_sub, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                kVisHeads, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
}

void build_window_layout(int gh, int gw,
                         std::vector<int32_t>& inv_perm,
                         std::vector<int32_t>& row_win,
                         std::vector<int32_t>& col_win,
                         std::vector<int>& win_offs) {
    const int N = gh * gw;
    const int nw_h = (gh + kVisWindowSize - 1) / kVisWindowSize;
    const int nw_w = (gw + kVisWindowSize - 1) / kVisWindowSize;
    inv_perm.resize(N);
    row_win.resize(N);
    col_win.resize(N);
    win_offs.clear();
    win_offs.push_back(0);
    int cur = 0;
    for (int wr = 0; wr < nw_h; ++wr) {
        int r0 = wr * kVisWindowSize;
        int r1 = std::min(gh, r0 + kVisWindowSize);
        for (int wc = 0; wc < nw_w; ++wc) {
            int c0 = wc * kVisWindowSize;
            int c1 = std::min(gw, c0 + kVisWindowSize);
            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    inv_perm[r * gw + c] = cur;
                    row_win[cur] = r;
                    col_win[cur] = c;
                    ++cur;
                }
            }
            win_offs.push_back(cur);
        }
    }
}

} // namespace

MuseVisionEncoder::~MuseVisionEncoder() {
    if (cublas_) cublasDestroy(cublas_);
    cudaFree(x_hidden_);
    cudaFree(x_norm_);
    cudaFree(q_buf_);
    cudaFree(k_buf_);
    cudaFree(v_buf_);
    cudaFree(attn_out_);
    cudaFree(w_scratch_);
    cudaFree(mlp_mid_);
    cudaFree(attn_sp_);
    cudaFree(d_inv_perm_);
    cudaFree(d_row_win_);
    cudaFree(d_col_win_);
}

bool MuseVisionEncoder::init(const MuseVisionWeights& weights, std::string& err) {
    if (!weights.loaded) {
        ready_ = false;
        return true;
    }
    w_ = &weights;
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));

    auto alloc_buf = [&](size_t bytes) -> void* {
        void* p = nullptr;
        size_t ab = align256(bytes);
        if (cudaMalloc(&p, ab) != cudaSuccess) return nullptr;
        ws_bytes_ += ab;
        return p;
    };

    x_hidden_  = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    x_norm_    = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    q_buf_     = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    k_buf_     = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    v_buf_     = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    attn_out_  = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    w_scratch_ = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kVisInter) * kVisHidden * 2));
    mlp_mid_   = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(4096) * kVisInter * 2));
    attn_sp_   = alloc_buf(kAttnSPBudget);
    d_inv_perm_ = static_cast<int32_t*>(alloc_buf(static_cast<size_t>(kMaxPatches) * sizeof(int32_t)));
    d_row_win_  = static_cast<int32_t*>(alloc_buf(static_cast<size_t>(kMaxPatches) * sizeof(int32_t)));
    d_col_win_  = static_cast<int32_t*>(alloc_buf(static_cast<size_t>(kMaxPatches) * sizeof(int32_t)));

    if (!x_hidden_ || !x_norm_ || !q_buf_ || !k_buf_ || !v_buf_ || !attn_out_ ||
        !w_scratch_ || !mlp_mid_ || !attn_sp_ || !d_inv_perm_ || !d_row_win_ || !d_col_win_) {
        err = "Failed to allocate MuseVisionEncoder GPU workspace";
        return false;
    }
    ready_ = true;
    fprintf(stderr, "[MuseVision] Initialized ViT-G/14 workspace: %.2f MiB (zero per-image malloc)\n",
            static_cast<double>(ws_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool MuseVisionEncoder::encode_image(const MuseProcessedImage& img,
                                     __nv_bfloat16* d_out,
                                     cudaStream_t st) {
    if (!ready_ || !w_ || !d_out) return false;
    const int gh = img.grid_h;
    const int gw = img.grid_w;
    const int N  = img.num_patches();
    const int M  = img.num_merged_tokens();
    if (img.grid_t != 1 || gh < 2 || gw < 2 || (gh & 1) || (gw & 1) ||
        N <= 0 || N > kMaxPatches ||
        img.patches_bf16.size() != static_cast<size_t>(N) * kVisPatchDim) {
        fprintf(stderr, "[MuseVision] Invalid processed image grid=(%d,%d,%d)\n", img.grid_t, gh, gw);
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> h_inv_perm, h_row_win, h_col_win;
    std::vector<int> win_offs;
    build_window_layout(gh, gw, h_inv_perm, h_row_win, h_col_win, win_offs);
    std::vector<int> full_offs = {0, N};

    CUDA_CHECK(cudaMemcpyAsync(d_inv_perm_, h_inv_perm.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_row_win_,  h_row_win.data(),  static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_col_win_,  h_col_win.data(),  static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Upload raw patches into q_buf_ temporarily (48 MiB >= 36.75 MiB), run patch_emb -> x_norm_
    CUDA_CHECK(cudaMemcpyAsync(q_buf_, img.patches_bf16.data(),
                               static_cast<size_t>(N) * kVisPatchDim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, st));
    bf16_linear_alpha(w_->patch_emb, q_buf_, x_norm_, N, kVisHidden, kVisPatchDim, 1.0f, st);

    // Add ij bilinear pos_emb + ln_pre + reorder into window order -> x_hidden_[N, 1536]
    const size_t ln_smem = (kVisHidden + 8) * sizeof(float);
    k_vis_pos_lnpre_winperm<<<N, 256, ln_smem, st>>>(
        x_norm_, w_->pos_emb, w_->ln_pre_w, w_->ln_pre_b,
        d_row_win_, d_col_win_, x_hidden_, N, kVisHidden, gh, gw, kVisEps);

    // 50 ViT Layers (every 4th + last is full attention; rest 32x32 window attention)
    for (int l = 0; l < kVisLayers; ++l) {
        const auto& lw = w_->layers[l];
        k_vis_layernorm<<<N, 256, 0, st>>>(x_hidden_, lw.norm1_w, lw.norm1_b, x_norm_, N, kVisHidden, kVisEps);

        // Q, K, V projections stored temporarily in attn_out_, q_buf_... wait: need 3 separate [N, 1536] inputs
        // Use x_norm_ as input; write raw Q/K/V into attn_out_, k_buf_, v_buf_, then transpose+RoPE?
        // Careful: k_vis_qkv_bias_rope_to_hm needs non-aliasing output!
        // Phase A: raw Q -> k_buf_, K -> v_buf_, V -> attn_out_ (x_norm_ preserved). Wait: then q_buf_ is free for q_hm!
        // Even simpler: compute Q->attn_out_, K->q_buf_, wait k/v overwrite! No:
        // Do Q -> q_buf_? Wait q_hm/k_hm/v_hm need 3 buffers while reading raw Q,K,V = 6 buffers?
        // Memory trick: dequant+RoPE in-place or use mlp_mid_ (70 MiB >= 48 MiB!) as temp raw_Q or raw_V!
        // YES! mlp_mid_ is 70 MiB and completely free during Attention!
        auto* v_tmp = reinterpret_cast<__nv_bfloat16*>(attn_sp_); // 64 MiB >= 48 MiB, non-aliasing!
        mxfp8_linear(lw.q_proj, x_norm_, attn_out_, N, w_scratch_, st);
        mxfp8_linear(lw.k_proj, x_norm_, mlp_mid_,  N, w_scratch_, st);
        mxfp8_linear(lw.v_proj, x_norm_, v_tmp,     N, w_scratch_, st);

        k_vis_qkv_bias_rope_to_hm<<<dim3(N, kVisHeads), 48, 0, st>>>(
            attn_out_, mlp_mid_, v_tmp,
            lw.q_bias, lw.k_bias, lw.v_bias,
            d_row_win_, d_col_win_,
            q_buf_, k_buf_, v_buf_, N);

        const std::vector<int>& segs = is_vis_full_layer(l) ? full_offs : win_offs;
        // Write attention output into x_norm_ (as head-major [16, N, 96]) -> transpose to attn_out_ [N, 1536]
        run_segmented_attention(cublas_, q_buf_, k_buf_, v_buf_, x_norm_,
                                attn_sp_, kAttnSPBudget, N, segs, st);

        const size_t total_hid = static_cast<size_t>(N) * kVisHidden;
        int blocks_h = static_cast<int>(std::min<size_t>((total_hid + 255) / 256, 2048));
        k_vis_hm_to_tm<<<blocks_h, 256, 0, st>>>(x_norm_, attn_out_, N);

        mxfp8_linear(lw.proj, attn_out_, x_norm_, N, w_scratch_, st);
        k_vis_add_bias_residual<<<blocks_h, 256, 0, st>>>(x_hidden_, x_norm_, lw.proj_bias, total_hid, kVisHidden);

        // MLP: norm2 -> fc1 (NVFP4 chunk<=4096) -> GeLU-erf -> fc2 (MXFP8) -> residual
        k_vis_layernorm<<<N, 256, 0, st>>>(x_hidden_, lw.norm2_w, lw.norm2_b, x_norm_, N, kVisHidden, kVisEps);
        nvfp4_dequant_to_bf16(lw.fc1, w_scratch_, st);
        // Split dequantized fc2 load vs fc1: do fc1 in chunks <= 4096 rows
        for (int r0 = 0; r0 < N; r0 += 4096) {
            int mr = std::min(4096, N - r0);
            bf16_linear_alpha(w_scratch_,
                              x_norm_ + static_cast<size_t>(r0) * kVisHidden,
                              mlp_mid_, mr, kVisInter, kVisHidden, lw.fc1.scale2, st);
            const size_t total_inter = static_cast<size_t>(mr) * kVisInter;
            int blocks_i = static_cast<int>(std::min<size_t>((total_inter + 255) / 256, 2048));
            k_vis_bias_gelu_erf<<<blocks_i, 256, 0, st>>>(mlp_mid_, lw.fc1_bias, total_inter, kVisInter);
            // Put chunk's partial fc1 output into attn_out_ chunk? First we must dequant fc2 OR dequant fc2 once outside!
            // Hold on: w_scratch_ holds fc1 right now; writing fc2 into w_scratch_ inside chunk loop works OR save chunk output!
            // Even cleaner: run all fc1 chunks? Wait mlp_mid_ only holds 4096 rows!
            // So store attn_out_[r0..] via mxfp8_dequant into q_buf_ (48 MiB >= 26.25 MiB!) so w_scratch_ isn't overwritten!
            if (r0 == 0) mxfp8_dequant_to_bf16(lw.fc2, q_buf_, st);
            bf16_linear_alpha(q_buf_, mlp_mid_,
                              attn_out_ + static_cast<size_t>(r0) * kVisHidden,
                              mr, kVisHidden, kVisInter, 1.0f, st);
        }
        k_vis_add_bias_residual<<<blocks_h, 256, 0, st>>>(x_hidden_, attn_out_, lw.fc2_bias, total_hid, kVisHidden);
    }

    // Post-LayerNorm
    k_vis_layernorm<<<N, 256, 0, st>>>(x_hidden_, w_->ln_post_w, w_->ln_post_b, x_norm_, N, kVisHidden, kVisEps);

    // Pixel Shuffle [N, 1536] -> [M, 6144] (written into q_buf_, max 4096*6144*2 = 48 MiB == sizeof(q_buf_))
    {
        const size_t total_shuf = static_cast<size_t>(M) * kVisOutHidden;
        int blocks = static_cast<int>(std::min<size_t>((total_shuf + 255) / 256, 2048));
        k_vis_pixel_shuffle_channel_outer<<<blocks, 256, 0, st>>>(x_norm_, d_inv_perm_, q_buf_, gh, gw);
    }

    // Adapter: fc1 [6144->4096] -> GeLU-erf -> fc2 [4096->4096] -> projection [4096->6656]
    bf16_linear_alpha(w_->adapter_fc1, q_buf_, k_buf_, M, kVisProjHidden, kVisOutHidden, 1.0f, st);
    {
        const size_t total_p = static_cast<size_t>(M) * kVisProjHidden;
        int blocks = static_cast<int>(std::min<size_t>((total_p + 255) / 256, 2048));
        k_vis_bias_gelu_erf<<<blocks, 256, 0, st>>>(k_buf_, nullptr, total_p, kVisProjHidden);
    }
    bf16_linear_alpha(w_->adapter_fc2, k_buf_, v_buf_, M, kVisProjHidden, kVisProjHidden, 1.0f, st);
    bf16_linear_alpha(w_->projection,  v_buf_, d_out,  M, kHidden,        kVisProjHidden, 1.0f, st);

    // perception_emb_norm: weightless RMSNorm(6656, eps=1e-5)
    rmsnorm_bf16(d_out, nullptr, d_out, M, kHidden, kRmsEps, st);

    if (const char* dbg = std::getenv("PICO_VISION_TIMING")) {
        if (std::atoi(dbg) != 0) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[MuseVision] encode (%dx%d patches=%d -> %d tokens) in %.1f ms\n",
                    gh, gw, N, M, ms);
        }
    }
    return true;
}

bool vision_self_test() {
    fprintf(stderr, "=== MuseVision Standalone Kernel Parity Self-Test ===\n");
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));

    auto max_diff = [](const std::vector<float>& a, const std::vector<__nv_bfloat16>& b) {
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - __bfloat162float(b[i])));
        return md;
    };

    // Test 1: MXFP8 dequantization vs CPU E4M3 + E8M0
    {
        const int N = 32, K = 64;
        std::vector<uint8_t> hw(N * K), hs(N * (K / 32));
        std::vector<float> ref(N * K);
        for (int r = 0; r < N; ++r) {
            for (int kb = 0; kb < K / 32; ++kb) {
                uint8_t e = static_cast<uint8_t>(120 + ((r + kb) % 10));
                hs[r * (K / 32) + kb] = e;
                float sc = ldexpf(1.0f, static_cast<int>(e) - 127);
                for (int c = 0; c < 32; ++c) {
                    uint8_t fp8 = static_cast<uint8_t>((((r * 17 + c * 3) % 120) + 1) | ((r & 1) ? 0x80 : 0));
                    if ((fp8 & 0x7F) == 0x7F) fp8 = 0x38;
                    hw[r * K + kb * 32 + c] = fp8;
                    __nv_fp8_e4m3 f8;
                    std::memcpy(&f8, &fp8, 1);
                    ref[r * K + kb * 32 + c] = static_cast<float>(f8) * sc;
                }
            }
        }
        Mxfp8Mat mat;
        mat.N = N; mat.K = K;
        CUDA_CHECK(cudaMalloc(&mat.w, hw.size()));
        CUDA_CHECK(cudaMalloc(&mat.scales, hs.size()));
        CUDA_CHECK(cudaMemcpy(mat.w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(mat.scales, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, N * K * 2));
        mxfp8_dequant_to_bf16(mat, d_out, st);
        std::vector<__nv_bfloat16> h_out(N * K);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, N * K * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        float err = max_diff(ref, h_out);
        fprintf(stderr, "  [1] MXFP8 dequant max_err = %.6f\n", err);
        cudaFree(mat.w); cudaFree(mat.scales); cudaFree(d_out);
        if (err > 1e-2f) return false;
    }

    // Test 2: ij bilinear pos_emb + LayerNorm + win_perm
    {
        const int gh = 40, gw = 44, N = gh * gw, D = 1536;
        std::vector<int32_t> h_inv, h_row, h_col;
        std::vector<int> win_offs;
        build_window_layout(gh, gw, h_inv, h_row, h_col, win_offs);
        if (win_offs.back() != N || win_offs.size() != 5) {
            fprintf(stderr, "FAIL: unexpected window count %zu\n", win_offs.size() - 1);
            return false;
        }
        std::vector<__nv_bfloat16> h_patch(N * D), h_pos(1024 * D), h_w(D), h_b(D);
        for (int i = 0; i < N * D; ++i) h_patch[i] = __float2bfloat16_rn(sinf(i * 0.013f));
        for (int i = 0; i < 1024 * D; ++i) h_pos[i] = __float2bfloat16_rn(cosf(i * 0.017f) * 0.25f);
        for (int i = 0; i < D; ++i) { h_w[i] = __float2bfloat16_rn(1.0f + 0.001f * (i % 13)); h_b[i] = __float2bfloat16_rn(-0.05f); }

        __nv_bfloat16 *d_p, *d_pos, *d_w, *d_b, *d_out;
        int32_t *d_r, *d_c;
        CUDA_CHECK(cudaMalloc(&d_p, N * D * 2));
        CUDA_CHECK(cudaMalloc(&d_pos, 1024 * D * 2));
        CUDA_CHECK(cudaMalloc(&d_w, D * 2));
        CUDA_CHECK(cudaMalloc(&d_b, D * 2));
        CUDA_CHECK(cudaMalloc(&d_out, N * D * 2));
        CUDA_CHECK(cudaMalloc(&d_r, N * 4));
        CUDA_CHECK(cudaMalloc(&d_c, N * 4));
        CUDA_CHECK(cudaMemcpy(d_p, h_patch.data(), N * D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), 1024 * D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r, h_row.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c, h_col.data(), N * 4, cudaMemcpyHostToDevice));

        k_vis_pos_lnpre_winperm<<<N, 256, (D + 8) * sizeof(float), st>>>(
            d_p, d_pos, d_w, d_b, d_r, d_c, d_out, N, D, gh, gw, kVisEps);
        std::vector<__nv_bfloat16> h_out(N * D);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, N * D * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Check tok 0 (corner r=0,c=0) and tok 500
        double max_e = 0.0;
        for (int tok : {0, 127, 500, N - 1}) {
            int r = h_row[tok], c = h_col[tok];
            float hg = (r + 0.5f) * (32.0f / gh) - 0.5f;
            float wg = (c + 0.5f) * (32.0f / gw) - 0.5f;
            int hf = (int)floorf(hg), wf = (int)floorf(wg);
            int hc = hf + 1, wc = wf + 1;
            float hfr = hg - hf, wfr = wg - wf;
            float w00 = (hf >= 0 && hf < 32 && wf >= 0 && wf < 32) ? (1 - hfr) * (1 - wfr) : 0.f;
            float w01 = (hf >= 0 && hf < 32 && wc >= 0 && wc < 32) ? (1 - hfr) * wfr : 0.f;
            float w10 = (hc >= 0 && hc < 32 && wf >= 0 && wf < 32) ? hfr * (1 - wfr) : 0.f;
            float w11 = (hc >= 0 && hc < 32 && wc >= 0 && wc < 32) ? hfr * wfr : 0.f;
            int hfc = std::clamp(hf, 0, 31), hcc = std::clamp(hc, 0, 31);
            int wfc = std::clamp(wf, 0, 31), wcc = std::clamp(wc, 0, 31);
            std::vector<double> tmp(D);
            double mean = 0.0;
            int rast = r * gw + c;
            for (int i = 0; i < D; ++i) {
                double p = w00 * __bfloat162float(h_pos[(hfc * 32 + wfc) * D + i])
                         + w01 * __bfloat162float(h_pos[(hfc * 32 + wcc) * D + i])
                         + w10 * __bfloat162float(h_pos[(hcc * 32 + wfc) * D + i])
                         + w11 * __bfloat162float(h_pos[(hcc * 32 + wcc) * D + i]);
                tmp[i] = __bfloat162float(h_patch[rast * D + i]) + p;
                mean += tmp[i];
            }
            mean /= D;
            double var = 0.0;
            for (int i = 0; i < D; ++i) var += (tmp[i] - mean) * (tmp[i] - mean);
            double inv = 1.0 / std::sqrt(var / D + kVisEps);
            for (int i = 0; i < D; ++i) {
                double ref = (tmp[i] - mean) * inv * __bfloat162float(h_w[i]) + __bfloat162float(h_b[i]);
                max_e = std::max(max_e, std::fabs(ref - __bfloat162float(h_out[tok * D + i])));
            }
        }
        fprintf(stderr, "  [2] Bilinear ij pos_emb + ln_pre + winperm max_err = %.6f\n", max_e);
        cudaFree(d_p); cudaFree(d_pos); cudaFree(d_w); cudaFree(d_b);
        cudaFree(d_out); cudaFree(d_r); cudaFree(d_c);
        if (max_e > 1.5e-2) return false;
    }

    // Test 3: NeoX 2D RoPE + Segmented Attention + HM->TM
    {
        const int N = 48;
        std::vector<int32_t> h_row(N), h_col(N);
        for (int i = 0; i < N; ++i) { h_row[i] = i / 8; h_col[i] = i % 8; }
        std::vector<__nv_bfloat16> h_q(N * 1536), h_k(N * 1536), h_v(N * 1536);
        std::vector<__nv_bfloat16> h_qb(1536), h_kb(1536), h_vb(1536);
        for (int i = 0; i < N * 1536; ++i) {
            h_q[i] = __float2bfloat16_rn(sinf(i * 0.01f) * 0.5f);
            h_k[i] = __float2bfloat16_rn(cosf(i * 0.02f) * 0.5f);
            h_v[i] = __float2bfloat16_rn(sinf(i * 0.03f) * 0.5f);
        }
        for (int i = 0; i < 1536; ++i) {
            h_qb[i] = __float2bfloat16_rn(0.01f);
            h_kb[i] = __float2bfloat16_rn(-0.01f);
            h_vb[i] = __float2bfloat16_rn(0.02f);
        }
        __nv_bfloat16 *d_qi, *d_ki, *d_vi, *d_qb, *d_kb, *d_vb, *d_qh, *d_kh, *d_vh, *d_oh, *d_out;
        int32_t *d_r, *d_c;
        void* d_sp;
        CUDA_CHECK(cudaMalloc(&d_qi, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_ki, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_vi, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_qb, 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_kb, 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_vb, 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_qh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_kh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_vh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_oh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_out, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_r, N * 4));
        CUDA_CHECK(cudaMalloc(&d_c, N * 4));
        CUDA_CHECK(cudaMalloc(&d_sp, 4ull << 20));
        CUDA_CHECK(cudaMemcpy(d_qi, h_q.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ki, h_k.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vi, h_v.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qb, h_qb.data(), 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kb, h_kb.data(), 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vb, h_vb.data(), 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r, h_row.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c, h_col.data(), N * 4, cudaMemcpyHostToDevice));

        k_vis_qkv_bias_rope_to_hm<<<dim3(N, kVisHeads), 48, 0, st>>>(
            d_qi, d_ki, d_vi, d_qb, d_kb, d_vb, d_r, d_c, d_qh, d_kh, d_vh, N);
        std::vector<int> segs = {0, 24, 48};
        run_segmented_attention(cublas, d_qh, d_kh, d_vh, d_oh, d_sp, 4ull << 20, N, segs, st);
        k_vis_hm_to_tm<<<256, 256, 0, st>>>(d_oh, d_out, N);
        std::vector<__nv_bfloat16> h_out(N * 1536);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, N * 1536 * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        // CPU FP64 check on tok 0 & tok 30 (seg 0=[0..24), seg 1=[24..48))
        auto rope_vec = [&](const std::vector<__nv_bfloat16>& src,
                            const std::vector<__nv_bfloat16>& b, int tok, int h) {
            std::vector<double> out(96);
            double pw = h_col[tok] + 1, ph = h_row[tok] + 1;
            for (int d = 0; d < 48; ++d) {
                double inv = 1.0 / std::pow(10000.0, (2.0 * (d < 24 ? d : d - 24)) / 48.0);
                double ang = (d < 24 ? pw : ph) * inv;
                double cv = std::cos(ang), sv = std::sin(ang);
                double x0 = __bfloat162float(src[tok * 1536 + h * 96 + d]) + __bfloat162float(b[h * 96 + d]);
                double x1 = __bfloat162float(src[tok * 1536 + h * 96 + d + 48]) + __bfloat162float(b[h * 96 + d + 48]);
                out[d]      = x0 * cv - x1 * sv;
                out[d + 48] = x1 * cv + x0 * sv;
            }
            return out;
        };
        double max_e = 0.0;
        const double sc = 1.0 / std::sqrt(96.0);
        for (int tok : {0, 30}) {
            int s0 = (tok < 24) ? 0 : 24, s1 = (tok < 24) ? 24 : 48;
            for (int h = 0; h < 16; ++h) {
                auto qv = rope_vec(h_q, h_qb, tok, h);
                std::vector<double> scores(s1 - s0);
                double mx = -1e30;
                for (int j = s0; j < s1; ++j) {
                    auto kv = rope_vec(h_k, h_kb, j, h);
                    double dot = 0.0;
                    for (int d = 0; d < 96; ++d) dot += qv[d] * kv[d];
                    scores[j - s0] = dot * sc;
                    mx = std::max(mx, scores[j - s0]);
                }
                double sm = 0.0;
                for (double& x : scores) { x = std::exp(x - mx); sm += x; }
                for (int d = 0; d < 96; ++d) {
                    double acc = 0.0;
                    for (int j = s0; j < s1; ++j) {
                        double vv = __bfloat162float(h_v[j * 1536 + h * 96 + d]) + __bfloat162float(h_vb[h * 96 + d]);
                        acc += (scores[j - s0] / sm) * vv;
                    }
                    max_e = std::max(max_e, std::fabs(acc - __bfloat162float(h_out[tok * 1536 + h * 96 + d])));
                }
            }
        }
        fprintf(stderr, "  [3] NeoX 2D RoPE + Segmented Attn max_err = %.6f\n", max_e);
        cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_qb); cudaFree(d_kb); cudaFree(d_vb);
        cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_oh); cudaFree(d_out);
        cudaFree(d_r); cudaFree(d_c); cudaFree(d_sp);
        if (max_e > 1e-2) return false;
    }

    // Test 4: Pixel shuffle 2x2 channel-outer + GeLU-erf
    {
        const int gh = 4, gw = 6, N = 24, M = 6;
        std::vector<int32_t> h_inv, h_r, h_c;
        std::vector<int> win_offs;
        build_window_layout(gh, gw, h_inv, h_r, h_c, win_offs);
        std::vector<__nv_bfloat16> h_in(N * 1536);
        for (int w = 0; w < N; ++w)
            for (int c = 0; c < 1536; ++c)
                h_in[w * 1536 + c] = __float2bfloat16_rn((float)((w * 17 + c) % 100) * 0.01f);

        __nv_bfloat16 *d_in, *d_out;
        int32_t* d_inv;
        CUDA_CHECK(cudaMalloc(&d_in, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_out, M * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_inv, N * 4));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv, h_inv.data(), N * 4, cudaMemcpyHostToDevice));
        k_vis_pixel_shuffle_channel_outer<<<256, 256, 0, st>>>(d_in, d_inv, d_out, gh, gw);
        k_vis_bias_gelu_erf<<<256, 256, 0, st>>>(d_out, nullptr, M * 6144, 6144);
        std::vector<__nv_bfloat16> h_out(M * 6144);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, M * 6144 * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        double max_e = 0.0;
        for (int r2 = 0; r2 < 2; ++r2) {
            for (int c2 = 0; c2 < 3; ++c2) {
                int o = r2 * 3 + c2;
                for (int s = 0; s < 4; ++s) {
                    int r = r2 * 2 + (s >> 1), c = c2 * 2 + (s & 1);
                    int w = h_inv[r * gw + c];
                    for (int ch : {0, 7, 1535}) {
                        double v = __bfloat162float(h_in[w * 1536 + ch]);
                        double ref = 0.5 * v * (1.0 + std::erf(v * 0.7071067811865475));
                        max_e = std::max(max_e, std::fabs(ref - __bfloat162float(h_out[o * 6144 + ch * 4 + s])));
                    }
                }
            }
        }
        fprintf(stderr, "  [4] Pixel Shuffle channel-outer + GeLU-erf max_err = %.6f\n", max_e);
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_inv);
        if (max_e > 1e-2) return false;
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(st);
    fprintf(stderr, "=== ALL MUSE VISION SELF-TESTS PASSED ===\n");
    return true;
}

} // namespace muse
