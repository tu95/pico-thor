#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace muse {

// ============================================================================
// Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 Assistant Exact Constants
// ============================================================================
constexpr int kVocab           = 202048;
constexpr int kHidden          = 6656;
constexpr int kInter           = 19968;
constexpr int kLayers          = 52;
constexpr int kQHeads          = 32;
constexpr int kKVHeads         = 2;
constexpr int kHeadDim         = 128;
constexpr int kQDim            = kQHeads * kHeadDim;   // 4096
constexpr int kKVDim           = kKVHeads * kHeadDim;  // 256
constexpr int kQkvgDim         = kQDim + 2 * kKVDim + kQDim; // 8704 (fused [Q, K, V, Gate])
constexpr int kGqaRatio        = kQHeads / kKVHeads;   // 16
constexpr int kSwaWindow       = 2048;                 // attends to [max(0, pos - 2047), pos]
constexpr int kSwaRingCap      = 4096;                 // power of 2 > 2048+16 so rejected DFlash writes never overwrite live SWA slots
constexpr int kFullLayers      = 13;                   // layers 3,7,11,...,51 (NoPE)
constexpr int kSwaLayers       = 39;                   // all other layers (NeoX RoPE)
constexpr float kRopeTheta     = 500000.0f;
constexpr float kRmsEps        = 1e-5f;
constexpr float kPostNormEps   = 1e-8f;
constexpr float kQkScaleFactor = 3.87f;
// scaling = qk_scale_factor / sqrt(head_dim) = 3.87 / sqrt(128)
constexpr float kAttnScale     = 0.34206290540827426f;
constexpr float kOutputMult    = 0.19611613513818404f;
constexpr float kSoftCap       = 20.0f;

// Canonical Muse-Glimmer-1.5 Special Token IDs
constexpr int32_t kTokBos      = 200000; // <|begin_of_text|>
constexpr int32_t kTokEos      = 200001; // <|end_of_text|>
constexpr int32_t kTokEom      = 200007; // <|eom|>
constexpr int32_t kTokEot      = 200008; // <|eot|>
constexpr int32_t kTokPad      = 200018; // <|finetune_right_pad|>
constexpr int32_t kTokStart    = 200022; // <|start|>
constexpr int32_t kTokMessage    = 200023; // <|message|>
constexpr int32_t kTokImageStart = 200080; // <|image_start|>
constexpr int32_t kTokImageEnd   = 200081; // <|image_end|>
constexpr int32_t kTokVideo      = 200091; // <|video|>
constexpr int32_t kTokPatch      = 200092; // <|patch|>

// Native ViT-G/14 Vision Tower + Adapter + Projection (Muse-Glimmer-1.5)
constexpr int kVisLayers      = 50;
constexpr int kVisHidden      = 1536;
constexpr int kVisInter       = 8960;
constexpr int kVisHeads       = 16;
constexpr int kVisHeadDim     = 96;
constexpr int kVisPatch       = 14;
constexpr int kVisTemporal    = 2;
constexpr int kVisMerge       = 2;

constexpr int kVisWindowSize  = 32;
constexpr int kVisPosGrid     = 32;
constexpr float kVisEps       = 1e-5f;
constexpr float kVisRopeTheta = 10000.0f;
constexpr int kVisOutHidden   = 6144; // 1536 * 4
constexpr int kVisProjHidden  = 4096;

inline constexpr bool is_vis_full_layer(int l) { return ((l & 3) == 3) || (l == kVisLayers - 1); }

// DFlash-2 Assistant (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
constexpr int kDfLayers        = 5;
constexpr int kDfQHeads        = 32;
constexpr int kDfKVHeads       = 8;
constexpr int kDfGqaRatio      = kDfQHeads / kDfKVHeads; // 4
constexpr int kDfHeadDim       = 128;
constexpr int kDfQDim          = kDfQHeads * kDfHeadDim;  // 4096
constexpr int kDfKVDim         = kDfKVHeads * kDfHeadDim; // 1024
constexpr int kDfBlock         = 16;
constexpr int kDfDrafts        = 15;
constexpr int32_t kDfMaskToken = 201818;
constexpr int kDfWindow        = 2048;
constexpr int kDfRingCap       = 2048;
constexpr float kDfRopeTheta   = 500000.0f;
constexpr float kDfRmsEps      = 1e-5f;
constexpr float kDfAttnScale   = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int kDfConvTaps      = 2;
constexpr int kDfConvGroupSize = 16;
constexpr int kDfConvNGroups   = kHidden / kDfConvGroupSize; // 416
constexpr int kDfSelRank       = 256;
constexpr int kDfSelTopK       = 16;
constexpr int kDfNumTaps       = 5;
constexpr int kDfTapLayers[kDfNumTaps] = {1, 13, 25, 37, 49}; // captured AFTER target layer i

inline constexpr bool is_full_layer(int l) { return (l & 3) == 3; }
inline constexpr int full_layer_idx(int l) { return l >> 2; }
inline constexpr int swa_layer_idx(int l)  { return l - (l >> 2); }

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e); \
        std::exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[cuBLAS ERROR] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while (0)

#ifdef __CUDACC__

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Blackwell 128x4 NVFP4 scale-factor swizzle index (cuBLASLt VEC16_UE4M3)
__device__ __host__ __forceinline__ size_t nvfp4_sf_idx(int row, int kb, int KB) {
    const int k_tiles = (KB + 3) >> 2;
    const int r_tile  = row >> 7;
    const int r_in    = row & 127;
    const int k_tile  = kb >> 2;
    const int k_in    = kb & 3;
    const int r32     = r_in & 31;
    const int r4      = r_in >> 5;
    return (((size_t)r_tile * k_tiles + k_tile) * 32 + r32) * 16 + (size_t)r4 * 4 + k_in;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short pair = (unsigned short)b;
    float out;
    asm("{ .reg .b32 h2; .reg .b16 h0, h1;\n"
        "  cvt.rn.f16x2.e4m3x2 h2, %1;\n"
        "  mov.b32 {h0, h1}, h2;\n"
        "  cvt.f32.f16 %0, h0; }" : "=f"(out) : "h"(pair));
    return out;
#else
    return float(__nv_fp8_e4m3(b));
#endif
}

__device__ __forceinline__ uint32_t ue4m3_to_f16x2_u32(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(u));
    return d;
#else
    const uint32_t u7 = u & 0x7Fu;
    const uint32_t h  = (u7 == 0x7Fu) ? 0u : ((u7 < 8u) ? (u7 << 7) : (0x2000u + (u7 << 7)));
    const uint32_t p  = h | (h << 16);
    if (u7 < 8u) {
        const uint32_t s = 0x5C005C00u; // 256.0f
        __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&p), *reinterpret_cast<const __half2*>(&s));
        return *reinterpret_cast<uint32_t*>(&r);
    }
    return p;
#endif
}

__device__ __forceinline__ void ue4m3x2_to_f16x2_2(uint16_t s2, uint32_t (&sc)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t lo;
    asm("{ .reg .b32 z; mov.b32 z, 0;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, %1; and.b32 %0, %0, 0x7FFF7FFF; max.f16x2 %0, %0, z; }"
        : "=r"(lo) : "h"(s2));
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(sc[0]) : "r"(lo));
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(sc[1]) : "r"(lo));
#else
    sc[0] = ue4m3_to_f16x2_u32(s2 & 0xFFu);
    sc[1] = ue4m3_to_f16x2_u32((s2 >> 8) & 0xFFu);
#endif
}

__device__ __forceinline__ void ue4m3x4_to_f16x2_4(uint32_t s4, uint32_t (&sc)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t lo, hi;
    asm("{ .reg .b16 h0, h1; .reg .b32 z;\n"
        "  mov.b32 {h0, h1}, %2; mov.b32 z, 0;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, h0; and.b32 %0, %0, 0x7FFF7FFF; max.f16x2 %0, %0, z;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, h1; and.b32 %1, %1, 0x7FFF7FFF; max.f16x2 %1, %1, z; }"
        : "=r"(lo), "=r"(hi) : "r"(s4));
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(sc[0]) : "r"(lo));
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(sc[1]) : "r"(lo));
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(sc[2]) : "r"(hi));
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(sc[3]) : "r"(hi));
#else
#pragma unroll
    for (int p = 0; p < 4; ++p) sc[p] = ue4m3_to_f16x2_u32((s4 >> (p * 8)) & 0xFFu);
#endif
}

__device__ __forceinline__ void e2m1x8_to_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
    const uint32_t kScale16384 = 0x74007400u; // 16384.0f
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b    = (w >> (8 * j)) & 0xFFu;
        const uint32_t pair = (b & 0x0Fu) | ((b & 0xF0u) << 12);
        const uint32_t raw  = ((pair & 0x00080008u) << 12) | ((pair & 0x00070007u) << 9);
        __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kScale16384));
        d[j] = *reinterpret_cast<uint32_t*>(&r);
    }
#endif
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void e2m1x8_scaled_to_f16x2(uint32_t w, uint32_t sc_h2, uint32_t (&h)[4]) {
    uint32_t d[4];
    e2m1x8_to_f16x2(w, d);
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = hmul2_u32(d[j], sc_h2);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_clamped(uint4 xv) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 out;
    __half2* o = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(p[j]);
        f.x = fminf(fmaxf(f.x, -65000.0f), 65000.0f);
        f.y = fminf(fmaxf(f.y, -65000.0f), 65000.0f);
        o[j] = __float22half2_rn(f);
    }
    return out;
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ld_v8_u32(const void* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
                   "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
                 : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldg(p + 0), b = __ldg(p + 1);
    out[0]=a.x; out[1]=a.y; out[2]=a.z; out[3]=a.w;
    out[4]=b.x; out[5]=b.y; out[6]=b.z; out[7]=b.w;
#endif
}

__device__ __forceinline__ void st_v8_u32(void* ptr, const uint32_t (&in)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(in[0]), "r"(in[1]), "r"(in[2]), "r"(in[3]),
                    "r"(in[4]), "r"(in[5]), "r"(in[6]), "r"(in[7])
                 : "memory");
#else
    uint4* p = reinterpret_cast<uint4*>(ptr);
    p[0] = make_uint4(in[0], in[1], in[2], in[3]);
    p[1] = make_uint4(in[4], in[5], in[6], in[7]);
#endif
}

__device__ __forceinline__ uint32_t pack_bf162_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(a), "f"(b));
    return d;
#else
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ float2 bf16x2_u32_to_f2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t f16x2_u32_to_bf16x2_u32(uint32_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t b2;
    asm("{ .reg .b16 h0, h1; .reg .f32 f0, f1;\n"
        "  mov.b32 {h0, h1}, %1;\n"
        "  cvt.f32.f16 f0, h0;\n"
        "  cvt.f32.f16 f1, h1;\n"
        "  cvt.rn.bf16x2.f32 %0, f1, f0; }" : "=r"(b2) : "r"(h2));
    return b2;
#else
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return pack_bf162_rn(f.x, f.y);
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ float ptx_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(out) : "f"(x));
    return (uint8_t)(out & 0xFFu);
#else
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(x);
    return *reinterpret_cast<uint8_t*>(&q);
#endif
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; mov.b16 %0, {b, b}; }"
        : "=h"(out) : "f"(lo), "f"(hi));
    return (uint8_t)(out & 0xFFu);
#else
    auto nib = [](float x) -> uint8_t {
        uint8_t sgn = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint8_t c = (uint8_t)((a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
                            + (a > 2.50f) + (a >= 3.50f) + (a > 5.00f));
        return sgn | c;
    };
    return (uint8_t)(nib(lo) | (nib(hi) << 4));
#endif
}

__device__ __forceinline__ uint32_t f32x8_to_e2m1x8(float v0, float v1, float v2, float v3,
                                                    float v4, float v5, float v6, float v7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3}; }"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
#else
    return (uint32_t)f32x2_to_e2m1x2(v0, v1)
        | ((uint32_t)f32x2_to_e2m1x2(v2, v3) << 8)
        | ((uint32_t)f32x2_to_e2m1x2(v4, v5) << 16)
        | ((uint32_t)f32x2_to_e2m1x2(v6, v7) << 24);
#endif
}

#endif // __CUDACC__

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    GpuBuf() = default;
    ~GpuBuf() { free(); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    void alloc(size_t n) {
        free();
        if (n == 0) return;
        CUDA_CHECK(cudaMalloc(&ptr, n));
        bytes = n;
    }
    void zero(cudaStream_t st = nullptr) {
        if (ptr && bytes) CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, st));
    }
    void free() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

} // namespace muse
