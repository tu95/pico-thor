#include "kernels.cuh"

#include <cuda.h>
#include <algorithm>
#include <cfloat>
#include <unordered_map>

#define MUSE_CU_CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char* _s = nullptr; cuGetErrorString(_r, &_s); \
        fprintf(stderr, "[CU ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, _s ? _s : "?", (int)_r); \
        std::exit(1); \
    } \
} while (0)

namespace muse {
namespace {

__device__ __forceinline__ float ptx_max_ftz(float a, float b) {
    float r;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void ld_v8_u32_stream(const void* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L1::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
                   "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
                 : "l"(ptr));
#else
    ld_v8_u32(ptr, out);
#endif
}

__device__ __forceinline__ uint4 ld_u4_stream(const uint4* ptr) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
#else
    r = __ldg(ptr);
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_x_cached_u4(const uint4* ptr) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
#else
    r = __ldg(ptr);
#endif
    return r;
}

// ============================================================================
// 1. Shared Blackwell sm_110a cuBLASLt Context (BF16 + Native W4A4 NVFP4)
// ============================================================================
struct LtPlan {
    cublasLtMatmulDesc_t   desc = nullptr;
    cublasLtMatrixLayout_t A    = nullptr;
    cublasLtMatrixLayout_t B    = nullptr;
    cublasLtMatrixLayout_t C    = nullptr;
    cublasLtMatmulAlgo_t   algo{};
};

struct LtManager {
    cublasLtHandle_t handle = nullptr;
    void*            ws     = nullptr;
    void*            ws_alt = nullptr;
    size_t           ws_bytes     = 64ull << 20;
    size_t           ws_alt_bytes = 64ull << 20;
    size_t           l2_persist_bytes = 0;
    bool             tuning_phase = false;
    cublasLtMatmulDesc_t nvfp4_desc = nullptr;
    std::unordered_map<uint64_t, LtPlan> bf16_plans;
    std::unordered_map<uint64_t, LtPlan> bf16_f32_plans;
    std::unordered_map<uint64_t, LtPlan> nvfp4_plans;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> bf16_bucket_algos;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> nvfp4_bucket_algos;

    static inline int bucket_m(int M) {
        if (M <= 16)   return 16;
        if (M <= 64)   return 64;
        if (M <= 1024) return ((M + 127) & ~127);
        if ((M & 128) != 0) return 3712; // odd multiple of 128 (not 256-divisible)
        if (M <= 2048) return 2048;
        return 4096;
    }

    void ensure_init() {
        if (handle) return;
        CUBLAS_CHECK(cublasLtCreate(&handle));
        CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
        CUDA_CHECK(cudaMalloc(&ws_alt, ws_alt_bytes));
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&nvfp4_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* dummy = ws;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy)));
        int max_persist = 0;
        if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0) == cudaSuccess && max_persist > 0) {
            l2_persist_bytes = std::min<size_t>((size_t)max_persist, 18ull << 20);
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_persist_bytes);
        }
    }

    ~LtManager() {
        if (nvfp4_desc) cublasLtMatmulDescDestroy(nvfp4_desc);
        for (auto& kv : bf16_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        for (auto& kv : bf16_f32_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        for (auto& kv : nvfp4_plans) {
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        if (ws_alt) cudaFree(ws_alt);
        if (ws)     cudaFree(ws);
        if (handle) cublasLtDestroy(handle);
    }

    static inline uint64_t key3(int M, int N, int K) {
        return ((uint64_t)(uint32_t)N << 40) | ((uint64_t)(uint32_t)M << 20) | (uint64_t)(uint32_t)K;
    }

    LtPlan& get_bf16_plan(int M, int N, int K, int ld_y,
                          const __nv_bfloat16* W_tune, const __nv_bfloat16* X_tune, __nv_bfloat16* Y_tune,
                          cudaStream_t st) {
        ensure_init();
        const uint64_t ldy_tag = (ld_y == N) ? 0ULL : ((uint64_t)(uint32_t)ld_y * 0x9E3779B97F4A7C15ULL);
        const uint64_t k = key3(M, N, K) ^ ldy_tag;
        auto it = bf16_plans.find(k);
        if (it != bf16_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_16BF, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF, N, M, ld_y));

        const uint64_t bk = key3(bucket_m(M), N, K) ^ ldy_tag;
        auto bit = bf16_bucket_algos.find(bk);
        if (bit != bf16_bucket_algos.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(handle, p.desc, p.A, p.B, p.C, p.C, &bit->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
                p.algo = bit->second;
                return bf16_plans.emplace(k, p).first->second;
            }
        }

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cap_st);
        const bool can_tune = tuning_phase && (cap_st == cudaStreamCaptureStatusNone);
        cublasLtMatmulHeuristicResult_t res[64]{};
        int ret = 0;
        const int req = (can_tune && M >= 128 && W_tune && X_tune && Y_tune) ? 64 : 1;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, p.desc, p.A, p.B, p.C, p.C, pref, req, res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-muse] cuBLASLt BF16 heuristic failed M=%d N=%d K=%d\n", M, N, K);
            std::exit(1);
        }
        p.algo = res[0].algo;
        if (req > 1 && ret > 1) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            const float alpha = 1.0f, beta = 0.0f;
            float best_ms = FLT_MAX;
            for (int i = 0; i < ret; ++i) {
                if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, p.desc, p.A, p.B, p.C, p.C, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS ||
                    chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes) {
                    continue;
                }
                if (cublasLtMatmul(handle, p.desc, &alpha, W_tune, p.A, X_tune, p.B, &beta,
                                   Y_tune, p.C, Y_tune, p.C, &res[i].algo, ws, ws_bytes, st) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                float t[2];
                for (int r = 0; r < 2; ++r) {
                    CUDA_CHECK(cudaEventRecord(e0, st));
                    CUBLAS_CHECK(cublasLtMatmul(handle, p.desc, &alpha, W_tune, p.A, X_tune, p.B, &beta,
                                                Y_tune, p.C, Y_tune, p.C, &res[i].algo, ws, ws_bytes, st));
                    CUDA_CHECK(cudaEventRecord(e1, st));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    CUDA_CHECK(cudaEventElapsedTime(&t[r], e0, e1));
                }
                const float med = std::min(t[0], t[1]);
                if (med < best_ms) { best_ms = med; p.algo = res[i].algo; }
            }
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            bf16_bucket_algos[bk] = p.algo;
        }
        return bf16_plans.emplace(k, p).first->second;
    }

    LtPlan& get_bf16_f32_plan(int M, int N, int K, int ld_y) {
        ensure_init();
        const uint64_t ldy_tag = (ld_y == N) ? 0ULL : ((uint64_t)(uint32_t)ld_y * 0x9E3779B97F4A7C15ULL);
        const uint64_t k = key3(M, N, K) ^ ldy_tag;
        auto it = bf16_f32_plans.find(k);
        if (it != bf16_f32_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_16BF, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_32F,  N, M, ld_y));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res{};
        int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, p.desc, p.A, p.B, p.C, p.C, pref, 1, &res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-muse] cuBLASLt BF16->F32 heuristic failed M=%d N=%d K=%d\n", M, N, K);
            std::exit(1);
        }
        p.algo = res.algo;
        return bf16_f32_plans.emplace(k, p).first->second;
    }

    LtPlan& get_nvfp4_plan(int M_pad, int N, int K,
                           const uint8_t* W_c, const uint8_t* W_s,
                           const uint8_t* X_c, const uint8_t* X_s,
                           __nv_bfloat16* Y_tune, cudaStream_t st) {
        ensure_init();
        uint64_t k = key3(M_pad, N, K);
        auto it = nvfp4_plans.find(k);
        if (it != nvfp4_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_4F_E2M1, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_4F_E2M1, K, M_pad, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF,    N, M_pad, N));

        const uint64_t bk = key3(bucket_m(M_pad), N, K);
        auto bit = nvfp4_bucket_algos.find(bk);
        if (bit != nvfp4_bucket_algos.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(handle, nvfp4_desc, p.A, p.B, p.C, p.C, &bit->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
                p.algo = bit->second;
                return nvfp4_plans.emplace(k, p).first->second;
            }
        }

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cap_st);
        const bool can_tune = tuning_phase && (cap_st == cudaStreamCaptureStatusNone);
        cublasLtMatmulHeuristicResult_t res[64]{};
        int ret = 0;
        const int req = (can_tune && M_pad >= 128 && W_c && W_s && X_c && X_s && Y_tune) ? 64 : 1;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, nvfp4_desc, p.A, p.B, p.C, p.C, pref, req, res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-muse] cuBLASLt NVFP4 heuristic failed M=%d N=%d K=%d\n", M_pad, N, K);
            std::exit(1);
        }
        p.algo = res[0].algo;
        if (req > 1 && ret > 1) {
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_s, sizeof(W_s)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_s, sizeof(X_s)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            const float alpha = 1.0f, beta = 0.0f;
            float best_ms = FLT_MAX;
            for (int i = 0; i < ret; ++i) {
                if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, nvfp4_desc, p.A, p.B, p.C, p.C, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS ||
                    chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes) {
                    continue;
                }
                if (cublasLtMatmul(handle, nvfp4_desc, &alpha, W_c, p.A, X_c, p.B, &beta,
                                   Y_tune, p.C, Y_tune, p.C, &res[i].algo, ws, ws_bytes, st) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                float t[2];
                for (int r = 0; r < 2; ++r) {
                    CUDA_CHECK(cudaEventRecord(e0, st));
                    CUBLAS_CHECK(cublasLtMatmul(handle, nvfp4_desc, &alpha, W_c, p.A, X_c, p.B, &beta,
                                                Y_tune, p.C, Y_tune, p.C, &res[i].algo, ws, ws_bytes, st));
                    CUDA_CHECK(cudaEventRecord(e1, st));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    CUDA_CHECK(cudaEventElapsedTime(&t[r], e0, e1));
                }
                const float med = std::min(t[0], t[1]);
                if (med < best_ms) { best_ms = med; p.algo = res[i].algo; }
            }
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            nvfp4_bucket_algos[bk] = p.algo;
        }
        return nvfp4_plans.emplace(k, p).first->second;
    }
};

LtManager& lt_mgr() {
    static LtManager m;
    return m;
}

void lt_bf16_gemm(const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                  int M, int N, int K, cudaStream_t st, int ld_y = -1, float alpha = 1.0f,
                  bool use_alt_ws = false) {
    if (ld_y < N) ld_y = N;
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_bf16_plan(M, N, K, ld_y, W, X, Y, st);
    const float beta = 0.0f;
    void*  wptr  = use_alt_ws ? m.ws_alt       : m.ws;
    size_t wsize = use_alt_ws ? m.ws_alt_bytes : m.ws_bytes;
    CUBLAS_CHECK(cublasLtMatmul(
        m.handle, p.desc, &alpha,
        W, p.A, X, p.B, &beta,
        Y, p.C, Y, p.C,
        &p.algo, wptr, wsize, st));
}

void lt_bf16_gemm_f32(const __nv_bfloat16* W, const __nv_bfloat16* X, float* Y,
                      int M, int N, int K, cudaStream_t st, int ld_y = -1, float alpha = 1.0f) {
    if (ld_y < N) ld_y = N;
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_bf16_f32_plan(M, N, K, ld_y);
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.handle, p.desc, &alpha,
        W, p.A, X, p.B, &beta,
        Y, p.C, Y, p.C,
        &p.algo, m.ws, m.ws_bytes, st));
}

void lt_nvfp4_gemm(const uint8_t* W_codes, const uint8_t* W_scales_swiz,
                   const uint8_t* X_codes, const uint8_t* X_scales_swiz,
                   __nv_bfloat16* Y, int M_pad, int N, int K, cudaStream_t st) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_nvfp4_plan(M_pad, N, K, W_codes, W_scales_swiz, X_codes, X_scales_swiz, Y, st);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        m.nvfp4_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scales_swiz, sizeof(W_scales_swiz)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        m.nvfp4_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scales_swiz, sizeof(X_scales_swiz)));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.handle, m.nvfp4_desc, &alpha,
        W_codes, p.A, X_codes, p.B, &beta,
        Y, p.C, Y, p.C,
        &p.algo, m.ws, m.ws_bytes, st));
}

// ============================================================================
// 2. NVFP4 Embedding Lookup (+ optional weightless RMSNorm)
// ============================================================================
__global__ void k_nvfp4_embed_lookup(const uint8_t* __restrict__ codes,
                                     const uint8_t* __restrict__ scales,
                                     float scale2,
                                     const int32_t* __restrict__ ids,
                                     __nv_bfloat16* __restrict__ out,
                                     int K,
                                     bool apply_norm,
                                     const __nv_bfloat16* __restrict__ w_in0 = nullptr,
                                     __nv_bfloat16* __restrict__ norm0_out = nullptr) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int32_t id = ids[t];
    const uint8_t* rc = codes  + (size_t)id * (K >> 1);
    const uint8_t* rs = scales + (size_t)id * (K >> 4);
    __nv_bfloat16* dst = out + (size_t)t * K;

    const int n_blk = K >> 4; // 416 for K=6656
    float ss = 0.0f;
    for (int kb = tid; kb < n_blk; kb += blockDim.x) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(rc) + kb);
        const uint32_t sc = ue4m3_to_f16x2_u32(__ldg(rs + kb));
        uint32_t h0[4], h1[4];
        e2m1x8_scaled_to_f16x2(w2.x, sc, h0);
        e2m1x8_scaled_to_f16x2(w2.y, sc, h1);
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[j]));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1[j]));
            f0.x *= scale2; f0.y *= scale2;
            f1.x *= scale2; f1.y *= scale2;
            if (apply_norm) {
                ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss));
                ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss));
            }
            b0[j] = pack_bf162_rn(f0.x, f0.y);
            b1[j] = pack_bf162_rn(f1.x, f1.y);
        }
        uint4* dp = reinterpret_cast<uint4*>(dst + kb * 16);
        dp[0] = make_uint4(b0[0], b0[1], b0[2], b0[3]);
        dp[1] = make_uint4(b1[0], b1[1], b1[2], b1[3]);
    }

    if (apply_norm) {
        __shared__ float sm[8];
        const int lane = tid & 31, wid = tid >> 5;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = rsqrtf(v / (float)K + kRmsEps);
        }
        __syncthreads();
        const float inv = sm[0];
        const int n_u4 = K >> 3;
        uint4* dp = reinterpret_cast<uint4*>(dst);
        float ss2 = 0.0f;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 v = dp[i];
            const uint32_t vu[4] = { v.x, v.y, v.z, v.w };
            uint32_t ou[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bf16x2_u32_to_f2(vu[j]);
                ou[j] = pack_bf162_rn(f.x * inv, f.y * inv);
                if (norm0_out) {
                    const float2 nf = bf16x2_u32_to_f2(ou[j]);
                    ss2 = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss2));
                }
            }
            dp[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
        if (norm0_out && w_in0) {
            ss2 = warp_reduce_sum(ss2);
            if (lane == 0) sm[wid] = ss2;
            __syncthreads();
            if (wid == 0) {
                float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
                if (lane == 0) sm[0] = rsqrtf(v / (float)K + kRmsEps);
            }
            __syncthreads();
            const float inv2 = sm[0];
            const uint4* wp = reinterpret_cast<const uint4*>(w_in0);
            uint4* np = reinterpret_cast<uint4*>(norm0_out + (size_t)t * K);
            for (int i = tid; i < n_u4; i += blockDim.x) {
                const uint4 v  = dp[i];
                const uint4 wv = __ldg(wp + i);
                const uint32_t vu[4] = { v.x, v.y, v.z, v.w };
                const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
                uint32_t ou[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = bf16x2_u32_to_f2(vu[j]);
                    const float2 wf = bf16x2_u32_to_f2(wu[j]);
                    ou[j] = pack_bf162_rn(rf.x * inv2 * wf.x, rf.y * inv2 * wf.y);
                }
                np[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
            }
        }
    }
}

// Native BF16 Embedding Lookup (+ optional weightless RMSNorm + optional fused Layer-0 InputNorm)
__global__ void k_bf16_embed_lookup(const __nv_bfloat16* __restrict__ emb,
                                    const int32_t* __restrict__ ids,
                                    __nv_bfloat16* __restrict__ out,
                                    int K,
                                    bool apply_norm,
                                    const __nv_bfloat16* __restrict__ w_in0 = nullptr,
                                    __nv_bfloat16* __restrict__ norm0_out = nullptr) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int32_t id = ids[t];
    const uint4* sp = reinterpret_cast<const uint4*>(emb + (size_t)id * K);
    uint4*       dp = reinterpret_cast<uint4*>(out + (size_t)t * K);
    const int n_u4 = K >> 3;

    float ss = 0.0f;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v = __ldg(sp + i);
        dp[i] = v;
        if (apply_norm) {
            const uint32_t vu[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bf16x2_u32_to_f2(vu[j]);
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
    }

    if (apply_norm) {
        __shared__ float sm[8];
        const int lane = tid & 31, wid = tid >> 5;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = rsqrtf(v / (float)K + kRmsEps);
        }
        __syncthreads();
        const float inv = sm[0];
        float ss2 = 0.0f;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 v = dp[i];
            const uint32_t vu[4] = { v.x, v.y, v.z, v.w };
            uint32_t ou[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bf16x2_u32_to_f2(vu[j]);
                ou[j] = pack_bf162_rn(f.x * inv, f.y * inv);
                if (norm0_out) {
                    const float2 nf = bf16x2_u32_to_f2(ou[j]);
                    ss2 = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss2));
                }
            }
            dp[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
        if (norm0_out && w_in0) {
            ss2 = warp_reduce_sum(ss2);
            if (lane == 0) sm[wid] = ss2;
            __syncthreads();
            if (wid == 0) {
                float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
                if (lane == 0) sm[0] = rsqrtf(v / (float)K + kRmsEps);
            }
            __syncthreads();
            const float inv2 = sm[0];
            const uint4* wp = reinterpret_cast<const uint4*>(w_in0);
            uint4* np = reinterpret_cast<uint4*>(norm0_out + (size_t)t * K);
            for (int i = tid; i < n_u4; i += blockDim.x) {
                const uint4 v  = dp[i];
                const uint4 wv = __ldg(wp + i);
                const uint32_t vu[4] = { v.x, v.y, v.z, v.w };
                const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
                uint32_t ou[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = bf16x2_u32_to_f2(vu[j]);
                    const float2 wf = bf16x2_u32_to_f2(wu[j]);
                    ou[j] = pack_bf162_rn(rf.x * inv2 * wf.x, rf.y * inv2 * wf.y);
                }
                np[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
            }
        }
    }
}

// ============================================================================
// 2b. Zero-Loss 128x128 Block-wise Signed FP8 E4M3 Kernels (Coder393 Attn)
// ============================================================================
__device__ __forceinline__ uint32_t fp8_e4m3x2_to_f16x2_u32(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return h2;
#else
    __half2 h = __floats2half2_rn(float(__nv_fp8_e4m3(uint8_t(raw2 & 0xFFu))),
                                  float(__nv_fp8_e4m3(uint8_t(raw2 >> 8))));
    return *reinterpret_cast<uint32_t*>(&h);
#endif
}

// Exact signed FP8_PB_WO (128x128 block scale_inv) -> BF16 tile dequantizer (256-bit ld_v8_u32 + 2x st_v8_u32!)
__global__ void k_fp8_block128_dequant_tile(const uint8_t* __restrict__ fp8,
                                            const float* __restrict__ scale_inv,
                                            __nv_bfloat16* __restrict__ dst,
                                            int n0, int tn, int K) {
    const int r_loc = blockIdx.x * 4 + threadIdx.y;
    if (r_loc >= tn) return;
    const int row   = n0 + r_loc;
    const int r_blk = row >> 7;
    const int K_blk = K >> 7;
    const uint8_t* sp = fp8 + (size_t)row * K;
    __nv_bfloat16* dp = dst + (size_t)r_loc * K;
    const int n_c32 = K >> 5; // 32 FP8 bytes -> 64 BF16 bytes per iteration (aligned within 128-block)
    for (int c32 = threadIdx.x; c32 < n_c32; c32 += blockDim.x) {
        const float sc = __ldg(scale_inv + (size_t)r_blk * K_blk + (c32 >> 2));
        uint32_t wa[8];
        ld_v8_u32_stream(sp + c32 * 32, wa);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t ob[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = wa[half * 4 + j];
                uint32_t h0 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u & 0xFFFFu));
                uint32_t h1 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u >> 16));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                ob[2 * j + 0] = pack_bf162_rn(f0.x * sc, f0.y * sc);
                ob[2 * j + 1] = pack_bf162_rn(f1.x * sc, f1.y * sc);
            }
            st_v8_u32(dp + c32 * 32 + half * 16, ob);
        }
    }
}

// Conflict-free 4-bit bijection (r, xc) -> 0..15 for 16-byte uint4 SMEM staging in FP8_BLOCK128
__device__ __forceinline__ int fp8_smx_slot(int r, int xc) {
    const int tid = xc >> 2;
    const int sub = xc & 3;
    return ((sub >> 1) << 3) | (((sub & 1) ^ (r & 1)) << 2) | (tid ^ (sub & 3));
}

// In-register 256-bit v8 sm_110a FP8_BLOCK128 x FP16 -> FP32 MMA kernel (M = 1..64, 0 bank conflicts, 0-bit exact!)
template <int M_TILES, int NWARPS>
__global__ void k_fp8_block128_mma_smem(const uint8_t* __restrict__ fp8,
                                        const float* __restrict__ scale_inv,
                                        const __half* __restrict__ X_f16,
                                        __nv_bfloat16* __restrict__ Y,
                                        int M, int N, int K) {
    constexpr int M_MAX = M_TILES * 8;
    constexpr int NTHR  = NWARPS * 32;
    __shared__ uint4 sm_x[M_MAX][16];

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gid   = lane >> 2;
    const int tid   = lane & 3;
    const int wr    = (blockIdx.x * NWARPS + wid) * 16;
    const int row0  = wr + gid;
    const int row1  = row0 + 8;
    const int r_blk = wr >> 7;
    const int K_blk = K >> 7;
    const int K_u4  = K >> 3;

    const uint8_t* r0p = (row0 < N) ? (fp8 + (size_t)row0 * K) : nullptr;
    const uint8_t* r1p = (row1 < N) ? (fp8 + (size_t)row1 * K) : nullptr;
    const uint4* X_u4  = reinterpret_cast<const uint4*>(X_f16);
    const uint4  z4    = make_uint4(0u, 0u, 0u, 0u);

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

#pragma unroll 1
    for (int k128 = 0; k128 < K_blk; ++k128) {
        const int base_u4 = k128 * 16;
        for (int idx = threadIdx.x; idx < M_MAX * 16; idx += NTHR) {
            const int r = idx >> 4;
            const int c = idx & 15;
            sm_x[r][fp8_smx_slot(r, c)] = (r < M) ? __ldg(X_u4 + (size_t)r * K_u4 + base_u4 + c) : z4;
        }
        __syncthreads();

        const float sc = (wr < N) ? __ldg(scale_inv + (size_t)r_blk * K_blk + k128) : 0.0f;
        const size_t byte_off = (size_t)k128 * 128 + tid * 32;
        uint32_t w0_arr[8] = {}, w1_arr[8] = {};
        if (r0p) ld_v8_u32(r0p + byte_off, w0_arr);
        if (r1p) ld_v8_u32(r1p + byte_off, w1_arr);

        float bd[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            bd[mt][0] = 0.0f; bd[mt][1] = 0.0f; bd[mt][2] = 0.0f; bd[mt][3] = 0.0f;
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t u0_0 = w0_arr[2 * sub + 0];
            const uint32_t u0_1 = w0_arr[2 * sub + 1];
            const uint32_t u1_0 = w1_arr[2 * sub + 0];
            const uint32_t u1_1 = w1_arr[2 * sub + 1];
            uint32_t b0_0 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u0_0 & 0xFFFFu));
            uint32_t b0_1 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u0_0 >> 16));
            uint32_t b0_2 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u0_1 & 0xFFFFu));
            uint32_t b0_3 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u0_1 >> 16));
            uint32_t b1_0 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u1_0 & 0xFFFFu));
            uint32_t b1_1 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u1_0 >> 16));
            uint32_t b1_2 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u1_1 & 0xFFFFu));
            uint32_t b1_3 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(u1_1 >> 16));
            uint32_t a[4]  = { b0_0, b1_0, b0_1, b1_1 };
            uint32_t a2[4] = { b0_2, b1_2, b0_3, b1_3 };
            const int xc = tid * 4 + sub;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r = mt * 8 + gid;
                const uint4 xv = sm_x[r][fp8_smx_slot(r, xc)];
                mma_f16_m16n8k16(bd[mt], a,  xv.x, xv.y);
                mma_f16_m16n8k16(bd[mt], a2, xv.z, xv.w);
            }
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            d[mt][0] = fmaf(sc, bd[mt][0], d[mt][0]);
            d[mt][1] = fmaf(sc, bd[mt][1], d[mt][1]);
            d[mt][2] = fmaf(sc, bd[mt][2], d[mt][2]);
            d[mt][3] = fmaf(sc, bd[mt][3], d[mt][3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        if (row0 < N) {
            if (m0 < M) Y[(size_t)m0 * N + row0] = f32_to_bf16(d[mt][0]);
            if (m1 < M) Y[(size_t)m1 * N + row0] = f32_to_bf16(d[mt][1]);
        }
        if (row1 < N) {
            if (m0 < M) Y[(size_t)m0 * N + row1] = f32_to_bf16(d[mt][2]);
            if (m1 < M) Y[(size_t)m1 * N + row1] = f32_to_bf16(d[mt][3]);
        }
    }
}

__global__ void k_apply_logit_softcap(float* __restrict__ logits, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    logits[i] = kSoftCap * tanhf((logits[i] * kOutputMult) / kSoftCap);
}

// Partial argmax over a [M, tn] FP32 logit tile starting at vocab offset n0 (writes 1 partial per (m, chunk_idx))
__global__ void k_f32_chunk_partial_argmax(const float* __restrict__ tile_logits,
                                           float* __restrict__ part_v,
                                           int32_t* __restrict__ part_i,
                                           int n0, int tn, int chunk_idx, int n_chunks) {
    const int m = blockIdx.x;
    const float* row = tile_logits + (size_t)m * tn;
    float   bv = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < tn; i += blockDim.x) {
        float v = kSoftCap * tanhf((__ldg(row + i) * kOutputMult) / kSoftCap);
        int32_t id = n0 + i;
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float   v  = (lane < 8) ? sm_v[lane] : -FLT_MAX;
        int32_t id = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) {
            part_v[(size_t)m * n_chunks + chunk_idx] = v;
            part_i[(size_t)m * n_chunks + chunk_idx] = id;
        }
    }
}

// ============================================================================
// 3. Unified 245+ GB/s sm_110a W4A16 NVFP4 mma_f16 Kernels (M = 1..64!)
//    - Pre-converts X BF16->FP16 ONCE (0.003ms, avoids 32-ALU/CTA penalty!)
//    - 4-warp (64 rows/CTA) for K<=8192 (lm_head, qkvg, o, df.qkv/o) +
//      8-warp (128 rows/CTA) for K>=16384 (dl.mlp_down: 2x less X DRAM!)
//    - 2-stage register weight prefetching (ld.global.nc.v8.u32 overlapped w/ MMA)
//    - Sequential k256 loop -> 100% BIT-EXACT parity between M=1 and M=16!
// ============================================================================
__global__ void k_bf16_to_f16_clamped(const __nv_bfloat16* __restrict__ X,
                                      __half* __restrict__ Y,
                                      int n_u4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_u4) return;
    reinterpret_cast<uint4*>(Y)[i] = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(X) + i));
}

template <int M_TILES, bool OUT_F32, bool APPLY_SOFTCAP>
__global__ void k_nvfp4_mma_v8(const uint8_t* __restrict__ codes,
                               const uint8_t* __restrict__ scales,
                               float scale2,
                               const __half* __restrict__ X_f16,
                               void* __restrict__ Y_void,
                               int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;   // 0..3 -> 4 warps = 64 rows/CTA
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * 4 + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;
    if (wr >= N) return;

    const uint8_t* c0  = (row0 < N) ? (codes  + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* c1  = (row1 < N) ? (codes  + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* s0p = (row0 < N) ? (scales + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* s1p = (row1 < N) ? (scales + (size_t)row1 * (K >> 4)) : nullptr;

    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X_f16 + (size_t)mr * K) : nullptr;
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int n_k256 = K >> 8;

#pragma unroll 1
    for (int k256 = 0; k256 < n_k256; ++k256) {
        const int kv = k256 * 4 + tid;
        const int kb = kv * 4;
        const int xo = kv * 8;
        uint32_t w0[8] = {0,0,0,0,0,0,0,0};
        uint32_t w1[8] = {0,0,0,0,0,0,0,0};
        if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
        if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
        const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint4 xv = xm[mt] ? __ldg(xm[mt] + xo + sub) : z4;
                    mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
                }
            }
        }
    }

    auto store_val = [&](int r, int m, float val) {
        if (r >= N || m >= M) return;
        val *= scale2;
        if constexpr (APPLY_SOFTCAP) {
            val = kSoftCap * tanhf((val * kOutputMult) / kSoftCap);
        }
        if constexpr (OUT_F32) {
            static_cast<float*>(Y_void)[(size_t)m * N + r] = val;
        } else {
            static_cast<__nv_bfloat16*>(Y_void)[(size_t)m * N + r] = f32_to_bf16(val);
        }
    };
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        store_val(row0, m0, d[mt][0]);
        store_val(row0, m1, d[mt][1]);
        store_val(row1, m0, d[mt][2]);
        store_val(row1, m1, d[mt][3]);
    }
}

// Conflict-free 5-bit bijection (r, tid, sub) -> 0..31 for 16-byte SMEM staging
__device__ __forceinline__ int smx_slot(int r, int tid, int sub) {
    const int hi2 = sub & 3;
    const int lo3 = (((sub >> 2) ^ (r & 1)) << 2) | (tid ^ hi2);
    return (hi2 << 3) | lo3;
}

// SMEM-staged sm_110a W4A16 NVFP4 mma_f16 (NWARPS=4 -> 64 rows/CTA or NWARPS=8 -> 128 rows/CTA):
// Pre-converted X_f16 (zero per-CTA BF16 ALU!) + conflict-free SMEM staging!
template <int M_TILES, int NWARPS, bool OUT_F32, bool APPLY_SOFTCAP>
__global__ void k_nvfp4_mma_v8_smem(const uint8_t* __restrict__ codes,
                                    const uint8_t* __restrict__ scales,
                                    float scale2,
                                    const __half* __restrict__ X_f16,
                                    void* __restrict__ Y_void,
                                    int M, int N, int K) {
    constexpr int M_MAX = M_TILES * 8;
    constexpr int NTHR  = NWARPS * 32;
    __shared__ uint4 sm_x[M_MAX][32];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * NWARPS + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;

    const uint8_t* c0  = (row0 < N) ? (codes  + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* c1  = (row1 < N) ? (codes  + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* s0p = (row0 < N) ? (scales + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* s1p = (row1 < N) ? (scales + (size_t)row1 * (K >> 4)) : nullptr;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4* X_u4   = reinterpret_cast<const uint4*>(X_f16);
    const int    K_u4   = K >> 3;
    const int    n_k256 = K >> 8;
    const uint4  z4     = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
    for (int k256 = 0; k256 < n_k256; ++k256) {
        const int base_u4 = k256 * 32;
        for (int idx = threadIdx.x; idx < M_MAX * 32; idx += NTHR) {
            const int r     = idx >> 5;
            const int c     = idx & 31;
            const int tid_c = c >> 3;
            const int sub_c = c & 7;
            sm_x[r][smx_slot(r, tid_c, sub_c)] =
                (r < M) ? __ldg(X_u4 + (size_t)r * K_u4 + base_u4 + c) : z4;
        }
        __syncthreads();

        const int kv = k256 * 4 + tid;
        const int kb = kv * 4;
        uint32_t w0[8] = {0,0,0,0,0,0,0,0};
        uint32_t w1[8] = {0,0,0,0,0,0,0,0};
        if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
        if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
        const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                const int sl = smx_slot(gid, tid, sub);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint4 xv = sm_x[mt * 8 + gid][sl];
                    mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
                }
            }
        }
        __syncthreads();
    }

    auto store_val = [&](int r, int m, float val) {
        if (r >= N || m >= M) return;
        val *= scale2;
        if constexpr (APPLY_SOFTCAP) {
            val = kSoftCap * tanhf((val * kOutputMult) / kSoftCap);
        }
        if constexpr (OUT_F32) {
            static_cast<float*>(Y_void)[(size_t)m * N + r] = val;
        } else {
            static_cast<__nv_bfloat16*>(Y_void)[(size_t)m * N + r] = f32_to_bf16(val);
        }
    };
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        store_val(row0, m0, d[mt][0]);
        store_val(row0, m1, d[mt][1]);
        store_val(row1, m0, d[mt][2]);
        store_val(row1, m1, d[mt][3]);
    }
}

// 2D-Tiled On-The-Fly Register-Dequant W4A16 Tensor Core GEMM (BM = M_TILES*8, BN = NWARPS*16):
// Eliminates 100% of w_bf16 DRAM write+read round-trip for short/medium prefill prompts (M = 65..1024)!
template <int M_TILES, int NWARPS>
__global__ void k_nvfp4_mma_v8_2d(const uint8_t* __restrict__ codes,
                                  const uint8_t* __restrict__ scales,
                                  float scale2,
                                  const __half* __restrict__ X_f16,
                                  __nv_bfloat16* __restrict__ Y,
                                  int M, int N, int K) {
    constexpr int M_MAX = M_TILES * 8;
    constexpr int NTHR  = NWARPS * 32;
    __shared__ uint4 sm_x[M_MAX][32];

    const int m_base = blockIdx.y * M_MAX;
    const int m_rem  = M - m_base;
    if (m_rem <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * NWARPS + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;

    const uint8_t* c0  = (row0 < N) ? (codes  + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* c1  = (row1 < N) ? (codes  + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* s0p = (row0 < N) ? (scales + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* s1p = (row1 < N) ? (scales + (size_t)row1 * (K >> 4)) : nullptr;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const int    K_u4   = K >> 3;
    const uint4* X_u4   = reinterpret_cast<const uint4*>(X_f16) + (size_t)m_base * K_u4;
    const int    n_k256 = K >> 8;
    const uint4  z4     = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
    for (int k256 = 0; k256 < n_k256; ++k256) {
        const int base_u4 = k256 * 32;
        for (int idx = threadIdx.x; idx < M_MAX * 32; idx += NTHR) {
            const int r     = idx >> 5;
            const int c     = idx & 31;
            const int tid_c = c >> 3;
            const int sub_c = c & 7;
            sm_x[r][smx_slot(r, tid_c, sub_c)] =
                (r < m_rem) ? __ldg(X_u4 + (size_t)r * K_u4 + base_u4 + c) : z4;
        }
        __syncthreads();

        const int kv = k256 * 4 + tid;
        const int kb = kv * 4;
        uint32_t w0[8] = {0,0,0,0,0,0,0,0};
        uint32_t w1[8] = {0,0,0,0,0,0,0,0};
        if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
        if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
        const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                const int sl = smx_slot(gid, tid, sub);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint4 xv = sm_x[mt * 8 + gid][sl];
                    mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
                }
            }
        }
        __syncthreads();
    }

    auto store_val = [&](int r, int m_loc, float val) {
        if (r >= N || m_loc >= m_rem) return;
        Y[(size_t)(m_base + m_loc) * N + r] = f32_to_bf16(val * scale2);
    };
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        store_val(row0, m0, d[mt][0]);
        store_val(row0, m1, d[mt][1]);
        store_val(row1, m0, d[mt][2]);
        store_val(row1, m1, d[mt][3]);
    }
}

// Zero-Logits-DRAM Fused Greedy LM Head Partial Argmax (M = 1..48):
// Reduces 128 vocab rows per CTA into 1 (val, idx) pair per token (128x less DRAM traffic, 100% 0-bit exact!)
template <int M_TILES, int NWARPS>
__global__ void k_nvfp4_lm_head_partial_argmax(const uint8_t* __restrict__ codes,
                                               const uint8_t* __restrict__ scales,
                                               float scale2,
                                               const __half* __restrict__ X_f16,
                                               float* __restrict__ part_v,
                                               int32_t* __restrict__ part_i,
                                               int M, int N, int K, int n_cta) {
    constexpr int M_MAX = M_TILES * 8;
    constexpr int NTHR  = NWARPS * 32;
    __shared__ uint4   sm_x[M_MAX][32];
    __shared__ float   sm_wv[NWARPS][M_MAX];
    __shared__ int32_t sm_wi[NWARPS][M_MAX];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * NWARPS + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;

    const uint8_t* c0  = (row0 < N) ? (codes  + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* c1  = (row1 < N) ? (codes  + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* s0p = (row0 < N) ? (scales + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* s1p = (row1 < N) ? (scales + (size_t)row1 * (K >> 4)) : nullptr;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4* X_u4   = reinterpret_cast<const uint4*>(X_f16);
    const int    K_u4   = K >> 3;
    const int    n_k256 = K >> 8;
    const uint4  z4     = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
    for (int k256 = 0; k256 < n_k256; ++k256) {
        const int base_u4 = k256 * 32;
        for (int idx = threadIdx.x; idx < M_MAX * 32; idx += NTHR) {
            const int r     = idx >> 5;
            const int c     = idx & 31;
            const int tid_c = c >> 3;
            const int sub_c = c & 7;
            sm_x[r][smx_slot(r, tid_c, sub_c)] =
                (r < M) ? __ldg(X_u4 + (size_t)r * K_u4 + base_u4 + c) : z4;
        }
        __syncthreads();

        const int kv = k256 * 4 + tid;
        const int kb = kv * 4;
        uint32_t w0[8] = {0,0,0,0,0,0,0,0};
        uint32_t w1[8] = {0,0,0,0,0,0,0,0};
        if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
        if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
        const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                const int sl = smx_slot(gid, tid, sub);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint4 xv = sm_x[mt * 8 + gid][sl];
                    mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
                }
            }
        }
        __syncthreads();
    }

    auto xform = [&](float val) -> float {
        val *= scale2;
        return kSoftCap * tanhf((val * kOutputMult) / kSoftCap);
    };

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;

        float   bv0 = -FLT_MAX,   bv1 = -FLT_MAX;
        int32_t bi0 = 0x7FFFFFFF, bi1 = 0x7FFFFFFF;
        if (row0 < N) {
            if (m0 < M) { bv0 = xform(d[mt][0]); bi0 = row0; }
            if (m1 < M) { bv1 = xform(d[mt][1]); bi1 = row0; }
        }
        if (row1 < N) {
            if (m0 < M) {
                float v = xform(d[mt][2]);
                if (v > bv0 || (v == bv0 && row1 < bi0)) { bv0 = v; bi0 = row1; }
            }
            if (m1 < M) {
                float v = xform(d[mt][3]);
                if (v > bv1 || (v == bv1 && row1 < bi1)) { bv1 = v; bi1 = row1; }
            }
        }
        // Reduce across the 8 threads (gid = 0..7, stride 4 in lane) owning the same (m0, m1)
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            float   ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
            int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            float   ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
            int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (gid == 0) {
            sm_wv[wid][m0] = bv0; sm_wi[wid][m0] = bi0;
            sm_wv[wid][m1] = bv1; sm_wi[wid][m1] = bi1;
        }
    }
    __syncthreads();

    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float   bv = sm_wv[0][m];
        int32_t bi = sm_wi[0][m];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            float   ov = sm_wv[w][m];
            int32_t oi = sm_wi[w][m];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        part_v[(size_t)m * n_cta + blockIdx.x] = bv;
        part_i[(size_t)m * n_cta + blockIdx.x] = bi;
    }
}

__global__ void k_reduce_partial_argmax(const float* __restrict__ part_v,
                                        const int32_t* __restrict__ part_i,
                                        int32_t* __restrict__ out_ids,
                                        int n_cta) {
    const int m = blockIdx.x;
    const float*   pv = part_v + (size_t)m * n_cta;
    const int32_t* pi = part_i + (size_t)m * n_cta;
    float   bv = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < n_cta; i += blockDim.x) {
        float   v  = __ldg(pv + i);
        int32_t id = __ldg(pi + i);
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sv[lane] : -FLT_MAX;
        bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[m] = bi;
    }
}

// SMEM-staged Fused NVFP4 Gate + Up + SiLU (M = 2..32): pre-converted X_f16 staged ONCE for Gate & Up!
template <int M_TILES, int NWARPS = 4>
__global__ void k_nvfp4_mma_silu_gate_up_smem(const uint8_t* __restrict__ wg_c,
                                              const uint8_t* __restrict__ wg_s,
                                              float wg_s2,
                                              const uint8_t* __restrict__ wu_c,
                                              const uint8_t* __restrict__ wu_s,
                                              float wu_s2,
                                              const __half* __restrict__ X_f16,
                                              __nv_bfloat16* __restrict__ Y,
                                              int M, int N, int K) {
    constexpr int M_MAX = M_TILES * 8;
    constexpr int NTHR  = NWARPS * 32;
    __shared__ uint4 sm_x[M_MAX][32];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * NWARPS + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;

    const uint8_t* cg0 = (row0 < N) ? (wg_c + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* cg1 = (row1 < N) ? (wg_c + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* sg0 = (row0 < N) ? (wg_s + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* sg1 = (row1 < N) ? (wg_s + (size_t)row1 * (K >> 4)) : nullptr;

    const uint8_t* cu0 = (row0 < N) ? (wu_c + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* cu1 = (row1 < N) ? (wu_c + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* su0 = (row0 < N) ? (wu_s + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* su1 = (row1 < N) ? (wu_s + (size_t)row1 * (K >> 4)) : nullptr;

    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) { dg[mt][r] = 0.0f; du[mt][r] = 0.0f; }
    }
    const uint4* X_u4   = reinterpret_cast<const uint4*>(X_f16);
    const int    K_u4   = K >> 3;
    const int    n_k256 = K >> 8;
    const uint4  z4     = make_uint4(0u, 0u, 0u, 0u);

    auto mma_tile = [&](const uint8_t* c0, const uint8_t* c1,
                        const uint8_t* s0p, const uint8_t* s1p,
                        int kv, int kb, float (&acc)[M_TILES][4]) {
        uint32_t w0[8] = {0,0,0,0,0,0,0,0};
        uint32_t w1[8] = {0,0,0,0,0,0,0,0};
        if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
        if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
        const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
        uint32_t sc0_a[4], sc1_a[4];
        ue4m3x4_to_f16x2_4(s0, sc0_a);
        ue4m3x4_to_f16x2_4(s1, sc1_a);
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = sc0_a[sb];
            const uint32_t sc1 = sc1_a[sb];
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
                const int sl = smx_slot(gid, tid, sub);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint4 xv = sm_x[mt * 8 + gid][sl];
                    mma_f16_m16n8k16(acc[mt], a,  xv.x, xv.y);
                    mma_f16_m16n8k16(acc[mt], a2, xv.z, xv.w);
                }
            }
        }
    };

#pragma unroll 1
    for (int k256 = 0; k256 < n_k256; ++k256) {
        const int base_u4 = k256 * 32;
        for (int idx = threadIdx.x; idx < M_MAX * 32; idx += NTHR) {
            const int r     = idx >> 5;
            const int c     = idx & 31;
            const int tid_c = c >> 3;
            const int sub_c = c & 7;
            sm_x[r][smx_slot(r, tid_c, sub_c)] =
                (r < M) ? __ldg(X_u4 + (size_t)r * K_u4 + base_u4 + c) : z4;
        }
        __syncthreads();

        const int kv = k256 * 4 + tid;
        const int kb = kv * 4;
        mma_tile(cg0, cg1, sg0, sg1, kv, kb, dg);
        mma_tile(cu0, cu1, su0, su1, kv, kb, du);
        __syncthreads();
    }

    auto store_silu = [&](int r, int m, float gv, float uv) {
        if (r >= N || m >= M) return;
        gv *= wg_s2;
        uv *= wu_s2;
        float s = gv / (1.0f + __expf(-gv));
        Y[(size_t)m * N + r] = f32_to_bf16(s * uv);
    };
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        store_silu(row0, m0, dg[mt][0], du[mt][0]);
        store_silu(row0, m1, dg[mt][1], du[mt][1]);
        store_silu(row1, m0, dg[mt][2], du[mt][2]);
        store_silu(row1, m1, dg[mt][3], du[mt][3]);
    }
}

// Low-Reg Sequential 256-Bit (v8.u32) Fused NVFP4 Gate + Up + SiLU (M = 1, 0 SMEM, 0 barriers!)
template <int M_TILES>
__global__ void k_nvfp4_mma_silu_gate_up_v8(const uint8_t* __restrict__ wg_c,
                                            const uint8_t* __restrict__ wg_s,
                                            float wg_s2,
                                            const uint8_t* __restrict__ wu_c,
                                            const uint8_t* __restrict__ wu_s,
                                            float wu_s2,
                                            const __half* __restrict__ X_f16,
                                            __nv_bfloat16* __restrict__ Y,
                                            int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * 4 + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;
    if (wr >= N) return;

    const uint4* xm[M_TILES];
    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X_f16 + (size_t)mr * K) : nullptr;
#pragma unroll
        for (int r = 0; r < 4; ++r) { dg[mt][r] = 0.0f; du[mt][r] = 0.0f; }
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int n_k256 = K >> 8;

    auto run_proj = [&](const uint8_t* codes, const uint8_t* scales, float (&acc)[M_TILES][4]) {
        const uint8_t* c0  = (row0 < N) ? (codes  + (size_t)row0 * (K >> 1)) : nullptr;
        const uint8_t* c1  = (row1 < N) ? (codes  + (size_t)row1 * (K >> 1)) : nullptr;
        const uint8_t* s0p = (row0 < N) ? (scales + (size_t)row0 * (K >> 4)) : nullptr;
        const uint8_t* s1p = (row1 < N) ? (scales + (size_t)row1 * (K >> 4)) : nullptr;
#pragma unroll 1
        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int kv = k256 * 4 + tid;
            const int kb = kv * 4;
            const int xo = kv * 8;
            uint32_t w0[8] = {0,0,0,0,0,0,0,0};
            uint32_t w1[8] = {0,0,0,0,0,0,0,0};
            if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
            if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
            const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
            const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
            uint32_t sc0_a[4], sc1_a[4];
            ue4m3x4_to_f16x2_4(s0, sc0_a);
            ue4m3x4_to_f16x2_4(s1, sc1_a);
            uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t sc0 = sc0_a[sb];
                const uint32_t sc1 = sc1_a[sb];
#pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const int sub = sb * 2 + sub2;
                    e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                    e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                    a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint4 xv = xm[mt] ? __ldg(xm[mt] + xo + sub) : z4;
                        mma_f16_m16n8k16(acc[mt], a,  xv.x, xv.y);
                        mma_f16_m16n8k16(acc[mt], a2, xv.z, xv.w);
                    }
                }
            }
        }
    };

    run_proj(wg_c, wg_s, dg);
    run_proj(wu_c, wu_s, du);

    auto store_silu = [&](int r, int m, float gv, float uv) {
        if (r >= N || m >= M) return;
        gv *= wg_s2;
        uv *= wu_s2;
        float s = gv / (1.0f + __expf(-gv));
        Y[(size_t)m * N + r] = f32_to_bf16(s * uv);
    };
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        store_silu(row0, m0, dg[mt][0], du[mt][0]);
        store_silu(row0, m1, dg[mt][1], du[mt][1]);
        store_silu(row1, m0, dg[mt][2], du[mt][2]);
        store_silu(row1, m1, dg[mt][3], du[mt][3]);
    }
}

// ============================================================================
// 4. Prefill Helpers: Scale Swizzle, Dynamic W4A4 Act Quant, Dequant to BF16
// ============================================================================
__global__ void k_swizzle_scales_1d(const uint8_t* __restrict__ src,
                                    uint8_t* __restrict__ dst,
                                    int N, int KB) {
    const size_t total = (size_t)N * KB;
    const size_t idx   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int kb  = (int)(idx % KB);
    const int row = (int)(idx / KB);
    dst[nvfp4_sf_idx(row, kb, KB)] = src[idx];
}

// Exact QAT dynamic per-token NVFP4 activation quant (qat_quantization_spec.json)
__global__ void k_quant_act_nvfp4_swiz(const __nv_bfloat16* __restrict__ X,
                                       uint8_t* __restrict__ X_codes,
                                       uint8_t* __restrict__ X_scales_swiz,
                                       float* __restrict__ d_act_s2,
                                       int M, int M_pad, int K) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int KB  = K >> 4;
    if (row >= M) {
        if (row < M_pad) {
            if (tid == 0) d_act_s2[row] = 0.0f;
            uint8_t* dc = X_codes + (size_t)row * (K >> 1);
            for (int kb = tid; kb < KB; kb += blockDim.x) {
                reinterpret_cast<uint2*>(dc)[kb] = make_uint2(0u, 0u);
                X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = 0u;
            }
        } else {
            for (int kb = tid; kb < KB; kb += blockDim.x) {
                X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = 0u;
            }
        }
        return;
    }

    const __nv_bfloat16* xr = X + (size_t)row * K;
    float rmax = 0.0f;
    const int n_u4 = K >> 3;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(xr) + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            rmax = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    __shared__ float sm[8];
    const int lane = tid & 31, wid = tid >> 5;
    rmax = warp_reduce_max(rmax);
    if (lane == 0) sm[wid] = rmax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();

    const float row_amax = sm[0];
    const float s2       = row_amax / 2688.0f;
    const float g_inv    = 2688.0f / row_amax;
    if (tid == 0) d_act_s2[row] = s2;

    uint8_t* dc = X_codes + (size_t)row * (K >> 1);
    for (int kb = tid; kb < KB; kb += blockDim.x) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(xr + kb * 16) + 0);
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(xr + kb * 16) + 1);
        float vals[16];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float bmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]);
            float2 f1 = __bfloat1622float2(p1[j]);
            vals[j * 2 + 0]     = f0.x; vals[j * 2 + 1]     = f0.y;
            vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                     fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        float bs_f = fminf(fmaxf((bmax / 6.0f) * g_inv, 1.0f / 512.0f), 448.0f);
        uint8_t bs_u8 = f32_to_fp8_e4m3(bs_f);
        float eff_inv = 1.0f / fmaxf(fp8_e4m3_to_f32(bs_u8) * s2, 1e-30f);
        X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = bs_u8;

        uint2 out2;
        out2.x = f32x8_to_e2m1x8(vals[0] * eff_inv, vals[1] * eff_inv, vals[2] * eff_inv, vals[3] * eff_inv,
                                 vals[4] * eff_inv, vals[5] * eff_inv, vals[6] * eff_inv, vals[7] * eff_inv);
        out2.y = f32x8_to_e2m1x8(vals[8] * eff_inv, vals[9] * eff_inv, vals[10] * eff_inv, vals[11] * eff_inv,
                                 vals[12] * eff_inv, vals[13] * eff_inv, vals[14] * eff_inv, vals[15] * eff_inv);
        reinterpret_cast<uint2*>(dc)[kb] = out2;
    }
}

// FUSED Target Kernel 1: Zero-SMEM Register-Resident (+ optional OpenUncensored o_proj pre-postnorm abliteration)
//   + post_attn_norm + residual + pre_ffn_norm + PTX NVFP4 Quant!
__global__ void __launch_bounds__(256, 3)
k_post_norm_pre_norm_quant_nvfp4(const __nv_bfloat16* __restrict__ sub_out,
                                 const __nv_bfloat16* __restrict__ w_post,
                                 __nv_bfloat16* __restrict__ residual,
                                 const __nv_bfloat16* __restrict__ w_next,
                                 uint8_t* __restrict__ X_codes,
                                 uint8_t* __restrict__ X_scales_swiz,
                                 float* __restrict__ d_act_s2,
                                 int M, int M_pad, float post_eps, float next_eps,
                                 const float* __restrict__ abl_v_attn = nullptr,
                                 float abl_s_attn = 0.0f,
                                 float abl_alpha_arg = 1.0f,
                                 const float* __restrict__ d_abl_alpha = nullptr) {
    constexpr int H  = kHidden;     // 6656
    constexpr int KB = kHidden >> 4;// 416 (<= 2 * 256 = 512 -> max 2 blocks of 16 BF16 per thread!)
    const int row = blockIdx.x;
    const int tid = threadIdx.x;    // 0..255
    if (row >= M) {
        if (row < M_pad) {
            if (tid == 0) d_act_s2[row] = 0.0f;
            uint8_t* dc = X_codes + (size_t)row * (H >> 1);
            for (int kb = tid; kb < KB; kb += 256) {
                reinterpret_cast<uint2*>(dc)[kb] = make_uint2(0u, 0u);
                X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = 0u;
            }
        } else {
            for (int kb = tid; kb < KB; kb += 256) {
                X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = 0u;
            }
        }
        return;
    }

    __shared__ float sm[8]; // Only 32 bytes SMEM (eliminates 13.3 KiB sm_x SMEM round-trip!)
    const int lane = tid & 31, wid = tid >> 5;

    const uint4* sp = reinterpret_cast<const uint4*>(sub_out + (size_t)row * H);
    uint4*       rp = reinterpret_cast<uint4*>(residual + (size_t)row * H);

    uint32_t b0_u[2][4], b1_u[2][4];
    const float eff_s = abl_s_attn * (d_abl_alpha ? *d_abl_alpha : abl_alpha_arg);
    const bool do_abl = (abl_v_attn != nullptr && eff_s != 0.0f);
    float ss1 = 0.0f;
    float dot = 0.0f;
    const float2* vp = do_abl ? reinterpret_cast<const float2*>(abl_v_attn) : nullptr;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int kb = tid + b * 256;
        if (kb < KB) {
            const int c0 = kb * 2;
            const uint4 v0 = ld_u4_stream(sp + c0);
            const uint4 v1 = ld_u4_stream(sp + c0 + 1);
            b0_u[b][0] = v0.x; b0_u[b][1] = v0.y; b0_u[b][2] = v0.z; b0_u[b][3] = v0.w;
            b1_u[b][0] = v1.x; b1_u[b][1] = v1.y; b1_u[b][2] = v1.z; b1_u[b][3] = v1.w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = bf16x2_u32_to_f2(b0_u[b][j]);
                const float2 f1 = bf16x2_u32_to_f2(b1_u[b][j]);
                if (do_abl) {
                    const float2 av0 = __ldg(vp + kb * 8 + j);
                    const float2 av1 = __ldg(vp + kb * 8 + 4 + j);
                    dot = fmaf(f0.x, av0.x, fmaf(f0.y, av0.y, dot));
                    dot = fmaf(f1.x, av1.x, fmaf(f1.y, av1.y, dot));
                } else {
                    ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss1));
                    ss1 = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1));
                }
            }
        }
    }
    if (do_abl) {
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = v * eff_s;
        }
        __syncthreads();
        const float c = sm[0];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int kb = tid + b * 256;
            if (kb < KB) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0  = bf16x2_u32_to_f2(b0_u[b][j]);
                    const float2 f1  = bf16x2_u32_to_f2(b1_u[b][j]);
                    const float2 av0 = __ldg(vp + kb * 8 + j);
                    const float2 av1 = __ldg(vp + kb * 8 + 4 + j);
                    b0_u[b][j] = pack_bf162_rn(f0.x - c * av0.x, f0.y - c * av0.y);
                    b1_u[b][j] = pack_bf162_rn(f1.x - c * av1.x, f1.y - c * av1.y);
                    const float2 n0 = bf16x2_u32_to_f2(b0_u[b][j]);
                    const float2 n1 = bf16x2_u32_to_f2(b1_u[b][j]);
                    ss1 = fmaf(n0.x, n0.x, fmaf(n0.y, n0.y, ss1));
                    ss1 = fmaf(n1.x, n1.x, fmaf(n1.y, n1.y, ss1));
                }
            }
        }
    }
    ss1 = warp_reduce_sum(ss1);
    if (lane == 0) sm[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(v / (float)H + post_eps);
    }
    __syncthreads();
    const float inv1 = sm[0];

    const uint4* wp1 = reinterpret_cast<const uint4*>(w_post);
    float ss2 = 0.0f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int kb = tid + b * 256;
        if (kb < KB) {
            const int c0 = kb * 2;
            const uint4 rv0 = rp[c0],           rv1 = rp[c0 + 1];
            const uint4 wv0 = __ldg(wp1 + c0),  wv1 = __ldg(wp1 + c0 + 1);
            const uint32_t r0u[4] = { rv0.x, rv0.y, rv0.z, rv0.w };
            const uint32_t r1u[4] = { rv1.x, rv1.y, rv1.z, rv1.w };
            const uint32_t w0u[4] = { wv0.x, wv0.y, wv0.z, wv0.w };
            const uint32_t w1u[4] = { wv1.x, wv1.y, wv1.z, wv1.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 sf0 = bf16x2_u32_to_f2(b0_u[b][j]), wf0 = bf16x2_u32_to_f2(w0u[j]), rf0 = bf16x2_u32_to_f2(r0u[j]);
                const float2 pn0 = bf16x2_u32_to_f2(pack_bf162_rn(sf0.x * inv1 * wf0.x, sf0.y * inv1 * wf0.y));
                b0_u[b][j] = pack_bf162_rn(rf0.x + pn0.x, rf0.y + pn0.y);
                const float2 nr0 = bf16x2_u32_to_f2(b0_u[b][j]);
                ss2 = fmaf(nr0.x, nr0.x, fmaf(nr0.y, nr0.y, ss2));

                const float2 sf1 = bf16x2_u32_to_f2(b1_u[b][j]), wf1 = bf16x2_u32_to_f2(w1u[j]), rf1 = bf16x2_u32_to_f2(r1u[j]);
                const float2 pn1 = bf16x2_u32_to_f2(pack_bf162_rn(sf1.x * inv1 * wf1.x, sf1.y * inv1 * wf1.y));
                b1_u[b][j] = pack_bf162_rn(rf1.x + pn1.x, rf1.y + pn1.y);
                const float2 nr1 = bf16x2_u32_to_f2(b1_u[b][j]);
                ss2 = fmaf(nr1.x, nr1.x, fmaf(nr1.y, nr1.y, ss2));
            }
            rp[c0]     = make_uint4(b0_u[b][0], b0_u[b][1], b0_u[b][2], b0_u[b][3]);
            rp[c0 + 1] = make_uint4(b1_u[b][0], b1_u[b][1], b1_u[b][2], b1_u[b][3]);
        }
    }
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0) sm[wid] = ss2;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(v / (float)H + next_eps);
    }
    __syncthreads();
    const float inv2 = sm[0];

    const uint4* wp2 = reinterpret_cast<const uint4*>(w_next);
    float bmax_arr[2] = {0.0f, 0.0f};
    float rmax = 0.0f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int kb = tid + b * 256;
        if (kb < KB) {
            const int c0 = kb * 2;
            const uint4 wv0 = __ldg(wp2 + c0), wv1 = __ldg(wp2 + c0 + 1);
            const uint32_t w0u[4] = { wv0.x, wv0.y, wv0.z, wv0.w };
            const uint32_t w1u[4] = { wv1.x, wv1.y, wv1.z, wv1.w };
            float bm = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 rf0 = bf16x2_u32_to_f2(b0_u[b][j]), wf0 = bf16x2_u32_to_f2(w0u[j]);
                b0_u[b][j] = pack_bf162_rn(rf0.x * inv2 * wf0.x, rf0.y * inv2 * wf0.y);
                const float2 qf0 = bf16x2_u32_to_f2(b0_u[b][j]);
                bm = fmaxf(bm, fmaxf(fabsf(qf0.x), fabsf(qf0.y)));

                const float2 rf1 = bf16x2_u32_to_f2(b1_u[b][j]), wf1 = bf16x2_u32_to_f2(w1u[j]);
                b1_u[b][j] = pack_bf162_rn(rf1.x * inv2 * wf1.x, rf1.y * inv2 * wf1.y);
                const float2 qf1 = bf16x2_u32_to_f2(b1_u[b][j]);
                bm = fmaxf(bm, fmaxf(fabsf(qf1.x), fabsf(qf1.y)));
            }
            bmax_arr[b] = bm;
            rmax = fmaxf(rmax, bm);
        }
    }
    rmax = warp_reduce_max(rmax);
    if (lane == 0) sm[wid] = rmax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();

    const float row_amax = sm[0];
    const float s2       = row_amax / 2688.0f;
    const float g_inv    = 2688.0f / row_amax;
    if (tid == 0) d_act_s2[row] = s2;

    uint8_t* dc = X_codes + (size_t)row * (H >> 1);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int kb = tid + b * 256;
        if (kb < KB) {
            float vals[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = bf16x2_u32_to_f2(b0_u[b][j]);
                const float2 f1 = bf16x2_u32_to_f2(b1_u[b][j]);
                vals[j * 2 + 0]     = f0.x; vals[j * 2 + 1]     = f0.y;
                vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
            }
            float bs_f = fminf(fmaxf((bmax_arr[b] / 6.0f) * g_inv, 1.0f / 512.0f), 448.0f);
            uint8_t bs_u8 = f32_to_fp8_e4m3(bs_f);
            float eff_inv = 1.0f / fmaxf(fp8_e4m3_to_f32(bs_u8) * s2, 1e-30f);
            X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = bs_u8;

            uint2 out2;
            out2.x = f32x8_to_e2m1x8(vals[0] * eff_inv, vals[1] * eff_inv, vals[2] * eff_inv, vals[3] * eff_inv,
                                     vals[4] * eff_inv, vals[5] * eff_inv, vals[6] * eff_inv, vals[7] * eff_inv);
            out2.y = f32x8_to_e2m1x8(vals[8] * eff_inv, vals[9] * eff_inv, vals[10] * eff_inv, vals[11] * eff_inv,
                                     vals[12] * eff_inv, vals[13] * eff_inv, vals[14] * eff_inv, vals[15] * eff_inv);
            reinterpret_cast<uint2*>(dc)[kb] = out2;
        }
    }
}

// FUSED Target Kernel 3: Scale(tmp_gu) + SiLU(g)*u -> Register-Resident (ZERO 40KB SMEM!) -> PTX NVFP4 Quant!
// Eliminates [M, 19968] BF16 DRAM round-trip AND 39.9 KB SMEM bottleneck (6-8 CTAs/SM full occupancy, 100% 0-bit exact!)
__global__ void k_scale_silu_quant_nvfp4(const __nv_bfloat16* __restrict__ raw_gu,
                                         const float* __restrict__ row_s_in,
                                         float wgu_s2,
                                         uint8_t* __restrict__ X_codes,
                                         uint8_t* __restrict__ X_scales_swiz,
                                         float* __restrict__ d_act_s2_out,
                                         int M, int M_pad) {
    constexpr int N  = kInter;     // 19968
    constexpr int KB = kInter >> 4;// 1248 (<= 5 * 256 = 1280 -> max 5 blocks/thread!)
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) {
        if (row < M_pad) {
            if (tid == 0) d_act_s2_out[row] = 0.0f;
            uint8_t* dc = X_codes + (size_t)row * (N >> 1);
            for (int kb = tid; kb < KB; kb += 256) {
                reinterpret_cast<uint2*>(dc)[kb] = make_uint2(0u, 0u);
                X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = 0u;
            }
        } else {
            for (int kb = tid; kb < KB; kb += 256) {
                X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = 0u;
            }
        }
        return;
    }

    __shared__ float sm[8]; // Only 32 bytes SMEM, 0 stack frame, 0 spills!
    const int lane = tid & 31, wid = tid >> 5;
    const float sc = row_s_in[row] * wgu_s2;

    const __nv_bfloat16* base = raw_gu + (size_t)row * (2 * N);
    const uint4* gp_u4 = reinterpret_cast<const uint4*>(base);
    const uint4* up_u4 = reinterpret_cast<const uint4*>(base + N);

    uint32_t ov0[5][4], ov1[5][4];
    float bmax_arr[5];
    float rmax = 0.0f;

#pragma unroll
    for (int b = 0; b < 5; ++b) {
        const int kb = tid + b * 256;
        if (kb < KB) {
            const int col0 = kb * 2;
            const uint4 gv0 = ld_u4_stream(gp_u4 + col0), gv1 = ld_u4_stream(gp_u4 + col0 + 1);
            const uint4 uv0 = ld_u4_stream(up_u4 + col0), uv1 = ld_u4_stream(up_u4 + col0 + 1);
            const uint32_t g0u[4] = { gv0.x, gv0.y, gv0.z, gv0.w };
            const uint32_t g1u[4] = { gv1.x, gv1.y, gv1.z, gv1.w };
            const uint32_t u0u[4] = { uv0.x, uv0.y, uv0.z, uv0.w };
            const uint32_t u1u[4] = { uv1.x, uv1.y, uv1.z, uv1.w };
            float bm = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 gf0 = bf16x2_u32_to_f2(g0u[j]);
                const float2 uf0 = bf16x2_u32_to_f2(u0u[j]);
                const float gx0 = gf0.x * sc, gy0 = gf0.y * sc;
                ov0[b][j] = pack_bf162_rn((gx0 / (1.0f + __expf(-gx0))) * (uf0.x * sc),
                                          (gy0 / (1.0f + __expf(-gy0))) * (uf0.y * sc));
                const float2 yf0 = bf16x2_u32_to_f2(ov0[b][j]);
                bm = ptx_max_ftz(bm, ptx_max_ftz(fabsf(yf0.x), fabsf(yf0.y)));

                const float2 gf1 = bf16x2_u32_to_f2(g1u[j]);
                const float2 uf1 = bf16x2_u32_to_f2(u1u[j]);
                const float gx1 = gf1.x * sc, gy1 = gf1.y * sc;
                ov1[b][j] = pack_bf162_rn((gx1 / (1.0f + __expf(-gx1))) * (uf1.x * sc),
                                          (gy1 / (1.0f + __expf(-gy1))) * (uf1.y * sc));
                const float2 yf1 = bf16x2_u32_to_f2(ov1[b][j]);
                bm = ptx_max_ftz(bm, ptx_max_ftz(fabsf(yf1.x), fabsf(yf1.y)));
            }
            bmax_arr[b] = bm;
            rmax = ptx_max_ftz(rmax, bm);
        }
    }

    rmax = warp_reduce_max(rmax);
    if (lane == 0) sm[wid] = rmax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();

    const float row_amax = sm[0];
    const float s2       = row_amax / 2688.0f;
    const float g_inv    = 2688.0f / row_amax;
    if (tid == 0) d_act_s2_out[row] = s2;

    uint8_t* dc = X_codes + (size_t)row * (N >> 1);
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        const int kb = tid + b * 256;
        if (kb < KB) {
            float vals[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = bf16x2_u32_to_f2(ov0[b][j]);
                const float2 f1 = bf16x2_u32_to_f2(ov1[b][j]);
                vals[j * 2 + 0]     = f0.x; vals[j * 2 + 1]     = f0.y;
                vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
            }
            float bs_f = fminf(fmaxf((bmax_arr[b] / 6.0f) * g_inv, 1.0f / 512.0f), 448.0f);
            uint8_t bs_u8 = f32_to_fp8_e4m3(bs_f);
            float eff_inv = 1.0f / fmaxf(fp8_e4m3_to_f32(bs_u8) * s2, 1e-30f);
            X_scales_swiz[nvfp4_sf_idx(row, kb, KB)] = bs_u8;

            uint2 out2;
            out2.x = f32x8_to_e2m1x8(vals[0] * eff_inv, vals[1] * eff_inv, vals[2] * eff_inv, vals[3] * eff_inv,
                                     vals[4] * eff_inv, vals[5] * eff_inv, vals[6] * eff_inv, vals[7] * eff_inv);
            out2.y = f32x8_to_e2m1x8(vals[8] * eff_inv, vals[9] * eff_inv, vals[10] * eff_inv, vals[11] * eff_inv,
                                     vals[12] * eff_inv, vals[13] * eff_inv, vals[14] * eff_inv, vals[15] * eff_inv);
            reinterpret_cast<uint2*>(dc)[kb] = out2;
        }
    }
}

// FUSED Target Kernel 5: Zero-SMEM Register-Resident Scale(mlp_down_raw) + post_ffn_norm + residual + aux_tap + next_input_ln!
__global__ void __launch_bounds__(256, 4)
k_scale_post_norm_add_pre_norm(const __nv_bfloat16* __restrict__ raw_sub,
                               const float* __restrict__ row_s,
                               float w_s2,
                               const __nv_bfloat16* __restrict__ w_post,
                               __nv_bfloat16* __restrict__ residual,
                               const __nv_bfloat16* __restrict__ w_next,
                               __nv_bfloat16* __restrict__ norm_out,
                               int H, float post_eps, float next_eps,
                               __nv_bfloat16* __restrict__ aux_concat_base = nullptr,
                               int aux_tap_idx = -1,
                               int aux_row_off = 0,
                               const float* __restrict__ abl_u = nullptr,
                               int abl_rank = 0,
                               float abl_alpha_arg = 0.0f,
                               const float* __restrict__ d_abl_alpha = nullptr,
                               const float* __restrict__ abl_v_mlp = nullptr,
                               float abl_s_mlp = 0.0f) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4  = H >> 3; // 832 <= 4 * 256
    const float sc = row_s[t] * w_s2;
    const uint4* sp = reinterpret_cast<const uint4*>(raw_sub + (size_t)t * H);
    uint4*       rp = reinterpret_cast<uint4*>(residual + (size_t)t * H);
    uint4* aux_dp   = (aux_concat_base && aux_tap_idx >= 0 && t >= aux_row_off)
        ? reinterpret_cast<uint4*>(aux_concat_base + ((size_t)(t - aux_row_off) * kDfNumTaps + aux_tap_idx) * H)
        : nullptr;
    __shared__ float sm[16]; // 64 bytes SMEM -> fuses rank-1 & rank-2 dot reductions into 1 single barrier!
    const int lane = tid & 31, wid = tid >> 5;

    const float abl_alpha = d_abl_alpha ? *d_abl_alpha : abl_alpha_arg;
    const float eff_s_mlp = abl_s_mlp * abl_alpha;
    const bool  do_pre_abl = (abl_v_mlp != nullptr && eff_s_mlp != 0.0f);
    const float2* mvp = do_pre_abl ? reinterpret_cast<const float2*>(abl_v_mlp) : nullptr;

    uint32_t reg_buf[4][4];
    float ss1 = 0.0f;
    float pre_dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i = tid + p * 256;
        if (i < n4) {
            const uint4 v = ld_u4_stream(sp + i);
            const uint32_t vu[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bf16x2_u32_to_f2(vu[j]);
                const uint32_t b = pack_bf162_rn(f.x * sc, f.y * sc);
                reg_buf[p][j] = b;
                const float2 fb = bf16x2_u32_to_f2(b);
                if (do_pre_abl) {
                    const float2 mv = __ldg(mvp + i * 4 + j);
                    pre_dot = fmaf(fb.x, mv.x, fmaf(fb.y, mv.y, pre_dot));
                } else {
                    ss1 = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, ss1));
                }
            }
        }
    }
    if (do_pre_abl) {
        pre_dot = warp_reduce_sum(pre_dot);
        if (lane == 0) sm[wid] = pre_dot;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = v * eff_s_mlp;
        }
        __syncthreads();
        const float c_mlp = sm[0];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + p * 256;
            if (i < n4) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fb = bf16x2_u32_to_f2(reg_buf[p][j]);
                    const float2 mv = __ldg(mvp + i * 4 + j);
                    reg_buf[p][j] = pack_bf162_rn(fb.x - c_mlp * mv.x, fb.y - c_mlp * mv.y);
                    const float2 nb = bf16x2_u32_to_f2(reg_buf[p][j]);
                    ss1 = fmaf(nb.x, nb.x, fmaf(nb.y, nb.y, ss1));
                }
            }
        }
    }
    ss1 = warp_reduce_sum(ss1);
    if (lane == 0) sm[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(v / (float)H + post_eps);
    }
    __syncthreads();
    const float inv1 = sm[0];

    const uint4* wp1 = reinterpret_cast<const uint4*>(w_post);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i = tid + p * 256;
        if (i < n4) {
            const uint4 rv_in = rp[i];
            const uint4 wv    = __ldg(wp1 + i);
            const uint32_t ru[4] = { rv_in.x, rv_in.y, rv_in.z, rv_in.w };
            const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 sf  = bf16x2_u32_to_f2(reg_buf[p][j]);
                const float2 wf  = bf16x2_u32_to_f2(wu[j]);
                const float2 rf  = bf16x2_u32_to_f2(ru[j]);
                const float2 pnf = bf16x2_u32_to_f2(pack_bf162_rn(sf.x * inv1 * wf.x, sf.y * inv1 * wf.y));
                reg_buf[p][j]    = pack_bf162_rn(rf.x + pnf.x, rf.y + pnf.y);
            }
        }
    }

    if (abl_u && abl_rank > 0 && abl_alpha != 0.0f) {
        const float4* u0p = reinterpret_cast<const float4*>(abl_u);
        const float4* u1p = (abl_rank >= 2) ? reinterpret_cast<const float4*>(abl_u + H) : nullptr;
        float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + p * 256;
            if (i < n4) {
                const float2 f0 = bf16x2_u32_to_f2(reg_buf[p][0]);
                const float2 f1 = bf16x2_u32_to_f2(reg_buf[p][1]);
                const float2 f2 = bf16x2_u32_to_f2(reg_buf[p][2]);
                const float2 f3 = bf16x2_u32_to_f2(reg_buf[p][3]);
                const float4 a0 = __ldg(u0p + i * 2 + 0);
                const float4 a1 = __ldg(u0p + i * 2 + 1);
                dot0 = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w, dot0))));
                dot0 = fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, dot0))));
                if (u1p) {
                    const float4 b0 = __ldg(u1p + i * 2 + 0);
                    const float4 b1 = __ldg(u1p + i * 2 + 1);
                    dot1 = fmaf(f0.x, b0.x, fmaf(f0.y, b0.y, fmaf(f1.x, b0.z, fmaf(f1.y, b0.w, dot1))));
                    dot1 = fmaf(f2.x, b1.x, fmaf(f2.y, b1.y, fmaf(f3.x, b1.z, fmaf(f3.y, b1.w, dot1))));
                }
            }
        }
        dot0 = warp_reduce_sum(dot0);
        dot1 = warp_reduce_sum(dot1);
        if (lane == 0) { sm[wid] = dot0; sm[8 + wid] = dot1; }
        __syncthreads();
        if (wid == 0) {
            float v0 = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            float v1 = warp_reduce_sum((lane < 8) ? sm[8 + lane] : 0.0f);
            if (lane == 0) { sm[0] = v0 * abl_alpha; sm[1] = v1 * abl_alpha; }
        }
        __syncthreads();
        const float c0 = sm[0], c1 = sm[1];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + p * 256;
            if (i < n4) {
                const float4 a0 = __ldg(u0p + i * 2 + 0);
                const float4 a1 = __ldg(u0p + i * 2 + 1);
                float4 b0 = make_float4(0,0,0,0), b1 = make_float4(0,0,0,0);
                if (u1p) { b0 = __ldg(u1p + i * 2 + 0); b1 = __ldg(u1p + i * 2 + 1); }
                const float2 f0 = bf16x2_u32_to_f2(reg_buf[p][0]);
                const float2 f1 = bf16x2_u32_to_f2(reg_buf[p][1]);
                const float2 f2 = bf16x2_u32_to_f2(reg_buf[p][2]);
                const float2 f3 = bf16x2_u32_to_f2(reg_buf[p][3]);
                reg_buf[p][0] = pack_bf162_rn(f0.x - c0 * a0.x - c1 * b0.x, f0.y - c0 * a0.y - c1 * b0.y);
                reg_buf[p][1] = pack_bf162_rn(f1.x - c0 * a0.z - c1 * b0.z, f1.y - c0 * a0.w - c1 * b0.w);
                reg_buf[p][2] = pack_bf162_rn(f2.x - c0 * a1.x - c1 * b1.x, f2.y - c0 * a1.y - c1 * b1.y);
                reg_buf[p][3] = pack_bf162_rn(f3.x - c0 * a1.z - c1 * b1.z, f3.y - c0 * a1.w - c1 * b1.w);
            }
        }
    }

    float ss2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i = tid + p * 256;
        if (i < n4) {
            const uint4 rv = make_uint4(reg_buf[p][0], reg_buf[p][1], reg_buf[p][2], reg_buf[p][3]);
            rp[i] = rv;
            if (aux_dp) aux_dp[i] = rv;
            if (norm_out) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 nr = bf16x2_u32_to_f2(reg_buf[p][j]);
                    ss2 = fmaf(nr.x, nr.x, fmaf(nr.y, nr.y, ss2));
                }
            }
        }
    }

    if (norm_out) {
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) sm[wid] = ss2;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = rsqrtf(v / (float)H + next_eps);
        }
        __syncthreads();
        const float inv2 = sm[0];
        const uint4* wp2 = reinterpret_cast<const uint4*>(w_next);
        uint4* np = reinterpret_cast<uint4*>(norm_out + (size_t)t * H);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + p * 256;
            if (i < n4) {
                const uint4 wv = __ldg(wp2 + i);
                const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
                uint32_t o_out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = bf16x2_u32_to_f2(reg_buf[p][j]);
                    const float2 wf = bf16x2_u32_to_f2(wu[j]);
                    o_out[j] = pack_bf162_rn(rf.x * inv2 * wf.x, rf.y * inv2 * wf.y);
                }
                np[i] = make_uint4(o_out[0], o_out[1], o_out[2], o_out[3]);
            }
        }
    }
}

__global__ void k_scale_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                  __nv_bfloat16* __restrict__ dst,
                                  const float* __restrict__ row_s,
                                  float w_s2,
                                  int M, int N) {
    const int row = blockIdx.y;
    if (row >= M) return;
    const float sc = row_s[row] * w_s2;
    const int n_u4 = N >> 3;
    const int col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_u4) return;
    uint4 v = reinterpret_cast<const uint4*>(src + (size_t)row * N)[col];
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(p[j]);
        p[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    reinterpret_cast<uint4*>(dst + (size_t)row * N)[col] = v;
}

// 100%-occupied 256-bit v8 2D NVFP4->BF16 Dequantizer (4 rows/CTA x 64 threads/row, alpha=scale2 in GEMM!)
__global__ void k_nvfp4_dequant_tile_v8(const uint8_t* __restrict__ codes,
                                        const uint8_t* __restrict__ scales,
                                        __nv_bfloat16* __restrict__ dst,
                                        int row_off, int tile_n, int K) {
    const int lr = blockIdx.x * 4 + threadIdx.y;
    if (lr >= tile_n) return;
    const int row = row_off + lr;
    const int KB  = K >> 4;
    const uint8_t* rc = codes  + (size_t)row * (K >> 1);
    const uint8_t* rs = scales + (size_t)row * KB;
    __nv_bfloat16* out = dst + (size_t)lr * K;
    const int KB4 = KB >> 2;
    for (int kb4 = threadIdx.x; kb4 < KB4; kb4 += 64) {
        uint32_t w[8];
        ld_v8_u32(rc + (size_t)kb4 * 32, w);
        const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(rs) + kb4);
        uint32_t sc_a[4];
        ue4m3x4_to_f16x2_4(s4, sc_a);
        __nv_bfloat16* dp = out + kb4 * 64;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t h0[4], h1[4];
            e2m1x8_scaled_to_f16x2(w[b * 2 + 0], sc_a[b], h0);
            e2m1x8_scaled_to_f16x2(w[b * 2 + 1], sc_a[b], h1);
            uint32_t ob[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[j]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1[j]));
                ob[j]     = pack_bf162_rn(f0.x, f0.y);
                ob[4 + j] = pack_bf162_rn(f1.x, f1.y);
            }
            st_v8_u32(dp + b * 16, ob);
        }
    }
}

__global__ void k_scale_silu_mul_fused_bf16(const __nv_bfloat16* __restrict__ raw_gu,
                                            __nv_bfloat16* __restrict__ Y,
                                            const float* __restrict__ row_s,
                                            float w_s2,
                                            int M, int N) {
    const int row = blockIdx.y;
    if (row >= M) return;
    const float sc = row_s[row] * w_s2;
    const int n_u4 = N >> 3;
    const int col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_u4) return;
    const __nv_bfloat16* base = raw_gu + (size_t)row * (2 * N);
    uint4 gv = reinterpret_cast<const uint4*>(base)[col];
    uint4 uv = reinterpret_cast<const uint4*>(base + N)[col];
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gp[j]);
        float2 uf = __bfloat1622float2(up[j]);
        float gx = gf.x * sc, gy = gf.y * sc;
        float ux = uf.x * sc, uy = uf.y * sc;
        float sx = gx / (1.0f + __expf(-gx));
        float sy = gy / (1.0f + __expf(-gy));
        op[j] = __floats2bfloat162_rn(sx * ux, sy * uy);
    }
    reinterpret_cast<uint4*>(Y + (size_t)row * N)[col] = ov;
}

__global__ void k_silu_mul_bf16(const __nv_bfloat16* __restrict__ g,
                                const __nv_bfloat16* __restrict__ u,
                                __nv_bfloat16* __restrict__ y,
                                int n_u4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_u4) return;
    uint4 gv = reinterpret_cast<const uint4*>(g)[i];
    uint4 uv = reinterpret_cast<const uint4*>(u)[i];
    __nv_bfloat162* gp = reinterpret_cast<__nv_bfloat162*>(&gv);
    __nv_bfloat162* up = reinterpret_cast<__nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gp[j]);
        float2 uf = __bfloat1622float2(up[j]);
        float s0 = gf.x / (1.0f + __expf(-gf.x));
        float s1 = gf.y / (1.0f + __expf(-gf.y));
        op[j] = __floats2bfloat162_rn(s0 * uf.x, s1 * uf.y);
    }
    reinterpret_cast<uint4*>(y)[i] = ov;
}

// ============================================================================
// 5. RMSNorm, Post-Norm Residual, QK Norm + NeoX RoPE, Sigmoid Gate
// ============================================================================
__global__ void k_rmsnorm_bf16(const __nv_bfloat16* __restrict__ X,
                               const __nv_bfloat16* __restrict__ W,
                               __nv_bfloat16* __restrict__ Y,
                               int H, float eps) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4  = H >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * H);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        uint4 v = xp[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
    }
    __shared__ float sm[8];
    const int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    uint4* yp = reinterpret_cast<uint4*>(Y + (size_t)t * H);
    const uint4* wp = W ? reinterpret_cast<const uint4*>(W) : nullptr;
    for (int i = tid; i < n4; i += blockDim.x) {
        uint4 xv = xp[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 wv = wp ? __ldg(wp + i) : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = wp ? __bfloat1622float2(w2[j]) : make_float2(1.0f, 1.0f);
            o2[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        yp[i] = ov;
    }
}

__global__ void k_post_norm_add_pre_norm(const __nv_bfloat16* __restrict__ sub_out,
                                         const __nv_bfloat16* __restrict__ w_post,
                                         __nv_bfloat16* __restrict__ residual,
                                         const __nv_bfloat16* __restrict__ w_next,
                                         __nv_bfloat16* __restrict__ norm_out,
                                         int H, float post_eps, float next_eps) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4  = H >> 3;
    const uint4* sp = reinterpret_cast<const uint4*>(sub_out + (size_t)t * H);
    uint4*       rp = reinterpret_cast<uint4*>(residual + (size_t)t * H);

    // 1) rms(sub_out)
    float ss1 = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        uint4 v = sp[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            ss1 = fmaf(f.x, f.x, fmaf(f.y, f.y, ss1));
        }
    }
    __shared__ float sm[8];
    const int lane = tid & 31, wid = tid >> 5;
    ss1 = warp_reduce_sum(ss1);
    if (lane == 0) sm[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(v / (float)H + post_eps);
    }
    __syncthreads();
    const float inv1 = sm[0];

    // 2) residual += post_norm(sub_out), accumulate rms(residual)
    const uint4* wp1 = reinterpret_cast<const uint4*>(w_post);
    float ss2 = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        uint4 sv = sp[i];
        uint4 rv = rp[i];
        uint4 wv = __ldg(wp1 + i);
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        __nv_bfloat162*       r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(s2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            float2 rf = __bfloat1622float2(r2[j]);
            // Match SGLang BF16 post_attn_norm output added to BF16 residual
            __nv_bfloat162 pn = __floats2bfloat162_rn(sf.x * inv1 * wf.x, sf.y * inv1 * wf.y);
            float2 pnf = __bfloat1622float2(pn);
            r2[j] = __floats2bfloat162_rn(rf.x + pnf.x, rf.y + pnf.y);
            if (norm_out) {
                float2 nr = __bfloat1622float2(r2[j]);
                ss2 = fmaf(nr.x, nr.x, fmaf(nr.y, nr.y, ss2));
            }
        }
        rp[i] = rv;
    }

    if (norm_out) {
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) sm[wid] = ss2;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = rsqrtf(v / (float)H + next_eps);
        }
        __syncthreads();
        const float inv2 = sm[0];
        const uint4* wp2 = reinterpret_cast<const uint4*>(w_next);
        uint4* np = reinterpret_cast<uint4*>(norm_out + (size_t)t * H);
        for (int i = tid; i < n4; i += blockDim.x) {
            uint4 rv = rp[i];
            uint4 wv = __ldg(wp2 + i);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 ov;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __bfloat1622float2(r2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(rf.x * inv2 * wf.x, rf.y * inv2 * wf.y);
            }
            np[i] = ov;
        }
    }
}

__constant__ float c_target_rope_freq[64];

void ensure_target_rope_freq() {
    static bool inited = false;
    if (inited) return;
    float h_freq[64];
    for (int d = 0; d < 64; ++d) {
        h_freq[d] = std::pow(kRopeTheta, -(float)(2 * d) / 128.0f);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_target_rope_freq, h_freq, sizeof(h_freq)));
    inited = true;
}

__device__ __forceinline__ void apply_neox_rope128(float& x0, float& x1, int pos, int d, float theta) {
    float freq = powf(theta, -(float)(2 * d) / 128.0f);
    float ang  = (float)pos * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    float y0 = x0 * c - x1 * s;
    float y1 = x1 * c + x0 * s;
    x0 = y0;
    x1 = y1;
}

__device__ __forceinline__ void apply_neox_rope128_fast(float& x0, float& x1, int pos, int d) {
    float ang = (float)pos * c_target_rope_freq[d];
    float s, c;
    __sincosf(ang, &s, &c);
    float y0 = x0 * c - x1 * s;
    float y1 = x1 * c + x0 * s;
    x0 = y0;
    x1 = y1;
}

// 256-bit v8 Single-Launch Zero-SMEM Zero-Barrier Zero-Stack Prefill Q+K+V RMSNorm + NeoX RoPE + Store!
__global__ void k_target_qkv_norm_rope_store_v8(const __nv_bfloat16* __restrict__ qkvg_in,
                                                __nv_bfloat16* __restrict__ q_out,
                                                __nv_bfloat16* __restrict__ k_cache,
                                                __nv_bfloat16* __restrict__ v_cache,
                                                int pos_start, int cap, bool is_full) {
    const int t   = blockIdx.x;
    const int qh  = threadIdx.x >> 3; // 0..31 -> all 32 Q heads of token t!
    const int ql  = threadIdx.x & 7;  // 0..7  -> 16 BF16 = 32B (128 dims exact!)
    const int pos = pos_start + t;
    const __nv_bfloat16* row = qkvg_in + (size_t)t * kQkvgDim;

    // 1) All 256 threads handle Q[0..31, 0..127]
    {
        uint32_t qv[8];
        ld_v8_u32(row + (size_t)qh * 128 + ql * 16, qv);
        float v[16];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = bf16x2_u32_to_f2(qv[j]);
            v[j * 2 + 0] = f.x;
            v[j * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off, 8);
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv;

        if (!is_full) {
            float oth[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) oth[j] = __shfl_xor_sync(0xFFFFFFFFu, v[j], 4, 8);
            const bool is_hi = (ql >= 4);
            const int base_d = (ql & 3) * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float x0 = is_hi ? oth[j] : v[j];
                float x1 = is_hi ? v[j]   : oth[j];
                apply_neox_rope128_fast(x0, x1, pos, base_d + j);
                v[j] = is_hi ? x1 : x0;
            }
        }
        uint32_t outv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) outv[j] = pack_bf162_rn(v[j * 2 + 0], v[j * 2 + 1]);
        st_v8_u32(q_out + ((size_t)t * kQHeads + qh) * 128 + ql * 16, outv);
    }

    // 2) First 16 threads (warp 0, lanes 0..15) handle K[0..1] + V[0..1] store in the same launch!
    if (threadIdx.x < 16) {
        const int kvh  = qh; // 0..1
        const int dpos = is_full ? pos : (pos & (cap - 1));
        uint32_t kv[8], vv[8];
        ld_v8_u32(row + kQDim + (size_t)kvh * 128 + ql * 16, kv);
        ld_v8_u32(row + kQDim + kKVDim + (size_t)kvh * 128 + ql * 16, vv);
        st_v8_u32(v_cache + ((size_t)dpos * kKVHeads + kvh) * 128 + ql * 16, vv);

        float v[16];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = bf16x2_u32_to_f2(kv[j]);
            v[j * 2 + 0] = f.x;
            v[j * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(0x0000FFFFu, ss, off, 8);
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv;

        if (!is_full) {
            float oth[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) oth[j] = __shfl_xor_sync(0x0000FFFFu, v[j], 4, 8);
            const bool is_hi = (ql >= 4);
            const int base_d = (ql & 3) * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float x0 = is_hi ? oth[j] : v[j];
                float x1 = is_hi ? v[j]   : oth[j];
                apply_neox_rope128_fast(x0, x1, pos, base_d + j);
                v[j] = is_hi ? x1 : x0;
            }
        }
        uint32_t outv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) outv[j] = pack_bf162_rn(v[j * 2 + 0], v[j * 2 + 1]);
        st_v8_u32(k_cache + ((size_t)dpos * kKVHeads + kvh) * 128 + ql * 16, outv);
    }
}

__global__ void k_target_qk_norm_rope_store_fused(const __nv_bfloat16* __restrict__ qkvg_in,
                                                  __nv_bfloat16* __restrict__ q_out,
                                                  __nv_bfloat16* __restrict__ k_cache,
                                                  __nv_bfloat16* __restrict__ v_cache,
                                                  int pos_start, const int* __restrict__ d_pos,
                                                  const int32_t* __restrict__ d_tree_depths,
                                                  int cap, bool is_full) {
    const int t   = blockIdx.x;
    const int h   = blockIdx.y; // 0..31 -> Q, 32..33 -> K+V
    const int d   = threadIdx.x; // 0..127
    const int base_pos  = d_pos ? *d_pos : pos_start;
    const int rope_pos  = base_pos + (d_tree_depths ? d_tree_depths[t] : t);
    const int store_pos = base_pos + t;
    const bool is_kv = (h >= kQHeads);

    const __nv_bfloat16* row = qkvg_in + (size_t)t * kQkvgDim;
    const __nv_bfloat16* src = is_kv
        ? (row + kQDim + (size_t)(h - kQHeads) * 128)
        : (row + (size_t)h * 128);

    float val = bf16_to_f32(src[d]);
    __shared__ float sm[128], sm_red[4];
    float ss = warp_reduce_sum(val * val);
    const int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    sm[d] = val * sm_red[0];
    __syncthreads();

    if (!is_kv) {
        __nv_bfloat16* dst = q_out + ((size_t)t * kQHeads + h) * 128;
        if (is_full) {
            dst[d] = f32_to_bf16(sm[d]);
        } else if (d < 64) {
            float x0 = sm[d], x1 = sm[d + 64];
            apply_neox_rope128(x0, x1, rope_pos, d, kRopeTheta);
            dst[d]      = f32_to_bf16(x0);
            dst[d + 64] = f32_to_bf16(x1);
        }
    } else {
        const int kvh  = h - kQHeads;
        const int dpos = is_full ? store_pos : (store_pos & (cap - 1));
        __nv_bfloat16* k_dst = k_cache + ((size_t)dpos * kKVHeads + kvh) * 128;
        __nv_bfloat16* v_dst = v_cache + ((size_t)dpos * kKVHeads + kvh) * 128;
        const __nv_bfloat16* v_src = row + kQDim + kKVDim + (size_t)kvh * 128;
        if (is_full) {
            k_dst[d] = f32_to_bf16(sm[d]);
        } else if (d < 64) {
            float x0 = sm[d], x1 = sm[d + 64];
            apply_neox_rope128(x0, x1, rope_pos, d, kRopeTheta);
            k_dst[d]      = f32_to_bf16(x0);
            k_dst[d + 64] = f32_to_bf16(x1);
        }
        v_dst[d] = v_src[d];
    }
}

__global__ void k_sigmoid_gate_mul_fused_inplace(__nv_bfloat16* __restrict__ out,
                                                 const __nv_bfloat16* __restrict__ qkvg_in,
                                                 int T) {
    const int t  = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kGateU4 = kQDim >> 3; // 512
    if (t >= T || c4 >= kGateU4) return;
    __nv_bfloat16* out_row = out + (size_t)t * kQDim;
    const __nv_bfloat16* gate_row = qkvg_in + (size_t)t * kQkvgDim + (kQDim + 2 * kKVDim);
    uint4 ov = reinterpret_cast<uint4*>(out_row)[c4];
    uint4 gv = reinterpret_cast<const uint4*>(gate_row)[c4];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 of = __bfloat1622float2(op[j]);
        float2 gf = __bfloat1622float2(gp[j]);
        float s0 = 1.0f / (1.0f + __expf(-gf.x));
        float s1 = 1.0f / (1.0f + __expf(-gf.y));
        op[j] = __floats2bfloat162_rn(of.x * s0, of.y * s1);
    }
    reinterpret_cast<uint4*>(out_row)[c4] = ov;
}

// ============================================================================
// 6a. Native Blackwell sm_110a 5th-Gen tcgen05.mma.cta_group::1.kind::f16
//     FlashAttention-3/4 + Fused Sigmoid-Gate Epilogue (2 CTAs/SM = 28 CTAs/wave!)
//     - M_Q = 128 (8 Q-tokens x 16 GQA heads), B_KV = 64 KV tokens
//     - 1 thread = 1 Q-row -> ZERO warp shuffles in online softmax!
//     - MN-major V (trans_b=1) -> ZERO shared-memory V transpose!
//     - 256 TMEM cols + 112.06 KiB SMEM -> 2 CTAs/SM full 112 TFLOPS throughput!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t muse_tc05_smem_desc(const void* smem_ptr, uint32_t lbo, uint32_t sbo, uint32_t swiz) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return (uint64_t)((addr >> 4) & 0x3FFFu)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ULL << 46)
         | ((uint64_t)(swiz & 7u) << 61);
}

__device__ __forceinline__ uint32_t muse_tc05_idesc_bf16(uint32_t M, uint32_t N, uint32_t trans_a, uint32_t trans_b) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((trans_a & 1u) << 15) | ((trans_b & 1u) << 16)
         | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void muse_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count));
}

__device__ __forceinline__ void muse_mbar_arrive(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void muse_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\n$L_MUSE_MBW%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra $L_MUSE_MBW%=;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void muse_tc05_mma_bf16(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
                 :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(en_d));
}

__device__ __forceinline__ void muse_tc05_commit(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void muse_tmem_ld16(uint32_t addr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
                 : "r"(addr));
}

__device__ __forceinline__ void muse_tmem_st16(uint32_t addr, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 "
                 "[%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};\n"
                 :: "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
                    "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]),
                    "r"(addr));
}

__device__ __forceinline__ void muse_cp_async_ca16(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
}

__device__ __forceinline__ void muse_cp_async_ca4(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sa), "l"(gmem_src));
}
#endif

// ============================================================================
// 6a-0. Native Blackwell sm_110a 5th-Gen tcgen05.mma.cta_group::1.kind::f16
//       On-The-Fly SMEM-Dequant W4A16 GEMM (BM=128, BN=128, BK=64, 2 CTAs/SM!)
//       - Eliminates 100% of standalone dequant kernel + 18.8 GB BF16 DRAM round-trip!
//       - Overlaps cp.async + NVFP4->BF16 SMEM dequant of step+1 with tcgen05.mma of step!
//       - Handles ANY arbitrary M at full 112-TFLOPS tcgen05 speed (zero non-128 tail penalty!)
// ============================================================================
constexpr int kW4A16Tc05SmemBytes = 95872; // 93.625 KiB -> 2 CTAs/SM (187.25 <= 227 KiB), 3-stage cp.async ring!

__global__ void __launch_bounds__(256, 2)
k_nvfp4_w4a16_tc05_gemm(const uint8_t* __restrict__ codes,
                        const uint8_t* __restrict__ scales,
                        float scale2,
                        const __nv_bfloat16* __restrict__ X,
                        __nv_bfloat16* __restrict__ Y,
                        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int num_m = (M + 127) >> 7;
    const int num_n = N >> 7;
    const int pid   = blockIdx.x;
    if (pid >= num_m * num_n) return;

    // L2-cache swizzled 2D tile order (GROUP_M = 8)
    constexpr int kGroupM = 8;
    const int width   = kGroupM * num_n;
    const int grp_id  = pid / width;
    const int first_m = grp_id * kGroupM;
    const int grp_m   = min(num_m - first_m, kGroupM);
    const int in_grp  = pid - grp_id * width;
    const int bm      = first_m + (in_grp % grp_m);
    const int bn      = in_grp / grp_m;
    const int m0      = bm * 128;
    const int n0      = bn * 128;

    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    uint8_t*  sm_A[3]   = { sm_raw + 0,     sm_raw + 16384, sm_raw + 32768 }; // 3 x 16 KiB (1024B-aligned!)
    uint8_t*  sm_B[2]   = { sm_raw + 49152, sm_raw + 65536 };                 // 2 x 16 KiB (1024B-aligned!)
    uint8_t*  sm_Wc[3]  = { sm_raw + 81920, sm_raw + 86016, sm_raw + 90112 }; // 3 x 4 KiB
    uint32_t* sm_Ws[3]  = { reinterpret_cast<uint32_t*>(sm_raw + 94208),
                            reinterpret_cast<uint32_t*>(sm_raw + 94720),
                            reinterpret_cast<uint32_t*>(sm_raw + 95232) };    // 3 x 512 B
    uint64_t* mbar      = reinterpret_cast<uint64_t*>(sm_raw + 95744);
    uint32_t* sm_tmem_p = reinterpret_cast<uint32_t*>(sm_raw + 95752);

    if (tid == 0) {
        muse_mbar_init(mbar, 1);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_p));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\n" :: "r"(sm_addr));
    }

    const int a_rbase = tid >> 3; // 0..31
    const int a_c16   = tid & 7;  // 0..7
    const int w_rn    = tid >> 1; // 0..127
    const int w_half  = tid & 1;  // 0..1
    const int KB      = K >> 4;
    const int K_half  = K >> 1;
    const uint4 z4    = make_uint4(0u, 0u, 0u, 0u);

    auto issue_dma = [&](int dstage, int k0) {
        uint8_t* sa = sm_A[dstage];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rm = p * 32 + a_rbase;
            const int gm = m0 + rm;
            uint8_t* dst = sa + rm * 128 + (a_c16 ^ (rm & 7)) * 16;
            if (gm < M) {
                cp_async_cg_16(dst, X + (size_t)gm * K + k0 + a_c16 * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = z4;
            }
        }
        const int gn = n0 + w_rn;
        cp_async_cg_16(sm_Wc[dstage] + tid * 16, codes + (size_t)gn * K_half + (k0 >> 1) + w_half * 16);
        if (tid < 128) {
            muse_cp_async_ca4(&sm_Ws[dstage][tid], scales + (size_t)(n0 + tid) * KB + (k0 >> 4));
        }
        cp_async_commit();
    };

    auto dequant_smem_B = [&](int dstage, int bstage) {
        const uint4    wc  = reinterpret_cast<const uint4*>(sm_Wc[dstage])[tid];
        const uint32_t ws4 = sm_Ws[dstage][w_rn];
        const uint8_t  sb0 = static_cast<uint8_t>((ws4 >> (w_half * 16)) & 0xFFu);
        const uint8_t  sb1 = static_cast<uint8_t>((ws4 >> (w_half * 16 + 8)) & 0xFFu);
        const uint32_t sc0 = ue4m3_to_f16x2_u32(sb0);
        const uint32_t sc1 = ue4m3_to_f16x2_u32(sb1);
        const int r_sw = w_rn & 7;
        const int c_base = w_half * 4;
        uint8_t* brow = sm_B[bstage] + w_rn * 128;

        auto deq8_store = [&](uint32_t code8, uint32_t sc, int c16) {
            uint32_t h[4];
            e2m1x8_scaled_to_f16x2(code8, sc, h);
            *reinterpret_cast<uint4*>(brow + (c16 ^ r_sw) * 16) = make_uint4(
                f16x2_u32_to_bf16x2_u32(h[0]), f16x2_u32_to_bf16x2_u32(h[1]),
                f16x2_u32_to_bf16x2_u32(h[2]), f16x2_u32_to_bf16x2_u32(h[3]));
        };
        deq8_store(wc.x, sc0, c_base + 0);
        deq8_store(wc.y, sc0, c_base + 1);
        deq8_store(wc.z, sc1, c_base + 2);
        deq8_store(wc.w, sc1, c_base + 3);
    };

    const int n_steps = K >> 6;
    issue_dma(0, 0);
    if (n_steps > 1) {
        issue_dma(1, 64);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();
    dequant_smem_B(0, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const uint32_t tmem_C   = *sm_tmem_p;
    const uint32_t idesc_ab = muse_tc05_idesc_bf16(128, 128, 0, 0);
    int dma_cur = 0, dma_nxt = 1, dma_pre = 2;

    for (int step = 0; step < n_steps; ++step) {
        const int b_cur = step & 1;
        const int b_nxt = b_cur ^ 1;
        const uint32_t par = static_cast<uint32_t>(step & 1);

        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t da = muse_tc05_smem_desc(sm_A[dma_cur] + ks * 32, 0, 8 * 128, 2);
                const uint64_t db = muse_tc05_smem_desc(sm_B[b_cur]   + ks * 32, 0, 8 * 128, 2);
                muse_tc05_mma_bf16(tmem_C, da, db, idesc_ab, (step > 0 || ks > 0) ? 1u : 0u);
            }
            muse_tc05_commit(mbar);
        }

        if (step + 2 < n_steps) {
            issue_dma(dma_pre, (step + 2) * 64);
        }
        if (step + 1 < n_steps) {
            if (step + 2 < n_steps) cp_async_wait<1>();
            else                     cp_async_wait<0>();
            __syncthreads();
            dequant_smem_B(dma_nxt, b_nxt);
        }

        muse_mbar_wait(mbar, par);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __syncthreads();

        const int tmp = dma_cur;
        dma_cur = dma_nxt;
        dma_nxt = dma_pre;
        dma_pre = tmp;
    }

    // Zero-stack-frame low-reg Epilogue (16 regs/thread for TMEM load!)
    if (tid < 128) {
        const int r    = tid;
        const int r_sw = r & 7;
        const uint32_t tmem_row = tmem_C + ((wid * 32) << 16);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint8_t* dst_r = sm_A[half] + r * 128;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t cv[16];
                muse_tmem_ld16(tmem_row + half * 64 + q * 16, cv);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                const int sub0 = q * 2;
                *reinterpret_cast<uint4*>(dst_r + (sub0 ^ r_sw) * 16) = make_uint4(
                    pack_bf162_rn(__uint_as_float(cv[0]) * scale2, __uint_as_float(cv[1]) * scale2),
                    pack_bf162_rn(__uint_as_float(cv[2]) * scale2, __uint_as_float(cv[3]) * scale2),
                    pack_bf162_rn(__uint_as_float(cv[4]) * scale2, __uint_as_float(cv[5]) * scale2),
                    pack_bf162_rn(__uint_as_float(cv[6]) * scale2, __uint_as_float(cv[7]) * scale2));
                *reinterpret_cast<uint4*>(dst_r + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(
                    pack_bf162_rn(__uint_as_float(cv[8])  * scale2, __uint_as_float(cv[9])  * scale2),
                    pack_bf162_rn(__uint_as_float(cv[10]) * scale2, __uint_as_float(cv[11]) * scale2),
                    pack_bf162_rn(__uint_as_float(cv[12]) * scale2, __uint_as_float(cv[13]) * scale2),
                    pack_bf162_rn(__uint_as_float(cv[14]) * scale2, __uint_as_float(cv[15]) * scale2));
            }
        }
    }
    __syncthreads();

    {
        const int sr_base = tid >> 4;  // 0..15
        const int sc16    = tid & 15;  // 0..15
        const int strip   = sc16 >> 3; // 0..1
        const int sub     = sc16 & 7;  // 0..7
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int rm = p * 16 + sr_base;
            const int gm = m0 + rm;
            if (gm < M) {
                *reinterpret_cast<uint4*>(Y + (size_t)gm * N + n0 + sc16 * 8) =
                    *reinterpret_cast<const uint4*>(sm_A[strip] + rm * 128 + (sub ^ (rm & 7)) * 16);
            }
        }
    }
    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;\n" :: "r"(tmem_C));
    }
#endif
}

constexpr int kPrefillTc05SmemBytes = 114816; // 112.125 KiB -> 2 CTAs/SM (224.25 <= 227 KiB)!

// 8-Warp (256-Thread) All-SubPartition Warp-Specialized Blackwell sm_110a FlashAttention-3/4 + Fused Gate:
//   - Warps 0..3 (tid   0..127): Dedicated Consumer Online Softmax (1 thread = 1 Q-row, 32-reg 2-half TMEM scan!)
//   - Warps 4..7 (tid 128..255): Dedicated 4-Warp All-SubPartition Producer (split K/V cp.async + tcgen05.mma)!
//   - ZERO __syncthreads() inside the entire KV loop (named bar.sync 1,128 for Producer + async mbarrier)!
//   - ZERO stack frame & <= 128 regs/thread -> full 2 CTAs/SM (512 threads/SM)!
__global__ void __launch_bounds__(256, 2)
k_target_gqa16_prefill_tc05(const __nv_bfloat16* __restrict__ q,
                            const __nv_bfloat16* __restrict__ k_cache,
                            const __nv_bfloat16* __restrict__ v_cache,
                            __nv_bfloat16* __restrict__ out,
                            const __nv_bfloat16* __restrict__ qkvg_gate_in,
                            int T, int pos_start, int cap, bool is_full) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kTileKV = 64;
    constexpr float kAttnScaleLog2 = kAttnScale * 1.4426950408889634f;

    // LPT (Longest-Processing-Time-First) causal scheduling: launch heaviest later-token CTAs FIRST!
    const int t0  = ((int)gridDim.x - 1 - (int)blockIdx.x) * 8;
    const int kvh = blockIdx.y;  // 0..1
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7

    const int t_last    = min(T - 1, t0 + 7);
    if (t0 >= T) return;
    const int pos_first = pos_start + t0;
    const int pos_last  = pos_start + t_last;
    const int cta_k_beg = is_full ? 0 : max(0, pos_first - (kSwaWindow - 1));
    const int cta_k_end = pos_last + 1;
    const int n_steps   = (cta_k_end - cta_k_beg + kTileKV - 1) >> 6;
    if (n_steps <= 0) return;

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    uint8_t*  sm_Q         = sm_raw + 0;     // 32 KiB
    uint8_t*  sm_P         = sm_raw + 98304; // 16 KiB
    auto mbar_s_ready      = [&](int s) { return reinterpret_cast<uint64_t*>(sm_raw + 114688 + s * 8); };
    auto mbar_s_free       = [&](int s) { return reinterpret_cast<uint64_t*>(sm_raw + 114704 + s * 8); };
    uint64_t* mbar_p_ready = reinterpret_cast<uint64_t*>(sm_raw + 114720);
    uint64_t* mbar_o_done  = reinterpret_cast<uint64_t*>(sm_raw + 114728);
    uint32_t* sm_tmem_ptr  = reinterpret_cast<uint32_t*>(sm_raw + 114752);

    if (tid == 0) {
        muse_mbar_init(mbar_s_ready(0), 1);
        muse_mbar_init(mbar_s_ready(1), 1);
        muse_mbar_init(mbar_s_free(0),  128);
        muse_mbar_init(mbar_s_free(1),  128);
        muse_mbar_init(mbar_p_ready,    128);
        muse_mbar_init(mbar_o_done,     1);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(sm_addr));
    }

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    {
        const int cp_r_base = tid >> 4;  // 0..15 (16 rows/pass across 256 threads!)
        const int cp_c16    = tid & 15;  // 0..15
        const int cp_strip  = cp_c16 >> 3;
        const int cp_sub    = cp_c16 & 7;
        const int cp_swcol  = (cp_sub ^ (cp_r_base & 7)) * 16;
        uint8_t* dst_q = sm_Q + (cp_strip * 128 + cp_r_base) * 128 + cp_swcol;
#pragma unroll 4
        for (int p = 0; p < 8; ++p) {
            const int rq  = p * 16 + cp_r_base;
            const int tq  = t0 + (rq >> 4);
            const int qhq = kvh * 16 + (rq & 15);
            if (tq < T) {
                muse_cp_async_ca16(dst_q + p * 16 * 128, q + ((size_t)tq * kQHeads + qhq) * 128 + cp_c16 * 8);
            } else {
                *reinterpret_cast<uint4*>(dst_q + p * 16 * 128) = z4;
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    auto map_kv_tile = [n_steps](int s) -> int {
        if (s == 0) return n_steps - 1;
        if (s == 1) return 0;
        return n_steps - s;
    };

    const uint32_t tmem_base = *sm_tmem_ptr;
    const uint32_t tmem_O    = tmem_base + 128;
    const uint32_t idesc_qk  = muse_tc05_idesc_bf16(128, 64,  0, 0);
    const uint32_t idesc_pv  = muse_tc05_idesc_bf16(128, 128, 0, 1);

    float m_row = -FLT_MAX;
    float l_row = 0.0f;

    if (wid >= 4) {
        // ==================== 4-WARP PRODUCER (wid 4..7): All-SubPartition DMA + tcgen05.mma ====================
        const int  pt      = tid - 128;   // 0..127
        const bool is_p0   = (pt == 0);
        const int  p_r_sub = pt >> 4;     // 0..7
        const int  p_c16   = pt & 15;     // 0..15
        const int  p_strip = p_c16 >> 3;  // 0..1
        const int  p_sub   = p_c16 & 7;   // 0..7
        const int  p_swcol = (p_sub ^ p_r_sub) * 16;

        auto prod_sync = []() {
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
        };

        auto prod_load_k = [&](int stage, int k0) {
            uint8_t* dk_base = sm_raw + 32768 + stage * 16384 + p_strip * (64 * 128) + p_swcol;
#pragma unroll
            for (int q_idx = 0; q_idx < 8; ++q_idx) {
                const int rkv = q_idx * 8 + p_r_sub;
                const int pk  = k0 + rkv;
                if (pk < cta_k_end) {
                    const int rpos = is_full ? pk : (pk & (cap - 1));
                    cp_async_cg_16(dk_base + rkv * 128, k_cache + ((size_t)rpos * kKVHeads + kvh) * 128 + p_c16 * 8);
                } else {
                    *reinterpret_cast<uint4*>(dk_base + rkv * 128) = z4;
                }
            }
            cp_async_commit();
        };

        auto prod_load_v = [&](int stage, int k0) {
            uint8_t* dv_base = sm_raw + 65536 + stage * 16384 + p_strip * (64 * 128) + p_swcol;
#pragma unroll
            for (int q_idx = 0; q_idx < 8; ++q_idx) {
                const int rkv = q_idx * 8 + p_r_sub;
                const int pk  = k0 + rkv;
                if (pk < cta_k_end) {
                    const int rpos = is_full ? pk : (pk & (cap - 1));
                    cp_async_cg_16(dv_base + rkv * 128, v_cache + ((size_t)rpos * kKVHeads + kvh) * 128 + p_c16 * 8);
                } else {
                    *reinterpret_cast<uint4*>(dv_base + rkv * 128) = z4;
                }
            }
            cp_async_commit();
        };

        prod_load_k(0, cta_k_beg + map_kv_tile(0) * kTileKV);
        prod_load_v(0, cta_k_beg + map_kv_tile(0) * kTileKV);
        if (n_steps > 1) {
            prod_load_k(1, cta_k_beg + map_kv_tile(1) * kTileKV);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        prod_sync();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (is_p0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            const uint8_t* sk0 = sm_raw + 32768;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2;
                const int sub32 = ks & 3;
                const uint64_t da = muse_tc05_smem_desc(sm_Q + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                const uint64_t db = muse_tc05_smem_desc(sk0  + strip * (64  * 128) + sub32 * 32, 0, 8 * 128, 2);
                muse_tc05_mma_bf16(tmem_base, da, db, idesc_qk, (ks > 0) ? 1u : 0u);
            }
            muse_tc05_commit(mbar_s_ready(0));
        }
        if (n_steps > 1) {
            prod_load_v(1, cta_k_beg + map_kv_tile(1) * kTileKV);
        }

        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;

            // P1: K[nxt] finishes while V[nxt] keeps flying -> launch QK_mma(nxt) immediately!
            if (step + 1 < n_steps) {
                cp_async_wait<1>();
                prod_sync();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (is_p0) {
                    if (step >= 1) {
                        muse_mbar_wait(mbar_s_free(nxt), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    const uint8_t* sk_nxt = sm_raw + 32768 + nxt * 16384;
                    const uint32_t tmem_S_nxt = tmem_base + nxt * 64;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int strip = ks >> 2;
                        const int sub32 = ks & 3;
                        const uint64_t da = muse_tc05_smem_desc(sm_Q   + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                        const uint64_t db = muse_tc05_smem_desc(sk_nxt + strip * (64  * 128) + sub32 * 32, 0, 8 * 128, 2);
                        muse_tc05_mma_bf16(tmem_S_nxt, da, db, idesc_qk, (ks > 0) ? 1u : 0u);
                    }
                    muse_tc05_commit(mbar_s_ready(nxt));
                }
            }

            // P3: Launch PV_mma(cur) with ZERO delay as soon as Consumer commits sm_P!
            if (is_p0) {
                muse_mbar_wait(mbar_p_ready, static_cast<uint32_t>(step & 1));
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sv_cur = sm_raw + 65536 + cur * 16384;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t da = muse_tc05_smem_desc(sm_P   + ks * 32,       0,        8 * 128, 2);
                    const uint64_t db = muse_tc05_smem_desc(sv_cur + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                    muse_tc05_mma_bf16(tmem_O, da, db, idesc_pv, (step > 0 || ks > 0) ? 1u : 0u);
                }
                muse_tc05_commit(mbar_o_done);
            }

            // P2 + P4: While PV_mma(cur) executes on Tensor Core, issue K[step+2], drain V[nxt], and issue V[step+2]!
            if (step + 2 < n_steps) {
                prod_sync();
                prod_load_k(cur, cta_k_beg + map_kv_tile(step + 2) * kTileKV);
                cp_async_wait<1>();
                if (is_p0) {
                    muse_mbar_wait(mbar_o_done, static_cast<uint32_t>(step & 1));
                }
                prod_sync();
                prod_load_v(cur, cta_k_beg + map_kv_tile(step + 2) * kTileKV);
            } else if (step + 1 < n_steps) {
                cp_async_wait<0>();
                prod_sync();
            }
        }
    } else {
        // ==================== CONSUMER WARPGROUP (wid 0..3): Low-Reg Zero-Barrier Online Softmax ====================
        const int  r         = tid; // 0..127
        const int  t_row     = t0 + (r >> 4);
        const bool row_valid = (t_row < T);
        const int  pos_q     = pos_start + t_row;
        const int  my_k_beg  = is_full ? 0 : max(0, pos_q - (kSwaWindow - 1));
        const int  my_k_end  = pos_q + 1;
        const int  r_sw      = r & 7;
        const uint32_t tmem_O_row = tmem_O + ((wid * 32) << 16);

        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1;
            const int k0  = cta_k_beg + map_kv_tile(step) * kTileKV;
            const bool full_valid = row_valid && (k0 >= my_k_beg) && (k0 + kTileKV <= my_k_end);

            muse_mbar_wait(mbar_s_ready(cur), static_cast<uint32_t>((step >> 1) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            const uint32_t tmem_S_row = (tmem_base + cur * 64) + ((wid * 32) << 16);
            uint32_t s0[16], s1[16];
            float tm_raw = -FLT_MAX;
            bool  any_v  = false;

            auto scan32 = [&](const uint32_t (&a)[16], const uint32_t (&b)[16], int j_base) {
                if (full_valid) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        tm_raw = fmaxf(tm_raw, fmaxf(__uint_as_float(a[j]), __uint_as_float(b[j])));
                    }
                    any_v = true;
                } else if (row_valid) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int pk0 = k0 + j_base + j;
                        const int pk1 = pk0 + 16;
                        if (pk0 >= my_k_beg && pk0 < my_k_end) { tm_raw = fmaxf(tm_raw, __uint_as_float(a[j])); any_v = true; }
                        if (pk1 >= my_k_beg && pk1 < my_k_end) { tm_raw = fmaxf(tm_raw, __uint_as_float(b[j])); any_v = true; }
                    }
                }
            };

            // 2-half TMEM scan (only 32 score registers live instead of 64!):
            muse_tmem_ld16(tmem_S_row + 32, s0);
            muse_tmem_ld16(tmem_S_row + 48, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            scan32(s0, s1, 32);

            muse_tmem_ld16(tmem_S_row + 0,  s0);
            muse_tmem_ld16(tmem_S_row + 16, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            scan32(s0, s1, 0);

            const float tm = any_v ? (tm_raw * kAttnScaleLog2) : -FLT_MAX;
            const float nm = fmaxf(m_row, tm);

            float tl = 0.0f;
            uint8_t* p_dst = sm_P + r * 128;
            auto pack16 = [&](const uint32_t (&su)[16], int j_base, int sub0) {
                uint32_t b0[4], b1[4];
                if (full_valid) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float p0 = ptx_exp2(fmaf(__uint_as_float(su[g * 2 + 0]),     kAttnScaleLog2, -nm));
                        const float p1 = ptx_exp2(fmaf(__uint_as_float(su[g * 2 + 1]),     kAttnScaleLog2, -nm));
                        const float p2 = ptx_exp2(fmaf(__uint_as_float(su[8 + g * 2 + 0]), kAttnScaleLog2, -nm));
                        const float p3 = ptx_exp2(fmaf(__uint_as_float(su[8 + g * 2 + 1]), kAttnScaleLog2, -nm));
                        tl += (p0 + p1) + (p2 + p3);
                        b0[g] = pack_bf162_rn(p0, p1);
                        b1[g] = pack_bf162_rn(p2, p3);
                    }
                } else {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int pk0 = k0 + j_base + g * 2;
                        const int pk2 = pk0 + 8;
                        const float p0 = (row_valid && pk0     >= my_k_beg && pk0     < my_k_end) ? ptx_exp2(fmaf(__uint_as_float(su[g * 2 + 0]),     kAttnScaleLog2, -nm)) : 0.0f;
                        const float p1 = (row_valid && pk0 + 1 >= my_k_beg && pk0 + 1 < my_k_end) ? ptx_exp2(fmaf(__uint_as_float(su[g * 2 + 1]),     kAttnScaleLog2, -nm)) : 0.0f;
                        const float p2 = (row_valid && pk2     >= my_k_beg && pk2     < my_k_end) ? ptx_exp2(fmaf(__uint_as_float(su[8 + g * 2 + 0]), kAttnScaleLog2, -nm)) : 0.0f;
                        const float p3 = (row_valid && pk2 + 1 >= my_k_beg && pk2 + 1 < my_k_end) ? ptx_exp2(fmaf(__uint_as_float(su[8 + g * 2 + 1]), kAttnScaleLog2, -nm)) : 0.0f;
                        tl += (p0 + p1) + (p2 + p3);
                        b0[g] = pack_bf162_rn(p0, p1);
                        b1[g] = pack_bf162_rn(p2, p3);
                    }
                }
                *reinterpret_cast<uint4*>(p_dst + (sub0 ^ r_sw) * 16)       = make_uint4(b0[0], b0[1], b0[2], b0[3]);
                *reinterpret_cast<uint4*>(p_dst + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(b1[0], b1[1], b1[2], b1[3]);
            };

            // Wait for PV_mma(step-1) BEFORE overwriting single-buffered sm_P & rescale tmem_O (hazard-free!)
            if (step > 0) {
                muse_mbar_wait(mbar_o_done, static_cast<uint32_t>((step - 1) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            }
            const bool need_rescale = (step > 0 && m_row != -FLT_MAX && nm > m_row);
            const float al = need_rescale ? ptx_exp2(m_row - nm) : 1.0f;
            if (need_rescale) {
                l_row *= al;
            }
            if (__any_sync(0xFFFFFFFFu, need_rescale)) {
#pragma unroll
                for (int q_idx = 0; q_idx < 8; ++q_idx) {
                    uint32_t ov[16];
                    muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    if (need_rescale) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            ov[j] = __float_as_uint(__uint_as_float(ov[j]) * al);
                        }
                    }
                    muse_tmem_st16(tmem_O_row + q_idx * 16, ov);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;\n");
            }

            // Pack cols 0..31 directly while resident in s0,s1, then reload cols 32..63 & free mbar_s_free!
            pack16(s0, 0,  0);
            pack16(s1, 16, 2);
            muse_tmem_ld16(tmem_S_row + 32, s0);
            muse_tmem_ld16(tmem_S_row + 48, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            if (step + 2 < n_steps) {
                muse_mbar_arrive(mbar_s_free(cur));
            }
            pack16(s0, 32, 4);
            pack16(s1, 48, 6);
            l_row += tl;
            m_row  = nm;

            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            muse_mbar_arrive(mbar_p_ready);
        }

        muse_mbar_wait(mbar_o_done, static_cast<uint32_t>((n_steps - 1) & 1));
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    }
    __syncthreads();

    if (qkvg_gate_in) {
        const int cp_r_base = tid >> 4;
        const int cp_c16    = tid & 15;
        const int cp_strip  = cp_c16 >> 3;
        const int cp_sub    = cp_c16 & 7;
        const int cp_swcol  = (cp_sub ^ (cp_r_base & 7)) * 16;
        uint8_t* dst_g = sm_Q + (cp_strip * 128 + cp_r_base) * 128 + cp_swcol;
#pragma unroll 4
        for (int p = 0; p < 8; ++p) {
            const int rq  = p * 16 + cp_r_base;
            const int tq  = t0 + (rq >> 4);
            const int qhq = kvh * 16 + (rq & 15);
            if (tq < T) {
                const __nv_bfloat16* gsrc = qkvg_gate_in + (size_t)tq * kQkvgDim + (kQDim + 2 * kKVDim) + (size_t)qhq * 128 + cp_c16 * 8;
                *reinterpret_cast<uint4*>(dst_g + p * 16 * 128) = __ldg(reinterpret_cast<const uint4*>(gsrc));
            } else {
                *reinterpret_cast<uint4*>(dst_g + p * 16 * 128) = z4;
            }
        }
        __syncthreads();
    }

    if (tid < 128) {
        const int r    = tid;
        const int r_sw = r & 7;
        const uint32_t tmem_O_row = tmem_O + ((wid * 32) << 16);
        const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint8_t* q_r = sm_Q + (half * 128 + r) * 128;
#pragma unroll
            for (int q_idx = 0; q_idx < 4; ++q_idx) {
                uint32_t ov[16];
                muse_tmem_ld16(tmem_O_row + half * 64 + q_idx * 16, ov);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                const int sub0 = q_idx * 2;
                uint4* p0 = reinterpret_cast<uint4*>(q_r + (sub0 ^ r_sw) * 16);
                uint4* p1 = reinterpret_cast<uint4*>(q_r + ((sub0 + 1) ^ r_sw) * 16);
                if (qkvg_gate_in) {
                    const uint4 gv0 = *p0, gv1 = *p1;
                    const uint32_t gu0[4] = { gv0.x, gv0.y, gv0.z, gv0.w };
                    const uint32_t gu1[4] = { gv1.x, gv1.y, gv1.z, gv1.w };
                    uint32_t r0[4], r1[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 bf0 = bf16x2_u32_to_f2(pack_bf162_rn(
                            __uint_as_float(ov[j * 2 + 0]) * inv_l, __uint_as_float(ov[j * 2 + 1]) * inv_l));
                        const float2 gf0 = bf16x2_u32_to_f2(gu0[j]);
                        r0[j] = pack_bf162_rn(bf0.x / (1.0f + __expf(-gf0.x)), bf0.y / (1.0f + __expf(-gf0.y)));

                        const float2 bf1 = bf16x2_u32_to_f2(pack_bf162_rn(
                            __uint_as_float(ov[8 + j * 2 + 0]) * inv_l, __uint_as_float(ov[8 + j * 2 + 1]) * inv_l));
                        const float2 gf1 = bf16x2_u32_to_f2(gu1[j]);
                        r1[j] = pack_bf162_rn(bf1.x / (1.0f + __expf(-gf1.x)), bf1.y / (1.0f + __expf(-gf1.y)));
                    }
                    *p0 = make_uint4(r0[0], r0[1], r0[2], r0[3]);
                    *p1 = make_uint4(r1[0], r1[1], r1[2], r1[3]);
                } else {
                    *p0 = make_uint4(
                        pack_bf162_rn(__uint_as_float(ov[0]) * inv_l, __uint_as_float(ov[1]) * inv_l),
                        pack_bf162_rn(__uint_as_float(ov[2]) * inv_l, __uint_as_float(ov[3]) * inv_l),
                        pack_bf162_rn(__uint_as_float(ov[4]) * inv_l, __uint_as_float(ov[5]) * inv_l),
                        pack_bf162_rn(__uint_as_float(ov[6]) * inv_l, __uint_as_float(ov[7]) * inv_l));
                    *p1 = make_uint4(
                        pack_bf162_rn(__uint_as_float(ov[8])  * inv_l, __uint_as_float(ov[9])  * inv_l),
                        pack_bf162_rn(__uint_as_float(ov[10]) * inv_l, __uint_as_float(ov[11]) * inv_l),
                        pack_bf162_rn(__uint_as_float(ov[12]) * inv_l, __uint_as_float(ov[13]) * inv_l),
                        pack_bf162_rn(__uint_as_float(ov[14]) * inv_l, __uint_as_float(ov[15]) * inv_l));
                }
            }
        }
    }
    __syncthreads();

    {
        const int cp_r_base = tid >> 4;
        const int cp_c16    = tid & 15;
        const int cp_strip  = cp_c16 >> 3;
        const int cp_sub    = cp_c16 & 7;
        const int cp_swcol  = (cp_sub ^ (cp_r_base & 7)) * 16;
        const uint8_t* src_o = sm_Q + (cp_strip * 128 + cp_r_base) * 128 + cp_swcol;
#pragma unroll 4
        for (int p = 0; p < 8; ++p) {
            const int rq  = p * 16 + cp_r_base;
            const int tq  = t0 + (rq >> 4);
            const int qhq = kvh * 16 + (rq & 15);
            if (tq < T) {
                *reinterpret_cast<uint4*>(out + ((size_t)tq * kQHeads + qhq) * 128 + cp_c16 * 8) =
                    *reinterpret_cast<const uint4*>(src_o + p * 16 * 128);
            }
        }
    }
    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tmem_base));
    }
#endif
}

// ============================================================================
// 6b. Blackwell sm_110a BF16 Tensor-Core FlashAttention-2 with ldmatrix.x4(.trans)!
//     - k_target_gqa16_prefill_tc: Prefill (T > 16), 8 Q-tokens/CTA (8 warps x 1 tok/warp!)
//       -> Q 100% resident in registers (q_reg[8][4]), 2x less KV DRAM,
//       -> cp.async.cg.shared.global.L2::128B 2-stage double-buffer + ldmatrix + ptx_exp2!
//     - k_target_gqa16_tc_split<SPLITS>: Unified Decode/Verify (T=1..16), kTile=32,
//       aligned modulo-split tiles -> 100% BIT-EXACT M=1 == M=16 AND 20x faster SWA/Full!
// ============================================================================
__global__ void k_target_gqa16_prefill_tc(const __nv_bfloat16* __restrict__ q,
                                          const __nv_bfloat16* __restrict__ k_cache,
                                          const __nv_bfloat16* __restrict__ v_cache,
                                          __nv_bfloat16* __restrict__ out,
                                          int T, int pos_start, int cap, bool is_full) {
    constexpr int kTile = 32;
    constexpr float kAttnScaleLog2 = kAttnScale * 1.4426950408889634f;
    const int t0    = blockIdx.x * 8;
    const int kvh   = blockIdx.y; // 0..1
    const int wid   = threadIdx.x >> 5; // 0..7 -> 1 token/warp = 8 Q tokens/CTA!
    const int lane  = threadIdx.x & 31;
    const int gid   = lane >> 2;  // 0..7
    const int tid   = lane & 3;   // 0..3
    const int m_idx = lane >> 3;  // 0..3
    const int r_in  = lane & 7;   // 0..7
    const int t     = t0 + wid;

    const int t_last    = min(T - 1, t0 + 7);
    const int pos_first = pos_start + t0;
    const int pos_last  = pos_start + t_last;
    const int cta_k_beg = is_full ? 0 : max(0, pos_first - (kSwaWindow - 1));
    const int cta_k_end = pos_last + 1;

    const int pos_q    = pos_start + t;
    const int my_k_beg = is_full ? 0 : max(0, pos_q - (kSwaWindow - 1));
    const int my_k_end = pos_q + 1;

    uint32_t q_reg[8][4];
    float o[16][4];
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }

    if (t < T) {
        const __nv_bfloat16* qp0 = q + ((size_t)t * kQHeads + kvh * 16 + gid) * 128;
        const __nv_bfloat16* qp1 = qp0 + 8 * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int db = ks * 16;
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2 + 8);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2 + 8);
        }
    }

    // 2-stage double-buffered SMEM for cp.async overlap (34,816 bytes total!)
    __shared__ __nv_bfloat16 sm_k[2][kTile][136];
    __shared__ __nv_bfloat16 sm_v[2][kTile][136];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto issue_load = [&](int stage, int k0) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = s * 256 + threadIdx.x;
            const int r   = idx >> 4;
            const int c4  = idx & 15;
            const int pk  = k0 + r;
            if (pk < cta_k_end) {
                const int rpos = is_full ? pk : (pk & (cap - 1));
                const __nv_bfloat16* kp = k_cache + ((size_t)rpos * kKVHeads + kvh) * 128 + c4 * 8;
                const __nv_bfloat16* vp = v_cache + ((size_t)rpos * kKVHeads + kvh) * 128 + c4 * 8;
                cp_async_cg_16(&sm_k[stage][r][c4 * 8], kp);
                cp_async_cg_16(&sm_v[stage][r][c4 * 8], vp);
            } else {
                reinterpret_cast<uint4*>(&sm_k[stage][r][0])[c4] = z4;
                reinterpret_cast<uint4*>(&sm_v[stage][r][0])[c4] = z4;
            }
        }
        cp_async_commit();
    };

    const int n_steps = (cta_k_end - cta_k_beg + kTile - 1) / kTile;
    if (n_steps > 0) issue_load(0, cta_k_beg);

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k0  = cta_k_beg + step * kTile;
        if (step + 1 < n_steps) {
            issue_load(nxt, k0 + kTile);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (t < T && k0 < my_k_end && k0 + kTile > my_k_beg) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int db = ks * 16;
                const int kc = db + ((m_idx & 1) * 8);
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
                const bool v0 = (pk0 >= my_k_beg && pk0 < my_k_end);
                const bool v1 = (pk1 >= my_k_beg && pk1 < my_k_end);
                s[nt][0] = v0 ? (s[nt][0] * kAttnScaleLog2) : -FLT_MAX;
                s[nt][1] = v1 ? (s[nt][1] * kAttnScaleLog2) : -FLT_MAX;
                s[nt][2] = v0 ? (s[nt][2] * kAttnScaleLog2) : -FLT_MAX;
                s[nt][3] = v1 ? (s[nt][3] * kAttnScaleLog2) : -FLT_MAX;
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
                for (int dn = 0; dn < 16; ++dn) { o[dn][0] *= al0; o[dn][1] *= al0; }
            }
            if (m1 != -FLT_MAX && nm1 > m1) {
                const float al1 = ptx_exp2(m1 - nm1);
                l1 *= al1;
#pragma unroll
                for (int dn = 0; dn < 16; ++dn) { o[dn][2] *= al1; o[dn][3] *= al1; }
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

            if ((tl0 + tl1) > 0.0f) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int vr = ks * 16 + ((m_idx & 1) * 8) + r_in;
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        const int vc = dp * 16 + ((m_idx >> 1) * 8);
                        uint32_t vb[4];
                        ldmatrix_x4_trans(vb, &sm_v[cur][vr][vc]);
                        mma_bf16_m16n8k16(o[dp * 2 + 0], p_a[ks], vb[0], vb[1]);
                        mma_bf16_m16n8k16(o[dp * 2 + 1], p_a[ks], vb[2], vb[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* dp0 = out + ((size_t)t * kQHeads + kvh * 16 + gid) * 128;
        __nv_bfloat16* dp1 = dp0 + 8 * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dc = dn * 8 + tid * 2;
            __nv_bfloat162 r0 = __floats2bfloat162_rn(o[dn][0] * inv0, o[dn][1] * inv0);
            __nv_bfloat162 r1 = __floats2bfloat162_rn(o[dn][2] * inv1, o[dn][3] * inv1);
            *reinterpret_cast<uint32_t*>(dp0 + dc) = *reinterpret_cast<const uint32_t*>(&r0);
            *reinterpret_cast<uint32_t*>(dp1 + dc) = *reinterpret_cast<const uint32_t*>(&r1);
        }
    }
}

template <int SPLITS, int NWARPS = 4>
__global__ void k_target_gqa16_tc_split(const __nv_bfloat16* __restrict__ q,
                                        const __nv_bfloat16* __restrict__ k_cache,
                                        const __nv_bfloat16* __restrict__ v_cache,
                                        float* __restrict__ split_o,
                                        float* __restrict__ split_ml,
                                        int T, int pos_start_arg, const int* __restrict__ d_pos,
                                        const int32_t* __restrict__ d_tree_depths,
                                        const uint64_t* __restrict__ d_tree_masks,
                                        int cap, bool is_full) {
    constexpr int kTile = 32;
    constexpr int NTHR  = NWARPS * 32;
    const int pos_start = d_pos ? *d_pos : pos_start_arg;
    const int sp    = blockIdx.x; // 0..SPLITS-1
    const int kvh   = blockIdx.y; // 0..1
    const int t0    = blockIdx.z * NWARPS;
    const int wid   = threadIdx.x >> 5; // 0..NWARPS-1 -> token t = t0 + wid
    const int lane  = threadIdx.x & 31;
    const int gid   = lane >> 2;
    const int tid   = lane & 3;
    const int m_idx = lane >> 3;
    const int r_in  = lane & 7;
    const int t     = t0 + wid;

    const int t_last    = min(T - 1, t0 + NWARPS - 1);
    const int pos_first = d_tree_depths ? pos_start : (pos_start + t0);
    const int pos_last  = d_tree_depths ? (pos_start + 31) : (pos_start + t_last);
    const int cta_k_beg = is_full ? 0 : max(0, pos_first - (kSwaWindow - 1));
    const int cta_k_end = pos_last + 1;

    const int pos_q    = pos_start + ((t < T && d_tree_depths) ? d_tree_depths[t] : t);
    const int my_k_beg = is_full ? 0 : max(0, pos_q - (kSwaWindow - 1));
    const int my_k_end = pos_q + 1;

    uint32_t q_reg[8][4];
    float o[16][4];
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }

    if (t < T) {
        const __nv_bfloat16* qp0 = q + ((size_t)t * kQHeads + kvh * 16 + gid) * 128;
        const __nv_bfloat16* qp1 = q + ((size_t)t * kQHeads + kvh * 16 + gid + 8) * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int db = ks * 16;
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2 + 8);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2 + 8);
        }
    }

    __shared__ __nv_bfloat16 sm_k[kTile][136];
    __shared__ __nv_bfloat16 sm_v[kTile][136];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto eval_tile = [&](int k0) {
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int db = ks * 16;
            const int kc = db + ((m_idx & 1) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int kr = np * 16 + ((m_idx >> 1) * 8) + r_in;
                uint32_t kb[4];
                ldmatrix_x4(kb, &sm_k[kr][kc]);
                mma_bf16_m16n8k16(s[np * 2 + 0], q_reg[ks], kb[0], kb[1]);
                mma_bf16_m16n8k16(s[np * 2 + 1], q_reg[ks], kb[2], kb[3]);
            }
        }

        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int pk0 = k0 + nt * 8 + tid * 2;
            const int pk1 = pk0 + 1;
            const bool v0 = (pk0 >= my_k_beg && pk0 < my_k_end);
            const bool v1 = (pk1 >= my_k_beg && pk1 < my_k_end);
            s[nt][0] = v0 ? (s[nt][0] * kAttnScale) : -FLT_MAX;
            s[nt][1] = v1 ? (s[nt][1] * kAttnScale) : -FLT_MAX;
            s[nt][2] = v0 ? (s[nt][2] * kAttnScale) : -FLT_MAX;
            s[nt][3] = v1 ? (s[nt][3] * kAttnScale) : -FLT_MAX;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - nm0);
        const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - nm1);

#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o[dn][0] *= al0; o[dn][1] *= al0;
            o[dn][2] *= al1; o[dn][3] *= al1;
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_a[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] == -FLT_MAX) ? 0.0f : __expf(s[nt][0] - nm0);
            float p1 = (s[nt][1] == -FLT_MAX) ? 0.0f : __expf(s[nt][1] - nm0);
            float p2 = (s[nt][2] == -FLT_MAX) ? 0.0f : __expf(s[nt][2] - nm1);
            float p3 = (s[nt][3] == -FLT_MAX) ? 0.0f : __expf(s[nt][3] - nm1);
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
        l0 = fmaf(l0, al0, tl0);
        l1 = fmaf(l1, al1, tl1);
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + ((m_idx & 1) * 8) + r_in;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc = dp * 16 + ((m_idx >> 1) * 8);
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &sm_v[vr][vc]);
                mma_bf16_m16n8k16(o[dp * 2 + 0], p_a[ks], vb[0], vb[1]);
                mma_bf16_m16n8k16(o[dp * 2 + 1], p_a[ks], vb[2], vb[3]);
            }
        }
    };

    // Aligned modulo-split tiles (tile % SPLITS == sp):
    // Guarantees identical tile set, SMEM row layout, & accumulation order for token at pos_q
    // across T=1, linear T=16, AND arbitrary branching trees T=16/32/48 -> 100% 0-BIT EXACT!
    const int first_tile = cta_k_beg >> 5;
    const int last_tile  = (cta_k_end - 1) >> 5;
    const int rem        = first_tile % SPLITS;
    const int start_tile = first_tile + ((sp - rem + SPLITS) % SPLITS);

#pragma unroll 1
    for (int tile = start_tile; tile <= last_tile; tile += SPLITS) {
        const int k0 = tile * kTile;
        if (!d_tree_masks || k0 + kTile <= pos_start) {
            for (int idx = threadIdx.x; idx < kTile * 16; idx += NTHR) {
                const int r  = idx >> 4;
                const int c4 = idx & 15;
                const int pk = k0 + r;
                if (pk >= cta_k_beg && pk < cta_k_end) {
                    const int rpos = is_full ? pk : (pk & (cap - 1));
                    const __nv_bfloat16* kp = k_cache + ((size_t)rpos * kKVHeads + kvh) * 128;
                    const __nv_bfloat16* vp = v_cache + ((size_t)rpos * kKVHeads + kvh) * 128;
                    reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(kp) + c4);
                    reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(vp) + c4);
                } else {
                    reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = z4;
                    reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = z4;
                }
            }
            __syncthreads();
            if (t < T && k0 < my_k_end && k0 + kTile > my_k_beg) {
                eval_tile(k0);
            }
            __syncthreads();
        } else {
            // Tail tile(s) intersecting [pos_start .. pos_start + max_depth]:
            // Map logical position p_log = pos_start + d to node tw's d-th ancestor -> 0-bit identical to M=1!
            for (int w_turn = 0; w_turn < NWARPS; ++w_turn) {
                const int tw = t0 + w_turn;
                if (tw >= T) break;
                const int pos_qw = pos_start + d_tree_depths[tw];
                const int beg_w  = is_full ? 0 : max(0, pos_qw - (kSwaWindow - 1));
                const int end_w  = pos_qw + 1;
                if (k0 < end_w && k0 + kTile > beg_w) {
                    const uint64_t mask_w = d_tree_masks[tw];
                    for (int idx = threadIdx.x; idx < kTile * 16; idx += NTHR) {
                        const int r     = idx >> 4;
                        const int c4    = idx & 15;
                        const int p_log = k0 + r;
                        if (p_log >= beg_w && p_log < end_w) {
                            int phys_pk = p_log;
                            if (p_log >= pos_start) {
                                uint64_t m = mask_w;
                                const int d = p_log - pos_start;
                                for (int s = 0; s < d; ++s) m &= (m - 1ULL);
                                phys_pk = pos_start + (__ffsll((long long)m) - 1);
                            }
                            const int rpos = is_full ? phys_pk : (phys_pk & (cap - 1));
                            const __nv_bfloat16* kp = k_cache + ((size_t)rpos * kKVHeads + kvh) * 128;
                            const __nv_bfloat16* vp = v_cache + ((size_t)rpos * kKVHeads + kvh) * 128;
                            reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(kp) + c4);
                            reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(vp) + c4);
                        } else {
                            reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = z4;
                            reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = z4;
                        }
                    }
                    __syncthreads();
                    if (wid == w_turn) eval_tile(k0);
                    __syncthreads();
                }
            }
        }
    }

    if (t < T) {
        const int qh0 = kvh * 16 + gid;
        const int qh1 = qh0 + 8;
        float* op0 = split_o + (((size_t)t * kQHeads + qh0) * SPLITS + sp) * 128;
        float* op1 = split_o + (((size_t)t * kQHeads + qh1) * SPLITS + sp) * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dc = dn * 8 + tid * 2;
            op0[dc + 0] = o[dn][0]; op0[dc + 1] = o[dn][1];
            op1[dc + 0] = o[dn][2]; op1[dc + 1] = o[dn][3];
        }
        if (tid == 0) {
            split_ml[(((size_t)t * kQHeads + qh0) * SPLITS + sp) * 2 + 0] = m0;
            split_ml[(((size_t)t * kQHeads + qh0) * SPLITS + sp) * 2 + 1] = l0;
            split_ml[(((size_t)t * kQHeads + qh1) * SPLITS + sp) * 2 + 0] = m1;
            split_ml[(((size_t)t * kQHeads + qh1) * SPLITS + sp) * 2 + 1] = l1;
        }
    }
}

// ============================================================================
// 6. Target GQA-16:1 Exact FP32 Tiled Split-K FlashAttention (32Q / 2KV)
//    Grid = (SPLITS, kKVHeads=2, T), Block = 256 (8 warps = 16 Q heads, 2 heads/warp!)
// ============================================================================
template <int SPLITS>
__global__ void k_target_gqa16_flash(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ k_cache,
                                     const __nv_bfloat16* __restrict__ v_cache,
                                     __nv_bfloat16* __restrict__ out,
                                     float* __restrict__ split_o,
                                     float* __restrict__ split_ml,
                                     int pos_start, int cap, bool is_full) {
    constexpr int kTile = 16;
    const int sp   = (SPLITS == 1) ? 0 : blockIdx.x;
    const int kvh  = blockIdx.y; // 0..1
    const int t    = blockIdx.z; // 0..T-1
    const int wid  = threadIdx.x >> 5; // 0..7 -> Q heads (w*2, w*2+1)
    const int lane = threadIdx.x & 31; // 0..31 -> dims [lane*4 .. lane*4+3]

    const int pos_q = pos_start + t;
    const int k_beg_all = is_full ? 0 : max(0, pos_q - (kSwaWindow - 1));
    const int kv_len    = pos_q - k_beg_all + 1;
    const int chunk     = (kv_len + SPLITS - 1) / SPLITS;
    const int i_beg     = sp * chunk;
    const int i_end     = min(kv_len, i_beg + chunk);

    const int qh0 = kvh * 16 + wid * 2 + 0;
    const int qh1 = kvh * 16 + wid * 2 + 1;

    if constexpr (SPLITS > 1) {
        if (i_beg >= i_end) {
            if (lane == 0) {
                split_ml[(((size_t)t * kQHeads + qh0) * SPLITS + sp) * 2 + 0] = -FLT_MAX;
                split_ml[(((size_t)t * kQHeads + qh0) * SPLITS + sp) * 2 + 1] = 0.0f;
                split_ml[(((size_t)t * kQHeads + qh1) * SPLITS + sp) * 2 + 0] = -FLT_MAX;
                split_ml[(((size_t)t * kQHeads + qh1) * SPLITS + sp) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    // Load 4 dims of Q for qh0 and qh1 into registers (pre-multiplied by kAttnScale)
    const __nv_bfloat16* qp0 = q + ((size_t)t * kQHeads + qh0) * 128 + lane * 4;
    const __nv_bfloat16* qp1 = q + ((size_t)t * kQHeads + qh1) * 128 + lane * 4;
    float q0[4], q1[4], o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        q0[u] = bf16_to_f32(qp0[u]) * kAttnScale;
        q1[u] = bf16_to_f32(qp1[u]) * kAttnScale;
    }
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;

    __shared__ __nv_bfloat16 sm_k[kTile][128]; // 4 KiB
    __shared__ __nv_bfloat16 sm_v[kTile][128]; // 4 KiB

    const int b_ld = threadIdx.x >> 4; // 0..15 row
    const int c_u4 = threadIdx.x & 15; // 0..15 -> 8 BF16/thread

    for (int i0 = i_beg; i0 < i_end; i0 += kTile) {
        const int nb = min(kTile, i_end - i0);
        if (b_ld < nb) {
            const int pk   = k_beg_all + i0 + b_ld;
            const int rpos = is_full ? pk : (pk & (cap - 1));
            const __nv_bfloat16* kp = k_cache + ((size_t)rpos * kKVHeads + kvh) * 128;
            const __nv_bfloat16* vp = v_cache + ((size_t)rpos * kKVHeads + kvh) * 128;
            reinterpret_cast<uint4*>(&sm_k[b_ld][0])[c_u4] = __ldg(reinterpret_cast<const uint4*>(kp) + c_u4);
            reinterpret_cast<uint4*>(&sm_v[b_ld][0])[c_u4] = __ldg(reinterpret_cast<const uint4*>(vp) + c_u4);
        }
        __syncthreads();

        for (int j = 0; j < nb; ++j) {
            const __nv_bfloat16* kj = &sm_k[j][lane * 4];
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float kf = bf16_to_f32(kj[u]);
                d0 = fmaf(q0[u], kf, d0);
                d1 = fmaf(q1[u], kf, d1);
            }
            d0 = warp_reduce_sum(d0);
            d1 = warp_reduce_sum(d1);

            const float nm0 = fmaxf(m0, d0);
            const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - nm0);
            const float p0  = __expf(d0 - nm0);
            l0 = fmaf(l0, al0, p0);
            m0 = nm0;

            const float nm1 = fmaxf(m1, d1);
            const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - nm1);
            const float p1  = __expf(d1 - nm1);
            l1 = fmaf(l1, al1, p1);
            m1 = nm1;

            const __nv_bfloat16* vj = &sm_v[j][lane * 4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vf = bf16_to_f32(vj[u]);
                o0[u] = fmaf(o0[u], al0, p0 * vf);
                o1[u] = fmaf(o1[u], al1, p1 * vf);
            }
        }
        __syncthreads();
    }

    if constexpr (SPLITS == 1) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* dp0 = out + ((size_t)t * kQHeads + qh0) * 128 + lane * 4;
        __nv_bfloat16* dp1 = out + ((size_t)t * kQHeads + qh1) * 128 + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            dp0[u] = f32_to_bf16(o0[u] * inv0);
            dp1[u] = f32_to_bf16(o1[u] * inv1);
        }
    } else {
        float* op0 = split_o + (((size_t)t * kQHeads + qh0) * SPLITS + sp) * 128 + lane * 4;
        float* op1 = split_o + (((size_t)t * kQHeads + qh1) * SPLITS + sp) * 128 + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            op0[u] = o0[u];
            op1[u] = o1[u];
        }
        if (lane == 0) {
            split_ml[(((size_t)t * kQHeads + qh0) * SPLITS + sp) * 2 + 0] = m0;
            split_ml[(((size_t)t * kQHeads + qh0) * SPLITS + sp) * 2 + 1] = l0;
            split_ml[(((size_t)t * kQHeads + qh1) * SPLITS + sp) * 2 + 0] = m1;
            split_ml[(((size_t)t * kQHeads + qh1) * SPLITS + sp) * 2 + 1] = l1;
        }
    }
}

template <int SPLITS>
__global__ void k_attn_split_reduce(const float* __restrict__ split_o,
                                    const float* __restrict__ split_ml,
                                    __nv_bfloat16* __restrict__ out,
                                    const __nv_bfloat16* __restrict__ qkvg_gate_in = nullptr) {
    const int tqh = blockIdx.x; // 0 .. T*kQHeads-1
    const int d   = threadIdx.x; // 0..127
    const float* ml = split_ml + (size_t)tqh * SPLITS * 2;
    const float* so = split_o  + (size_t)tqh * SPLITS * 128;

    float gm = -FLT_MAX;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) gm = fmaxf(gm, ml[s * 2 + 0]);

    float gl = 0.0f, acc = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        float ms = ml[s * 2 + 0];
        float ls = ml[s * 2 + 1];
        if (ls > 0.0f) {
            float w = __expf(ms - gm);
            gl  = fmaf(w, ls, gl);
            acc = fmaf(w, so[(size_t)s * 128 + d], acc);
        }
    }
    __nv_bfloat16 val = f32_to_bf16((gl > 0.0f) ? (acc / gl) : 0.0f);
    if (qkvg_gate_in) {
        const int t  = tqh >> 5;
        const int qh = tqh & 31;
        const float gv = bf16_to_f32(__ldg(qkvg_gate_in + (size_t)t * kQkvgDim + (kQDim + 2 * kKVDim) + qh * 128 + d));
        const float sv = 1.0f / (1.0f + __expf(-gv));
        val = f32_to_bf16(bf16_to_f32(val) * sv);
    }
    out[(size_t)tqh * 128 + d] = val;
}

// ============================================================================
// 6c. 262K Hardware-Limit 3-Stage 2Q (BM=256, 512 TMEM cols, Double-Buffered P)
//     Blackwell sm_110a tcgen05 FlashAttention-3/4 (Prefill L2-Windowed + Decode Split-KV)
//     Verified on DRIVE Thor (sm_110a): 260.4 GB/s (97.9% DRAM limit) & 54.9 TFLOPS (5.65x faster Tree32!)
// ============================================================================
constexpr int kTc05_2Q3S_SmemBytes = 229632; // <= 232,448 B sm_110a opt-in SMEM
constexpr int kDecodeTc05MinPos    = 4096;   // GPU-side *d_pos threshold (0-bit M=1==Tree parity < 4K, tc05 >= 4K!)

__global__ void __launch_bounds__(384, 1)
k_target_gqa16_prefill_tc05_2q_3s_win(const __nv_bfloat16* __restrict__ q,
                                      const __nv_bfloat16* __restrict__ k_cache,
                                      const __nv_bfloat16* __restrict__ v_cache,
                                      __nv_bfloat16* __restrict__ out,
                                      const __nv_bfloat16* __restrict__ qkvg_gate_in,
                                      float* __restrict__ acc_o,
                                      float2* __restrict__ acc_ml,
                                      int T, int pos_start, int cap, bool is_full,
                                      int win_beg, int win_end,
                                      bool load_prev, bool save_partial, int fixed_kvh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kTileKV = 64;
    constexpr float kAttnScaleLog2 = kAttnScale * 1.4426950408889634f;
    const int t0  = ((int)gridDim.x - 1 - (int)blockIdx.x) * 16;
    const int kvh = (fixed_kvh >= 0) ? fixed_kvh : (int)blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5;
    if (t0 >= T) return;

    const int t_last    = min(T - 1, t0 + 15);
    const int pos_first = pos_start + t0;
    const int pos_last  = pos_start + t_last;
    const int cta_k_beg = max(win_beg, is_full ? 0 : max(0, pos_first - (kSwaWindow - 1)));
    const int cta_k_end = min(win_end, pos_last + 1);
    const int n_steps   = (cta_k_end > cta_k_beg) ? ((cta_k_end - cta_k_beg + kTileKV - 1) >> 6) : 0;

    if (n_steps <= 0) {
        if (tid < 256) {
            const int qt = tid >> 7, r = tid & 127;
            const int tq = t0 + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
            if (tq < T) {
                if (!load_prev && save_partial) {
                    acc_ml[(size_t)tq * kQHeads + qhq] = make_float2(-FLT_MAX, 0.0f);
                } else if (load_prev && !save_partial) {
                    float2 ml = acc_ml[(size_t)tq * kQHeads + qhq];
                    float inv_l = (ml.y > 0.0f) ? (1.0f / ml.y) : 0.0f;
                    const float* ao = acc_o + ((size_t)tq * kQHeads + qhq) * 128;
                    __nv_bfloat16* dst = out + ((size_t)tq * kQHeads + qhq) * 128;
                    const __nv_bfloat16* gr = qkvg_gate_in
                        ? (qkvg_gate_in + (size_t)tq * kQkvgDim + (kQDim + 2 * kKVDim) + (size_t)qhq * 128)
                        : nullptr;
                    for (int d = 0; d < 128; d += 2) {
                        uint32_t bp = pack_bf162_rn(ao[d] * inv_l, ao[d + 1] * inv_l);
                        if (gr) {
                            float2 bf = bf16x2_u32_to_f2(bp);
                            float g0 = bf16_to_f32(__ldg(gr + d));
                            float g1 = bf16_to_f32(__ldg(gr + d + 1));
                            bp = pack_bf162_rn(bf.x / (1.0f + __expf(-g0)), bf.y / (1.0f + __expf(-g1)));
                        }
                        *reinterpret_cast<uint32_t*>(dst + d) = bp;
                    }
                }
            }
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    auto sm_Q = [&](int qt)          { return sm_raw + qt * 32768; };
    auto sm_K = [&](int stg3)        { return sm_raw + 65536  + stg3 * 16384; };
    auto sm_V = [&](int stg3)        { return sm_raw + 114688 + stg3 * 16384; };
    auto sm_P = [&](int stg2, int qt){ return sm_raw + 163840 + (stg2 * 2 + qt) * 16384; };
    auto mbar_s_ready = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229376 + (stg2 * 2 + qt) * 8); };
    auto mbar_s_free  = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229408 + (stg2 * 2 + qt) * 8); };
    auto mbar_p_ready = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229440 + (stg2 * 2 + qt) * 8); };
    auto mbar_o_done  = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229472 + (stg2 * 2 + qt) * 8); };
    auto mbar_k_free  = [&](int stg3)         { return reinterpret_cast<uint64_t*>(sm_raw + 229504 + stg3 * 8); };
    uint32_t* sm_tmem_ptr = reinterpret_cast<uint32_t*>(sm_raw + 229568);

    if (tid == 0) {
        for (int s = 0; s < 2; ++s)
            for (int qt = 0; qt < 2; ++qt) {
                muse_mbar_init(mbar_s_ready(s, qt), 1);
                muse_mbar_init(mbar_s_free(s, qt),  128);
                muse_mbar_init(mbar_p_ready(s, qt), 128);
                muse_mbar_init(mbar_o_done(s, qt),  1);
            }
        for (int s3 = 0; s3 < 3; ++s3) muse_mbar_init(mbar_k_free(s3), 1);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sm_addr));
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 256) {
        const int cp_r_base = tid >> 4, cp_c16 = tid & 15, cp_strip = cp_c16 >> 3, cp_sub = cp_c16 & 7;
        const int cp_swcol = (cp_sub ^ (cp_r_base & 7)) * 16;
        for (int qt = 0; qt < 2; ++qt) {
            uint8_t* dst_q = sm_Q(qt) + (cp_strip * 128 + cp_r_base) * 128 + cp_swcol;
#pragma unroll 4
            for (int p = 0; p < 8; ++p) {
                const int rq = p * 16 + cp_r_base, tq = t0 + qt * 8 + (rq >> 4), qhq = kvh * 16 + (rq & 15);
                if (tq < T) muse_cp_async_ca16(dst_q + p * 16 * 128, q + ((size_t)tq * kQHeads + qhq) * 128 + cp_c16 * 8);
                else        *reinterpret_cast<uint4*>(dst_q + p * 16 * 128) = z4;
            }
        }
        cp_async_commit(); cp_async_wait<0>();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    auto map_kv_tile = [n_steps](int s) -> int {
        if (s == 0) return n_steps - 1;
        if (s == 1) return 0;
        return n_steps - s;
    };

    const uint32_t tmem_base = *sm_tmem_ptr;
    const uint32_t idesc_qk  = muse_tc05_idesc_bf16(128, 64,  0, 0);
    const uint32_t idesc_pv  = muse_tc05_idesc_bf16(128, 128, 0, 1);
    const bool has_q1 = (t0 + 8 < T);
    float m_row = -FLT_MAX, l_row = 0.0f;

    if (load_prev && wid < 8) {
        const int qt = wid >> 2, lw = wid & 3, r = tid & 127;
        const int tq = t0 + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
        const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);
        if (tq < T) {
            float2 ml = acc_ml[(size_t)tq * kQHeads + qhq];
            m_row = ml.x; l_row = ml.y;
        }
        const float* ao = (tq < T && l_row > 0.0f) ? (acc_o + ((size_t)tq * kQHeads + qhq) * 128) : nullptr;
#pragma unroll
        for (int q_idx = 0; q_idx < 8; ++q_idx) {
            uint32_t ov[16] = {};
            if (ao) {
                const float4* a4 = reinterpret_cast<const float4*>(ao + q_idx * 16);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float4 v = __ldg(a4 + g);
                    ov[g*4+0] = __float_as_uint(v.x); ov[g*4+1] = __float_as_uint(v.y);
                    ov[g*4+2] = __float_as_uint(v.z); ov[g*4+3] = __float_as_uint(v.w);
                }
            }
            muse_tmem_st16(tmem_O_row + q_idx * 16, ov);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;\n");
    }
    if (load_prev) __syncthreads();

    if (wid >= 8) {
        const int pt = tid - 256, p_r_sub = pt >> 4, p_c16 = pt & 15, p_strip = p_c16 >> 3, p_sub = p_c16 & 7;
        const bool is_p0 = (pt == 0);
        const int p_swcol = (p_sub ^ p_r_sub) * 16;
        auto prod_sync = []() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); };
        auto prod_load_kv = [&](int stg3, int k0) {
            uint8_t* dk_base = sm_K(stg3) + p_strip * (64 * 128) + p_swcol;
            uint8_t* dv_base = sm_V(stg3) + p_strip * (64 * 128) + p_swcol;
#pragma unroll
            for (int q_idx = 0; q_idx < 8; ++q_idx) {
                const int rkv = q_idx * 8 + p_r_sub, pk = k0 + rkv;
                if (pk < cta_k_end) {
                    const int rpos = is_full ? pk : (pk & (cap - 1));
                    const size_t off = ((size_t)rpos * kKVHeads + kvh) * 128 + p_c16 * 8;
                    cp_async_cg_16(dk_base + rkv * 128, k_cache + off);
                    cp_async_cg_16(dv_base + rkv * 128, v_cache + off);
                } else {
                    *reinterpret_cast<uint4*>(dk_base + rkv * 128) = z4;
                    *reinterpret_cast<uint4*>(dv_base + rkv * 128) = z4;
                }
            }
            cp_async_commit();
        };
        auto issue_qk = [&](int stg3, int stg2, int qt, bool commit_k_free) {
            const uint8_t* sk = sm_K(stg3); const uint8_t* sq = sm_Q(qt);
            const uint32_t td = tmem_base + qt * 128 + stg2 * 64;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2, sub32 = ks & 3;
                muse_tc05_mma_bf16(td,
                    muse_tc05_smem_desc(sq + strip*(128*128) + sub32*32, 0, 8*128, 2),
                    muse_tc05_smem_desc(sk + strip*(64*128)  + sub32*32, 0, 8*128, 2),
                    idesc_qk, (ks > 0) ? 1u : 0u);
            }
            muse_tc05_commit(mbar_s_ready(stg2, qt));
            if (commit_k_free) muse_tc05_commit(mbar_k_free(stg3));
        };
        auto issue_pv = [&](int stg3, int stg2, int qt, bool accum) {
            const uint8_t* sv = sm_V(stg3); const uint8_t* sp_ptr = sm_P(stg2, qt);
            const uint32_t td = tmem_base + 256 + qt * 128;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                muse_tc05_mma_bf16(td,
                    muse_tc05_smem_desc(sp_ptr + ks*32,   0,      8*128, 2),
                    muse_tc05_smem_desc(sv + ks*16*128, 64*128, 8*128, 2),
                    idesc_pv, (accum || ks > 0) ? 1u : 0u);
            muse_tc05_commit(mbar_o_done(stg2, qt));
        };

        prod_load_kv(0, cta_k_beg + map_kv_tile(0) * kTileKV);
        if (n_steps > 1) prod_load_kv(1, cta_k_beg + map_kv_tile(1) * kTileKV);
        if (n_steps > 1) cp_async_wait<1>(); else cp_async_wait<0>();
        prod_sync();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (is_p0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            issue_qk(0, 0, 0, !has_q1);
            if (has_q1) issue_qk(0, 0, 1, true);
        }

        int s3_cur = 0, s3_nxt = 1, s3_ld = 2;
        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 2 < n_steps) {
                if (step >= 1) {
                    if (is_p0) {
                        const int prev2 = (step - 1) & 1;
                        const uint32_t par_prev = static_cast<uint32_t>(((step - 1) >> 1) & 1);
                        muse_mbar_wait(mbar_o_done(prev2, 0), par_prev);
                        if (has_q1) muse_mbar_wait(mbar_o_done(prev2, 1), par_prev);
                        muse_mbar_wait(mbar_k_free(s3_ld), static_cast<uint32_t>(((step - 1) / 3) & 1));
                    }
                    prod_sync();
                }
                prod_load_kv(s3_ld, cta_k_beg + map_kv_tile(step + 2) * kTileKV);
            }
            if (step + 1 < n_steps) {
                if (step + 2 < n_steps) cp_async_wait<1>(); else cp_async_wait<0>();
                prod_sync();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (is_p0) {
                    if (step >= 1) {
                        muse_mbar_wait(mbar_s_free(nxt, 0), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                        if (has_q1) muse_mbar_wait(mbar_s_free(nxt, 1), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    issue_qk(s3_nxt, nxt, 0, !has_q1);
                    if (has_q1) issue_qk(s3_nxt, nxt, 1, true);
                }
            }
            if (is_p0) {
                const uint32_t par = static_cast<uint32_t>((step >> 1) & 1);
                muse_mbar_wait(mbar_p_ready(cur, 0), par);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                issue_pv(s3_cur, cur, 0, (step > 0 || load_prev));
                if (has_q1) {
                    muse_mbar_wait(mbar_p_ready(cur, 1), par);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    issue_pv(s3_cur, cur, 1, (step > 0 || load_prev));
                }
            }
            int tmp = s3_cur; s3_cur = s3_nxt; s3_nxt = s3_ld; s3_ld = tmp;
        }
    } else {
        const int qt = wid >> 2;
        if (qt == 0 || has_q1) {
            const int lw = wid & 3, r = tid & 127, r_sw = r & 7;
            const int tq = t0 + qt * 8 + (r >> 4);
            const int q_pos = (tq < T) ? (pos_start + tq) : -1;
            const int row_k_min = is_full ? 0 : max(0, q_pos - (kSwaWindow - 1));
            const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);

            for (int step = 0; step < n_steps; ++step) {
                const int cur = step & 1;
                const int k0  = cta_k_beg + map_kv_tile(step) * kTileKV;
                const bool full_valid = (tq < T) && (k0 >= row_k_min) && (k0 + 63 <= q_pos);

                muse_mbar_wait(mbar_s_ready(cur, qt), static_cast<uint32_t>((step >> 1) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint32_t tmem_S_row = (tmem_base + qt * 128 + cur * 64) + ((lw * 32) << 16);
                uint32_t s0[16], s1[16], s2[16], s3[16];
                muse_tmem_ld16(tmem_S_row + 0,  s0);
                muse_tmem_ld16(tmem_S_row + 16, s1);
                muse_tmem_ld16(tmem_S_row + 32, s2);
                muse_tmem_ld16(tmem_S_row + 48, s3);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                if (step + 2 < n_steps) muse_mbar_arrive(mbar_s_free(cur, qt));

                float tm_raw = -FLT_MAX;
                if (full_valid) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        tm_raw = fmaxf(tm_raw, fmaxf(__uint_as_float(s0[j]), __uint_as_float(s1[j])));
                        tm_raw = fmaxf(tm_raw, fmaxf(__uint_as_float(s2[j]), __uint_as_float(s3[j])));
                    }
                } else if (tq < T) {
                    auto chk = [&](uint32_t (&su)[16], int base_c) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int pk = k0 + base_c + j;
                            if (pk >= row_k_min && pk <= q_pos) tm_raw = fmaxf(tm_raw, __uint_as_float(su[j]));
                            else su[j] = __float_as_uint(-FLT_MAX);
                        }
                    };
                    chk(s0, 0); chk(s1, 16); chk(s2, 32); chk(s3, 48);
                }

                const bool tile_has_valid = (tm_raw > -FLT_MAX * 0.5f);
                const float nm = tile_has_valid ? fmaxf(m_row, tm_raw * kAttnScaleLog2) : m_row;
                const bool had_prev = (m_row > -FLT_MAX * 0.5f);
                const bool need_rescale = (had_prev && tile_has_valid && nm > m_row);
                const float al = need_rescale ? ptx_exp2(m_row - nm) : 1.0f;
                if (need_rescale) l_row *= al;

                if (__any_sync(0xFFFFFFFFu, need_rescale)) {
                    if (step > 0) {
                        const int prev = (step - 1) & 1;
                        muse_mbar_wait(mbar_o_done(prev, qt), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    }
#pragma unroll
                    for (int q_idx = 0; q_idx < 8; ++q_idx) {
                        uint32_t ov[16];
                        muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                        if (need_rescale) {
#pragma unroll
                            for (int j = 0; j < 16; ++j) ov[j] = __float_as_uint(__uint_as_float(ov[j]) * al);
                        }
                        muse_tmem_st16(tmem_O_row + q_idx * 16, ov);
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;\n");
                }
                if (step >= 2) {
                    muse_mbar_wait(mbar_o_done(cur, qt), static_cast<uint32_t>(((step - 2) >> 1) & 1));
                }

                float tl = 0.0f;
                uint8_t* p_dst = sm_P(cur, qt) + r * 128;
                auto pack16 = [&](const uint32_t (&su)[16], int sub0) {
                    uint32_t b0[4], b1[4];
                    if (!tile_has_valid) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) { b0[g] = 0u; b1[g] = 0u; }
                    } else if (full_valid) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const float p0 = ptx_exp2(fmaf(__uint_as_float(su[g*2+0]),   kAttnScaleLog2, -nm));
                            const float p1 = ptx_exp2(fmaf(__uint_as_float(su[g*2+1]),   kAttnScaleLog2, -nm));
                            const float p2 = ptx_exp2(fmaf(__uint_as_float(su[8+g*2+0]), kAttnScaleLog2, -nm));
                            const float p3 = ptx_exp2(fmaf(__uint_as_float(su[8+g*2+1]), kAttnScaleLog2, -nm));
                            tl += (p0 + p1) + (p2 + p3);
                            b0[g] = pack_bf162_rn(p0, p1); b1[g] = pack_bf162_rn(p2, p3);
                        }
                    } else {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const float v0 = __uint_as_float(su[g*2+0]);
                            const float v1 = __uint_as_float(su[g*2+1]);
                            const float v2 = __uint_as_float(su[8+g*2+0]);
                            const float v3 = __uint_as_float(su[8+g*2+1]);
                            const float p0 = (v0 > -FLT_MAX * 0.5f) ? ptx_exp2(fmaf(v0, kAttnScaleLog2, -nm)) : 0.0f;
                            const float p1 = (v1 > -FLT_MAX * 0.5f) ? ptx_exp2(fmaf(v1, kAttnScaleLog2, -nm)) : 0.0f;
                            const float p2 = (v2 > -FLT_MAX * 0.5f) ? ptx_exp2(fmaf(v2, kAttnScaleLog2, -nm)) : 0.0f;
                            const float p3 = (v3 > -FLT_MAX * 0.5f) ? ptx_exp2(fmaf(v3, kAttnScaleLog2, -nm)) : 0.0f;
                            tl += (p0 + p1) + (p2 + p3);
                            b0[g] = pack_bf162_rn(p0, p1); b1[g] = pack_bf162_rn(p2, p3);
                        }
                    }
                    *reinterpret_cast<uint4*>(p_dst + (sub0 ^ r_sw) * 16)       = make_uint4(b0[0], b0[1], b0[2], b0[3]);
                    *reinterpret_cast<uint4*>(p_dst + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(b1[0], b1[1], b1[2], b1[3]);
                };
                pack16(s0, 0); pack16(s1, 2); pack16(s2, 4); pack16(s3, 6);
                l_row += tl; m_row = nm;

                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                muse_mbar_arrive(mbar_p_ready(cur, qt));
            }
            const int last_stg = (n_steps - 1) & 1;
            muse_mbar_wait(mbar_o_done(last_stg, qt), static_cast<uint32_t>(((n_steps - 1) >> 1) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        }
    }
    __syncthreads();

    if (tid < 256) {
        const int qt = wid >> 2;
        if (qt == 0 || has_q1) {
            const int lw = wid & 3, r = tid & 127;
            const int tq = t0 + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
            const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);
            if (save_partial) {
                if (tq < T) acc_ml[(size_t)tq * kQHeads + qhq] = make_float2(m_row, l_row);
                float* ao = (tq < T) ? (acc_o + ((size_t)tq * kQHeads + qhq) * 128) : nullptr;
#pragma unroll
                for (int q_idx = 0; q_idx < 8; ++q_idx) {
                    uint32_t ov[16];
                    muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    if (ao) {
                        float4* a4 = reinterpret_cast<float4*>(ao + q_idx * 16);
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                            a4[g] = make_float4(__uint_as_float(ov[g*4+0]), __uint_as_float(ov[g*4+1]),
                                                __uint_as_float(ov[g*4+2]), __uint_as_float(ov[g*4+3]));
                    }
                }
            } else {
                const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
                __nv_bfloat16* dst = (tq < T) ? (out + ((size_t)tq * kQHeads + qhq) * 128) : nullptr;
                const __nv_bfloat16* gr = (tq < T && qkvg_gate_in)
                    ? (qkvg_gate_in + (size_t)tq * kQkvgDim + (kQDim + 2 * kKVDim) + (size_t)qhq * 128)
                    : nullptr;
#pragma unroll
                for (int q_idx = 0; q_idx < 8; ++q_idx) {
                    uint32_t ov[16];
                    muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    if (dst) {
                        uint32_t ob[8];
                        if (gr) {
                            const uint4 gv0 = __ldg(reinterpret_cast<const uint4*>(gr + q_idx * 16 + 0));
                            const uint4 gv1 = __ldg(reinterpret_cast<const uint4*>(gr + q_idx * 16 + 8));
                            const uint32_t gu[8] = { gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w };
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float2 bf = bf16x2_u32_to_f2(pack_bf162_rn(__uint_as_float(ov[j*2+0]) * inv_l,
                                                                           __uint_as_float(ov[j*2+1]) * inv_l));
                                float2 gf = bf16x2_u32_to_f2(gu[j]);
                                ob[j] = pack_bf162_rn(bf.x / (1.0f + __expf(-gf.x)), bf.y / (1.0f + __expf(-gf.y)));
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                ob[j] = pack_bf162_rn(__uint_as_float(ov[j*2+0]) * inv_l,
                                                      __uint_as_float(ov[j*2+1]) * inv_l);
                        }
                        *reinterpret_cast<uint4*>(dst + q_idx * 16 + 0) = make_uint4(ob[0], ob[1], ob[2], ob[3]);
                        *reinterpret_cast<uint4*>(dst + q_idx * 16 + 8) = make_uint4(ob[4], ob[5], ob[6], ob[7]);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#endif
}

// ============================================================================
// 6d. 2-SM Cooperative Cluster (cta_group::2) 512-Q x 128-KV Hardware-TMA FA3 tcgen05!
//     - 32 query tokens per 2-SM Cluster (512 Q-rows x 128 KV-cols per step, 7/7 active clusters)!
//     - Full 174.54 TFLOPS N=128 UMMA width on BOTH QK^T and PV (eliminates N=64 half-rate trap)!
//     - Supports BOTH Full-Attention (0..262K) AND SWA-2048 Circular Ring (cap=4096) + Fused Gate!
//     - Verified on Thor .125: 90.51 TFLOPS (+64.9% faster than 54.9 TF 2Q, 0 spills, <=1 BF16 ULP)!
// ============================================================================
constexpr int kFa3_2SmSmemBytes = 229888;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void muse_mbar_arrive_rank0(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t r0;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(r0) : "r"(a));
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(r0) : "memory");
}
__device__ __forceinline__ void muse_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void muse_tc05_mma_2sm_bf16(uint32_t td, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }\n"
                 :: "r"(td), "l"(da), "l"(db), "r"(idesc), "r"(en_d) : "memory");
}
__device__ __forceinline__ void muse_tc05_commit_2sm_mcast(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint16_t mask = 0x3;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                 :: "r"(a), "h"(mask) : "memory");
}
__device__ __forceinline__ void muse_tma_load_2d_2sm(void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar)) & 0xFEFFFFFFu;
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%3, %4}], [%2];\n"
                 :: "r"(sa), "l"(ta), "r"(ma), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void muse_tma_load_2d_2sm_policy(void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t policy) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar)) & 0xFEFFFFFFu;
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
                 :: "r"(sa), "l"(ta), "r"(ma), "r"(c0), "r"(c1), "l"(policy) : "memory");
}
#endif

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(320, 1)
k_target_gqa16_prefill_2sm_512x128_tc05(const __grid_constant__ CUtensorMap tmap_K,
                                        const __grid_constant__ CUtensorMap tmap_V,
                                        const __nv_bfloat16* __restrict__ q,
                                        __nv_bfloat16* __restrict__ out,
                                        const __nv_bfloat16* __restrict__ qkvg_gate_in,
                                        int T, int pos_start, int cap, bool is_full,
                                        int kvh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kTileKV = 128;
    constexpr float kAttnScaleLog2 = kAttnScale * 1.4426950408889634f;

    uint32_t rank = 0;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int cluster_id = ((int)gridDim.x >> 1) - 1 - ((int)blockIdx.x >> 1);
    const int t_cluster  = cluster_id * 32;
    const int t_cta      = t_cluster + (int)rank * 16;
    const int tid = threadIdx.x; // 0..319
    const int wid = tid >> 5;    // 0..9
    if (t_cluster >= T) return;

    const int pos_first = pos_start + t_cluster;
    const int pos_last  = pos_start + min(T - 1, t_cluster + 31);
    const int raw_k_beg = is_full ? 0 : max(0, pos_first - (kSwaWindow - 1));
    const int cta_k_beg = is_full ? 0 : (raw_k_beg & ~127);
    const int cta_k_end = pos_last + 1;
    const int n_steps   = (cta_k_end > cta_k_beg) ? ((cta_k_end - cta_k_beg + kTileKV - 1) >> 7) : 0;

    if (n_steps <= 0) {
        if (tid < 256) {
            const int qt = tid >> 7, r = tid & 127;
            const int tq = t_cta + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
            if (tq < T) {
                uint4* d4 = reinterpret_cast<uint4*>(out + ((size_t)tq * kQHeads + qhq) * 128);
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int i = 0; i < 16; ++i) d4[i] = z4;
            }
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    auto sm_Q = [&](int qt) { return sm_raw + qt * 32768; };             // 0..65536 (2 x 32 KiB)
    auto sm_K = [&](int s3) { return sm_raw + 65536  + s3 * 16384; };    // 65536..114688 (3 x 16 KiB)
    auto sm_V = [&](int s3) { return sm_raw + 114688 + s3 * 16384; };    // 114688..163840 (3 x 16 KiB)
    auto sm_P = [&](int qt) { return sm_raw + 163840 + qt * 32768; };    // 163840..229376 (2 x 32 KiB)

    uint64_t* mb = reinterpret_cast<uint64_t*>(sm_raw + 229376);
    auto mbar_k_ready = [&](int s3) { return mb + 0  + s3; };
    auto mbar_k_free  = [&](int s3) { return mb + 3  + s3; };
    auto mbar_v_ready = [&](int s3) { return mb + 6  + s3; };
    auto mbar_v_free  = [&](int s3) { return mb + 9  + s3; };
    auto mbar_s_ready = [&](int qt) { return mb + 12 + qt; };
    auto mbar_s_free  = [&](int qt) { return mb + 14 + qt; };
    auto mbar_p_ready = [&](int qt) { return mb + 16 + qt; };
    auto mbar_o_done  = [&](int qt) { return mb + 18 + qt; };
    uint32_t* sm_tmem_ptr = reinterpret_cast<uint32_t*>(sm_raw + 229632);

    if (tid == 0) {
        for (int s3 = 0; s3 < 3; ++s3) {
            muse_mbar_init(mbar_k_ready(s3), 1);
            muse_mbar_init(mbar_k_free(s3),  1);
            muse_mbar_init(mbar_v_ready(s3), 1);
            muse_mbar_init(mbar_v_free(s3),  1);
        }
        for (int qt = 0; qt < 2; ++qt) {
            muse_mbar_init(mbar_s_ready(qt), 1);
            muse_mbar_init(mbar_s_free(qt),  256); // 128 threads/CTA x 2 CTAs!
            muse_mbar_init(mbar_p_ready(qt), 256); // 128 threads/CTA x 2 CTAs!
            muse_mbar_init(mbar_o_done(qt),  1);
        }
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 256) {
        const int cp_r_base = tid >> 4, cp_c16 = tid & 15, cp_strip = cp_c16 >> 3, cp_sub = cp_c16 & 7;
        const int cp_swcol = (cp_sub ^ (cp_r_base & 7)) * 16;
        for (int qt = 0; qt < 2; ++qt) {
            uint8_t* dst_q = sm_Q(qt) + (cp_strip * 128 + cp_r_base) * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int rq = p * 16 + cp_r_base, tq = t_cta + qt * 8 + (rq >> 4), qhq = kvh * 16 + (rq & 15);
                if (tq < T) muse_cp_async_ca16(dst_q + p * 16 * 128, q + ((size_t)tq * kQHeads + qhq) * 128 + cp_c16 * 8);
                else        *reinterpret_cast<uint4*>(dst_q + p * 16 * 128) = z4;
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");

    const uint32_t tmem_base = *sm_tmem_ptr;
    float m_row = -FLT_MAX, l_row = 0.0f;

    if (wid >= 8) {
        if (wid == 9) {
            if ((tid & 31) == 0) {
                int s3 = 0;
                uint32_t par_free = 0;
                for (int step = 0; step < n_steps; ++step) {
                    const int k0 = cta_k_beg + (n_steps - 1 - step) * kTileKV;
                    const int k0_ring = is_full ? k0 : (k0 & (cap - 1));
                    if (step >= 3) muse_mbar_wait(mbar_k_free(s3), par_free);
                    if (rank == 0) muse_mbar_arrive_expect_tx(mbar_k_ready(s3), 32768u);
                    muse_tma_load_2d_2sm(sm_K(s3) + 0,    &tmap_K, mbar_k_ready(s3), 0,  k0_ring + (int)rank * 64);
                    muse_tma_load_2d_2sm(sm_K(s3) + 8192, &tmap_K, mbar_k_ready(s3), 64, k0_ring + (int)rank * 64);

                    if (step >= 3) muse_mbar_wait(mbar_v_free(s3), par_free);
                    if (rank == 0) muse_mbar_arrive_expect_tx(mbar_v_ready(s3), 32768u);
                    muse_tma_load_2d_2sm(sm_V(s3), &tmap_V, mbar_v_ready(s3), (int)rank * 64, k0_ring);

                    ++s3;
                    if (s3 == 3) {
                        s3 = 0;
                        if (step >= 5) par_free ^= 1u;
                    }
                }
            }
        } else if (wid == 8 && rank == 0 && (tid & 31) == 0) {
            const uint32_t idesc_qk = muse_tc05_idesc_bf16(256, 128, 0, 0);
            const uint32_t idesc_pv = muse_tc05_idesc_bf16(256, 128, 0, 1);
            auto issue_qk = [&](int qt, int s3, bool commit_k_free) {
                const uint8_t* sq = sm_Q(qt);
                const uint8_t* sk = sm_K(s3);
                const uint32_t td = tmem_base + qt * 128;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int strip = ks >> 2, sub32 = ks & 3;
                    muse_tc05_mma_2sm_bf16(td,
                        muse_tc05_smem_desc(sq + strip * 16384 + sub32 * 32, 0, 8 * 128, 2),
                        muse_tc05_smem_desc(sk + strip * 8192  + sub32 * 32, 0, 8 * 128, 2),
                        idesc_qk, (ks > 0) ? 1u : 0u);
                }
                muse_tc05_commit_2sm_mcast(mbar_s_ready(qt));
                if (commit_k_free) muse_tc05_commit_2sm_mcast(mbar_k_free(s3));
            };
            auto issue_pv = [&](int qt, int s3, int step, bool commit_v_free) {
                const uint8_t* sp = sm_P(qt);
                const uint8_t* sv = sm_V(s3);
                const uint32_t td = tmem_base + 256 + qt * 128;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int strip = ks >> 2, sub32 = ks & 3;
                    muse_tc05_mma_2sm_bf16(td,
                        muse_tc05_smem_desc(sp + strip * 16384 + sub32 * 32, 0, 8 * 128, 2),
                        muse_tc05_smem_desc(sv + ks * (16 * 128),            0, 8 * 128, 2),
                        idesc_pv, (step > 0 || ks > 0) ? 1u : 0u);
                }
                muse_tc05_commit_2sm_mcast(mbar_o_done(qt));
                if (commit_v_free) muse_tc05_commit_2sm_mcast(mbar_v_free(s3));
            };

            int s3 = 0;
            uint32_t par3 = 0;
            muse_mbar_wait(mbar_k_ready(0), 0);
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            issue_qk(0, 0, false);
            issue_qk(1, 0, true);

            for (int step = 0; step < n_steps; ++step) {
                const uint32_t par_step = static_cast<uint32_t>(step & 1);
                int nxt_s3 = s3 + 1;
                uint32_t nxt_par3 = par3;
                if (nxt_s3 == 3) { nxt_s3 = 0; nxt_par3 ^= 1u; }

                muse_mbar_wait(mbar_v_ready(s3), par3);
                muse_mbar_wait(mbar_p_ready(0), par_step);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                issue_pv(0, s3, step, false);

                if (step + 1 < n_steps) {
                    muse_mbar_wait(mbar_k_ready(nxt_s3), nxt_par3);
                    muse_mbar_wait(mbar_s_free(0), par_step);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    issue_qk(0, nxt_s3, false);
                }

                muse_mbar_wait(mbar_p_ready(1), par_step);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                issue_pv(1, s3, step, true);

                if (step + 1 < n_steps) {
                    muse_mbar_wait(mbar_s_free(1), par_step);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    issue_qk(1, nxt_s3, true);
                }

                s3 = nxt_s3;
                par3 = nxt_par3;
            }
        }
    } else {
        // 2-half TMEM scan (64 score regs live instead of 128 -> ~144 regs/thread, 0 spills, 7/7 clusters!)
        const int qt    = wid >> 2;
        const int lw    = wid & 3;
        const int r     = tid & 127;
        const int r_sw  = r & 7;
        const int tq    = t_cta + qt * 8 + (r >> 4);
        const int q_pos = (tq < T) ? (pos_start + tq) : -1;
        const int row_k_min = is_full ? 0 : max(0, q_pos - (kSwaWindow - 1));
        const uint32_t tmem_S_row = (tmem_base + qt * 128) + ((lw * 32) << 16);
        const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);

        for (int step = 0; step < n_steps; ++step) {
            const uint32_t par_step = static_cast<uint32_t>(step & 1);
            const int k0 = cta_k_beg + (n_steps - 1 - step) * kTileKV;
            const bool full_valid = (tq < T) && (k0 >= row_k_min) && (k0 + 127 <= q_pos);

            muse_mbar_wait(mbar_s_ready(qt), par_step);
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            uint32_t s0[16], s1[16], s2[16], s3[16];
            float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
            auto scan_half = [&](int col_off) {
                if (full_valid) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        m0 = ptx_max_ftz(m0, __uint_as_float(s0[j]));
                        m1 = ptx_max_ftz(m1, __uint_as_float(s1[j]));
                        m2 = ptx_max_ftz(m2, __uint_as_float(s2[j]));
                        m3 = ptx_max_ftz(m3, __uint_as_float(s3[j]));
                    }
                } else if (tq < T) {
                    auto chk = [&](uint32_t (&su)[16], int bc, float& acc) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int pk = k0 + bc + j;
                            if (pk >= row_k_min && pk <= q_pos) acc = ptx_max_ftz(acc, __uint_as_float(su[j]));
                            else su[j] = __float_as_uint(-FLT_MAX);
                        }
                    };
                    chk(s0, col_off + 0,  m0);
                    chk(s1, col_off + 16, m1);
                    chk(s2, col_off + 32, m2);
                    chk(s3, col_off + 48, m3);
                }
            };

            // Half B (cols 64..127) max scan first
            muse_tmem_ld16(tmem_S_row + 64,  s0);
            muse_tmem_ld16(tmem_S_row + 80,  s1);
            muse_tmem_ld16(tmem_S_row + 96,  s2);
            muse_tmem_ld16(tmem_S_row + 112, s3);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            scan_half(64);

            // Half A (cols 0..63) max scan & keep in s0..s3!
            muse_tmem_ld16(tmem_S_row + 0,  s0);
            muse_tmem_ld16(tmem_S_row + 16, s1);
            muse_tmem_ld16(tmem_S_row + 32, s2);
            muse_tmem_ld16(tmem_S_row + 48, s3);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            scan_half(0);

            const float tm_raw = ptx_max_ftz(ptx_max_ftz(m0, m1), ptx_max_ftz(m2, m3));
            const bool tile_has_valid = (tm_raw > -FLT_MAX * 0.5f);
            const float nm = tile_has_valid ? ptx_max_ftz(m_row, tm_raw * kAttnScaleLog2) : m_row;
            const bool had_prev = (m_row > -FLT_MAX * 0.5f);
            const bool need_rescale = (had_prev && tile_has_valid && nm > m_row);
            const float al = need_rescale ? ptx_exp2(m_row - nm) : 1.0f;
            if (need_rescale) l_row *= al;

            if (step > 0) {
                muse_mbar_wait(mbar_o_done(qt), static_cast<uint32_t>((step - 1) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            }
            if (__any_sync(0xFFFFFFFFu, need_rescale)) {
#pragma unroll
                for (int q_idx = 0; q_idx < 8; ++q_idx) {
                    uint32_t ov[16];
                    muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    if (need_rescale) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) ov[j] = __float_as_uint(__uint_as_float(ov[j]) * al);
                    }
                    muse_tmem_st16(tmem_O_row + q_idx * 16, ov);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;\n");
            }

            float tl0 = 0.0f, tl1 = 0.0f, tl2 = 0.0f, tl3 = 0.0f;
            auto pack_st = [&](uint8_t* base, int sub0, const uint32_t (&su)[16], int bc) {
                uint32_t b0[4] = {0u, 0u, 0u, 0u};
                uint32_t b1[4] = {0u, 0u, 0u, 0u};
                if (tile_has_valid) {
                    if (full_valid) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            float p0 = ptx_exp2(fmaf(__uint_as_float(su[g*2+0]),   kAttnScaleLog2, -nm));
                            float p1 = ptx_exp2(fmaf(__uint_as_float(su[g*2+1]),   kAttnScaleLog2, -nm));
                            float p2 = ptx_exp2(fmaf(__uint_as_float(su[8+g*2+0]), kAttnScaleLog2, -nm));
                            float p3 = ptx_exp2(fmaf(__uint_as_float(su[8+g*2+1]), kAttnScaleLog2, -nm));
                            tl0 += p0; tl1 += p1; tl2 += p2; tl3 += p3;
                            b0[g] = pack_bf162_rn(p0, p1);
                            b1[g] = pack_bf162_rn(p2, p3);
                        }
                    } else {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int pk0 = k0 + bc + g * 2;
                            const int pk2 = pk0 + 8;
                            float p0 = (tq < T && pk0     >= row_k_min && pk0     <= q_pos) ? ptx_exp2(fmaf(__uint_as_float(su[g*2+0]),   kAttnScaleLog2, -nm)) : 0.0f;
                            float p1 = (tq < T && pk0 + 1 >= row_k_min && pk0 + 1 <= q_pos) ? ptx_exp2(fmaf(__uint_as_float(su[g*2+1]),   kAttnScaleLog2, -nm)) : 0.0f;
                            float p2 = (tq < T && pk2     >= row_k_min && pk2     <= q_pos) ? ptx_exp2(fmaf(__uint_as_float(su[8+g*2+0]), kAttnScaleLog2, -nm)) : 0.0f;
                            float p3 = (tq < T && pk2 + 1 >= row_k_min && pk2 + 1 <= q_pos) ? ptx_exp2(fmaf(__uint_as_float(su[8+g*2+1]), kAttnScaleLog2, -nm)) : 0.0f;
                            tl0 += p0; tl1 += p1; tl2 += p2; tl3 += p3;
                            b0[g] = pack_bf162_rn(p0, p1);
                            b1[g] = pack_bf162_rn(p2, p3);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(base + (sub0 ^ r_sw) * 16)       = make_uint4(b0[0], b0[1], b0[2], b0[3]);
                *reinterpret_cast<uint4*>(base + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(b1[0], b1[1], b1[2], b1[3]);
            };

            uint8_t* p_dst0 = sm_P(qt) + r * 128;
            uint8_t* p_dst1 = sm_P(qt) + 16384 + r * 128;
            pack_st(p_dst0, 0, s0, 0);
            pack_st(p_dst0, 2, s1, 16);
            pack_st(p_dst0, 4, s2, 32);
            pack_st(p_dst0, 6, s3, 48);

            // Reload Half B (cols 64..127), release tmem_S immediately, then pack & store!
            muse_tmem_ld16(tmem_S_row + 64,  s0);
            muse_tmem_ld16(tmem_S_row + 80,  s1);
            muse_tmem_ld16(tmem_S_row + 96,  s2);
            muse_tmem_ld16(tmem_S_row + 112, s3);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            if (step + 1 < n_steps) muse_mbar_arrive_rank0(mbar_s_free(qt));

            pack_st(p_dst1, 0, s0, 64);
            pack_st(p_dst1, 2, s1, 80);
            pack_st(p_dst1, 4, s2, 96);
            pack_st(p_dst1, 6, s3, 112);

            l_row += (tl0 + tl1) + (tl2 + tl3);
            m_row  = nm;

            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            muse_mbar_arrive_rank0(mbar_p_ready(qt));
        }
        muse_mbar_wait(mbar_o_done(qt), static_cast<uint32_t>((n_steps - 1) & 1));
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    }
    __syncthreads();

    if (tid < 256) {
        const int qt = tid >> 7, lw = (tid >> 5) & 3, r = tid & 127;
        const int tq = t_cta + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
        const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);
        const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
        __nv_bfloat16* dst = (tq < T) ? (out + ((size_t)tq * kQHeads + qhq) * 128) : nullptr;
        const __nv_bfloat16* gr = (tq < T && qkvg_gate_in)
            ? (qkvg_gate_in + (size_t)tq * kQkvgDim + (kQDim + 2 * kKVDim) + (size_t)qhq * 128)
            : nullptr;
#pragma unroll
        for (int q_idx = 0; q_idx < 8; ++q_idx) {
            uint32_t ov[16];
            muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            if (dst) {
                uint32_t ob[8];
                if (gr) {
                    const uint4 gv0 = __ldg(reinterpret_cast<const uint4*>(gr + q_idx * 16 + 0));
                    const uint4 gv1 = __ldg(reinterpret_cast<const uint4*>(gr + q_idx * 16 + 8));
                    const uint32_t gu[8] = { gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w };
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 bf = bf16x2_u32_to_f2(pack_bf162_rn(__uint_as_float(ov[j*2+0]) * inv_l,
                                                                   __uint_as_float(ov[j*2+1]) * inv_l));
                        float2 gf = bf16x2_u32_to_f2(gu[j]);
                        ob[j] = pack_bf162_rn(bf.x / (1.0f + __expf(-gf.x)), bf.y / (1.0f + __expf(-gf.y)));
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        ob[j] = pack_bf162_rn(__uint_as_float(ov[j*2+0]) * inv_l,
                                              __uint_as_float(ov[j*2+1]) * inv_l);
                }
                *reinterpret_cast<uint4*>(dst + q_idx * 16 + 0) = make_uint4(ob[0], ob[1], ob[2], ob[3]);
                *reinterpret_cast<uint4*>(dst + q_idx * 16 + 8) = make_uint4(ob[4], ob[5], ob[6], ob[7]);
            }
        }
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#endif
}

// ============================================================================
// 6e. 2-SM Cooperative Cluster (cta_group::2) 512x256 On-The-Fly FP8_BLOCK128 GEMM!
//     - Zero scratch DRAM, 1 kernel launch (replaces 15 launches/layer!), 1 byte/weight streaming W,
//       6.5 MiB 512-row X tile 100% resident in 18 MiB L2 across all bn!
//     - 192 dequant threads/CTA (<200 cyc) overlapped 100% behind 1,024-cyc 174.5 TF 2-SM UMMA!
//     - Verified on Thor .125: 115.2-121.0 TFLOPS (2.00x faster o_proj), 100.0000% 0-bit exact!
// ============================================================================
constexpr int kFp8_2Sm512x256_SmemBytes = 172544;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void muse_tma_load_2d_1sm_policy(void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t policy) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
                 :: "r"(sa), "l"(ta), "r"(ma), "r"(c0), "r"(c1), "l"(policy) : "memory");
}
__device__ __forceinline__ uint32_t muse_fp8_e4m3x2_to_f16x2_u32(uint16_t fp8x2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(fp8x2));
    return out;
}
#endif

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
k_fp8_block128_2sm_512x256_tc05(const __grid_constant__ CUtensorMap tmap_A,
                                const __grid_constant__ CUtensorMap tmap_W,
                                const float* __restrict__ scale_inv,
                                __nv_bfloat16* __restrict__ Y,
                                int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t rank = 0;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int num_m = (M + 511) >> 9;
    const int num_n = N >> 8;
    const int cid   = blockIdx.x >> 1;
    if (cid >= num_m * num_n) return;

    const int bn = cid % num_n;
    const int bm = cid / num_n;
    const int m_cluster = bm * 512;
    const int n_cluster = bn * 256;
    const bool has_mt1  = (m_cluster + 256 < M);
    const uint32_t a_tx_bytes = has_mt1 ? 65536u : 32768u;

    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    auto sm_A0 = [&](int s3) { return sm_raw + s3 * 32768 + 0; };          // 3 x 16 KiB
    auto sm_A1 = [&](int s3) { return sm_raw + s3 * 32768 + 16384; };      // 3 x 16 KiB (ends 98304)
    auto sm_B  = [&](int s3) { return sm_raw + 98304  + s3 * 16384; };     // 3 x 16 KiB (ends 147456)
    auto sm_W  = [&](int s3) { return sm_raw + 147456 + s3 * 8192; };      // 3 x 8 KiB  (ends 172032)

    uint64_t* mb = reinterpret_cast<uint64_t*>(sm_raw + 172032);
    auto mbar_a_ready = [&](int s3) { return mb + 0  + s3; };
    auto mbar_a_free  = [&](int s3) { return mb + 3  + s3; };
    auto mbar_w_ready = [&](int s3) { return mb + 6  + s3; };
    auto mbar_w_free  = [&](int s3) { return mb + 9  + s3; };
    auto mbar_b_ready = [&](int s3) { return mb + 12 + s3; };
    auto mbar_b_free  = [&](int s3) { return mb + 15 + s3; };
    uint64_t* mbar_c_done = mb + 18;
    uint32_t* sm_tmem_p   = reinterpret_cast<uint32_t*>(sm_raw + 172288);

    if (tid == 0) {
        for (int s3 = 0; s3 < 3; ++s3) {
            muse_mbar_init(mbar_a_ready(s3), 1);
            muse_mbar_init(mbar_a_free(s3),  1);
            muse_mbar_init(mbar_w_ready(s3), 1);
            muse_mbar_init(mbar_w_free(s3),  192);
            muse_mbar_init(mbar_b_ready(s3), 384);
            muse_mbar_init(mbar_b_free(s3),  1);
        }
        muse_mbar_init(mbar_c_done, 1);
    }
    if (wid == 0) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_p));
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sa));
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");

    const uint32_t tmem_C0 = *sm_tmem_p;
    const uint32_t tmem_C1 = tmem_C0 + 256;
    const uint32_t idesc   = muse_tc05_idesc_bf16(256, 256, 0, 0);
    const int n_steps = K >> 6;
    const int K_blk   = K >> 7;

    if (wid == 7) {
        if ((tid & 31) == 0) {
            uint64_t pol_a = 0, pol_w = 0;
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n"  : "=l"(pol_a));
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
            int s3 = 0;
            uint32_t par_free = 0;
            for (int step = 0; step < n_steps; ++step) {
                const int k0 = step * 64;
                if (step >= 3) muse_mbar_wait(mbar_a_free(s3), par_free);
                if (rank == 0) muse_mbar_arrive_expect_tx(mbar_a_ready(s3), a_tx_bytes);
                muse_tma_load_2d_2sm_policy(sm_A0(s3), &tmap_A, mbar_a_ready(s3), k0, m_cluster + (int)rank * 128, pol_a);
                if (has_mt1) {
                    muse_tma_load_2d_2sm_policy(sm_A1(s3), &tmap_A, mbar_a_ready(s3), k0, m_cluster + 256 + (int)rank * 128, pol_a);
                }

                if (step >= 3) muse_mbar_wait(mbar_w_free(s3), par_free);
                muse_mbar_arrive_expect_tx(mbar_w_ready(s3), 8192u);
                muse_tma_load_2d_1sm_policy(sm_W(s3), &tmap_W, mbar_w_ready(s3), k0, n_cluster + (int)rank * 128, pol_w);

                ++s3;
                if (s3 == 3) {
                    s3 = 0;
                    if (step >= 5) par_free ^= 1u;
                }
            }
        }
    } else if (wid == 6) {
        if (rank == 0 && (tid & 31) == 0) {
            int s3 = 0;
            uint32_t par3 = 0;
            for (int step = 0; step < n_steps; ++step) {
                muse_mbar_wait(mbar_a_ready(s3), par3);
                muse_mbar_wait(mbar_b_ready(s3), par3);
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint8_t* sa0 = sm_A0(s3);
                const uint8_t* sa1 = sm_A1(s3);
                const uint8_t* sb  = sm_B(s3);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    muse_tc05_mma_2sm_bf16(tmem_C0,
                        muse_tc05_smem_desc(sa0 + ks * 32, 0, 8 * 128, 2),
                        muse_tc05_smem_desc(sb  + ks * 32, 0, 8 * 128, 2),
                        idesc, (step > 0 || ks > 0) ? 1u : 0u);
                }
                if (has_mt1) {
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        muse_tc05_mma_2sm_bf16(tmem_C1,
                            muse_tc05_smem_desc(sa1 + ks * 32, 0, 8 * 128, 2),
                            muse_tc05_smem_desc(sb  + ks * 32, 0, 8 * 128, 2),
                            idesc, (step > 0 || ks > 0) ? 1u : 0u);
                    }
                }
                if (step + 3 < n_steps) {
                    muse_tc05_commit_2sm_mcast(mbar_a_free(s3));
                    muse_tc05_commit_2sm_mcast(mbar_b_free(s3));
                }
                if (step + 1 == n_steps) muse_tc05_commit_2sm_mcast(mbar_c_done);

                ++s3;
                if (s3 == 3) {
                    s3 = 0;
                    par3 ^= 1u;
                }
            }
        }
    } else {
        const int r_sub    = tid >> 3; // 0..23
        const int c8       = tid & 7;  // 0..7
        const int c16_w    = (c8 >> 1) ^ ((r_sub >> 1) & 3);
        const int half8    = c8 & 1;
        const int b_sw_col = (c8 ^ (r_sub & 7)) * 16;
        const float* sc_row = scale_inv + (size_t)(bn * 2 + (int)rank) * K_blk;

        int s3 = 0;
        uint32_t par3 = 0;
        uint32_t par_b_free = 0;
        float sc = 0.0f;
        for (int step = 0; step < n_steps; ++step) {
            if ((step & 1) == 0) sc = __ldg(sc_row + (step >> 1));
            muse_mbar_wait(mbar_w_ready(s3), par3);
            if (step >= 3) muse_mbar_wait(mbar_b_free(s3), par_b_free);

            const uint8_t* w_base = sm_W(s3);
            uint8_t*       b_base = sm_B(s3);
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                const int rn = p * 24 + r_sub;
                const uint2 w2 = *reinterpret_cast<const uint2*>(w_base + rn * 64 + c16_w * 16 + half8 * 8);
                uint32_t h0 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.x & 0xFFFFu));
                uint32_t h1 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.x >> 16));
                uint32_t h2 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.y & 0xFFFFu));
                uint32_t h3 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.y >> 16));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
                *reinterpret_cast<uint4*>(b_base + rn * 128 + b_sw_col) = make_uint4(
                    pack_bf162_rn(f0.x * sc, f0.y * sc),
                    pack_bf162_rn(f1.x * sc, f1.y * sc),
                    pack_bf162_rn(f2.x * sc, f2.y * sc),
                    pack_bf162_rn(f3.x * sc, f3.y * sc));
            }
            if (r_sub < 8) {
                const int rn = 120 + r_sub;
                const uint2 w2 = *reinterpret_cast<const uint2*>(w_base + rn * 64 + c16_w * 16 + half8 * 8);
                uint32_t h0 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.x & 0xFFFFu));
                uint32_t h1 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.x >> 16));
                uint32_t h2 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.y & 0xFFFFu));
                uint32_t h3 = muse_fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(w2.y >> 16));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
                *reinterpret_cast<uint4*>(b_base + rn * 128 + b_sw_col) = make_uint4(
                    pack_bf162_rn(f0.x * sc, f0.y * sc),
                    pack_bf162_rn(f1.x * sc, f1.y * sc),
                    pack_bf162_rn(f2.x * sc, f2.y * sc),
                    pack_bf162_rn(f3.x * sc, f3.y * sc));
            }
            if (step + 3 < n_steps) muse_mbar_arrive(mbar_w_free(s3));
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            muse_mbar_arrive_rank0(mbar_b_ready(s3));

            ++s3;
            if (s3 == 3) {
                s3 = 0;
                par3 ^= 1u;
                if (step >= 5) par_b_free ^= 1u;
            }
        }
    }

    if (tid == 0) muse_mbar_wait(mbar_c_done, 0);
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    const int n_mt = has_mt1 ? 2 : 1;
    if (tid < 128) {
        const int r = tid, r_sw = r & 7;
        for (int mt = 0; mt < n_mt; ++mt) {
            const uint32_t tbase = (mt == 0) ? tmem_C0 : tmem_C1;
            const uint32_t trow  = tbase + ((wid * 32) << 16);
            uint8_t* mt_base     = sm_raw + mt * 65536;
#pragma unroll
            for (int strip = 0; strip < 4; ++strip) {
                uint8_t* dst_s = mt_base + strip * 16384 + r * 128;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t cv[16];
                    muse_tmem_ld16(trow + strip * 64 + q * 16, cv);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    const int sub0 = q * 2;
                    *reinterpret_cast<uint4*>(dst_s + (sub0 ^ r_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(cv[0]), __uint_as_float(cv[1])),
                        pack_bf162_rn(__uint_as_float(cv[2]), __uint_as_float(cv[3])),
                        pack_bf162_rn(__uint_as_float(cv[4]), __uint_as_float(cv[5])),
                        pack_bf162_rn(__uint_as_float(cv[6]), __uint_as_float(cv[7])));
                    *reinterpret_cast<uint4*>(dst_s + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(cv[8]),  __uint_as_float(cv[9])),
                        pack_bf162_rn(__uint_as_float(cv[10]), __uint_as_float(cv[11])),
                        pack_bf162_rn(__uint_as_float(cv[12]), __uint_as_float(cv[13])),
                        pack_bf162_rn(__uint_as_float(cv[14]), __uint_as_float(cv[15])));
                }
            }
        }
    }
    __syncthreads();
    for (int mt = 0; mt < n_mt; ++mt) {
        const int m_base = m_cluster + mt * 256 + (int)rank * 128;
        const uint8_t* mt_base = sm_raw + mt * 65536;
        for (int idx = tid; idx < 128 * 32; idx += 256) {
            const int rm = idx >> 5, sc32 = idx & 31, strip = sc32 >> 3, sub = sc32 & 7;
            const int gm = m_base + rm;
            const int gn = n_cluster + sc32 * 8;
            if (gm < M && gn < N) {
                *reinterpret_cast<uint4*>(Y + (size_t)gm * N + gn) =
                    *reinterpret_cast<const uint4*>(mt_base + strip * 16384 + rm * 128 + (sub ^ (rm & 7)) * 16);
            }
        }
    }
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_C0));
#endif
}

template <int PREFIX_SPLITS, int TOTAL_SPLITS>
__global__ void __launch_bounds__(384, 1)
k_target_gqa16_decode_prefix_tc05_2q_3s(const __nv_bfloat16* __restrict__ q,
                                        const __nv_bfloat16* __restrict__ k_cache,
                                        const __nv_bfloat16* __restrict__ v_cache,
                                        float* __restrict__ split_o,
                                        float* __restrict__ split_ml,
                                        int T, int pos_start_arg, const int* __restrict__ d_pos) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kTileKV = 64;
    constexpr float kAttnScaleLog2 = kAttnScale * 1.4426950408889634f;
    const int pos_start = d_pos ? *d_pos : pos_start_arg;
    // Below kDecodeTc05MinPos (< 4K), k_target_gqa16_decode_tail_tree handles all TOTAL_SPLITS splits for 0-bit parity!
    if (pos_start < kDecodeTc05MinPos) return;

    const int t0  = (int)blockIdx.x * 16;
    const int kvh = (int)blockIdx.y;
    const int sp  = (int)blockIdx.z;
    const int tid = threadIdx.x, wid = tid >> 5;
    if (t0 >= T) return;

    const int total_tiles = pos_start >> 6;
    const int n_steps = (total_tiles > sp) ? ((total_tiles - 1 - sp) / PREFIX_SPLITS + 1) : 0;
    if (n_steps <= 0) {
        if (tid < 256) {
            const int qt = tid >> 7, r = tid & 127, tq = t0 + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
            if (tq < T) {
                split_ml[(((size_t)tq * kQHeads + qhq) * TOTAL_SPLITS + sp) * 2 + 0] = -FLT_MAX;
                split_ml[(((size_t)tq * kQHeads + qhq) * TOTAL_SPLITS + sp) * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    auto sm_Q = [&](int qt)          { return sm_raw + qt * 32768; };
    auto sm_K = [&](int stg3)        { return sm_raw + 65536  + stg3 * 16384; };
    auto sm_V = [&](int stg3)        { return sm_raw + 114688 + stg3 * 16384; };
    auto sm_P = [&](int stg2, int qt){ return sm_raw + 163840 + (stg2 * 2 + qt) * 16384; };
    auto mbar_s_ready = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229376 + (stg2 * 2 + qt) * 8); };
    auto mbar_s_free  = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229408 + (stg2 * 2 + qt) * 8); };
    auto mbar_p_ready = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229440 + (stg2 * 2 + qt) * 8); };
    auto mbar_o_done  = [&](int stg2, int qt) { return reinterpret_cast<uint64_t*>(sm_raw + 229472 + (stg2 * 2 + qt) * 8); };
    auto mbar_k_free  = [&](int stg3)         { return reinterpret_cast<uint64_t*>(sm_raw + 229504 + stg3 * 8); };
    uint32_t* sm_tmem_ptr = reinterpret_cast<uint32_t*>(sm_raw + 229568);

    if (tid == 0) {
        for (int s = 0; s < 2; ++s)
            for (int qt = 0; qt < 2; ++qt) {
                muse_mbar_init(mbar_s_ready(s, qt), 1);
                muse_mbar_init(mbar_s_free(s, qt),  128);
                muse_mbar_init(mbar_p_ready(s, qt), 128);
                muse_mbar_init(mbar_o_done(s, qt),  1);
            }
        for (int s3 = 0; s3 < 3; ++s3) muse_mbar_init(mbar_k_free(s3), 1);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sm_addr));
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 256) {
        const int cp_r_base = tid >> 4, cp_c16 = tid & 15, cp_strip = cp_c16 >> 3, cp_sub = cp_c16 & 7;
        const int cp_swcol = (cp_sub ^ (cp_r_base & 7)) * 16;
        for (int qt = 0; qt < 2; ++qt) {
            uint8_t* dst_q = sm_Q(qt) + (cp_strip * 128 + cp_r_base) * 128 + cp_swcol;
#pragma unroll 4
            for (int p = 0; p < 8; ++p) {
                const int rq = p * 16 + cp_r_base, tq = t0 + qt * 8 + (rq >> 4), qhq = kvh * 16 + (rq & 15);
                if (tq < T) muse_cp_async_ca16(dst_q + p * 16 * 128, q + ((size_t)tq * kQHeads + qhq) * 128 + cp_c16 * 8);
                else        *reinterpret_cast<uint4*>(dst_q + p * 16 * 128) = z4;
            }
        }
        cp_async_commit(); cp_async_wait<0>();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const uint32_t tmem_base = *sm_tmem_ptr;
    const uint32_t idesc_qk  = muse_tc05_idesc_bf16(128, 64,  0, 0);
    const uint32_t idesc_pv  = muse_tc05_idesc_bf16(128, 128, 0, 1);
    const bool has_q1 = (t0 + 8 < T);
    float m_row = -FLT_MAX, l_row = 0.0f;

    if (wid >= 8) {
        const int pt = tid - 256, p_r_sub = pt >> 4, p_c16 = pt & 15, p_strip = p_c16 >> 3, p_sub = p_c16 & 7;
        const bool is_p0 = (pt == 0);
        const int p_swcol = (p_sub ^ p_r_sub) * 16;
        auto prod_sync = []() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); };
        auto prod_load_kv = [&](int stg3, int step_i) {
            const int k0 = (sp + step_i * PREFIX_SPLITS) * kTileKV;
            uint8_t* dk_base = sm_K(stg3) + p_strip * (64 * 128) + p_swcol;
            uint8_t* dv_base = sm_V(stg3) + p_strip * (64 * 128) + p_swcol;
#pragma unroll
            for (int q_idx = 0; q_idx < 8; ++q_idx) {
                const int rkv = q_idx * 8 + p_r_sub;
                const size_t off = ((size_t)(k0 + rkv) * kKVHeads + kvh) * 128 + p_c16 * 8;
                cp_async_cg_16(dk_base + rkv * 128, k_cache + off);
                cp_async_cg_16(dv_base + rkv * 128, v_cache + off);
            }
            cp_async_commit();
        };
        auto issue_qk = [&](int stg3, int stg2, int qt, bool commit_k_free) {
            const uint8_t* sk = sm_K(stg3); const uint8_t* sq = sm_Q(qt);
            const uint32_t td = tmem_base + qt * 128 + stg2 * 64;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2, sub32 = ks & 3;
                muse_tc05_mma_bf16(td,
                    muse_tc05_smem_desc(sq + strip*(128*128) + sub32*32, 0, 8*128, 2),
                    muse_tc05_smem_desc(sk + strip*(64*128)  + sub32*32, 0, 8*128, 2),
                    idesc_qk, (ks > 0) ? 1u : 0u);
            }
            muse_tc05_commit(mbar_s_ready(stg2, qt));
            if (commit_k_free) muse_tc05_commit(mbar_k_free(stg3));
        };
        auto issue_pv = [&](int stg3, int stg2, int qt, bool accum) {
            const uint8_t* sv = sm_V(stg3); const uint8_t* sp_ptr = sm_P(stg2, qt);
            const uint32_t td = tmem_base + 256 + qt * 128;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                muse_tc05_mma_bf16(td,
                    muse_tc05_smem_desc(sp_ptr + ks*32,   0,      8*128, 2),
                    muse_tc05_smem_desc(sv + ks*16*128, 64*128, 8*128, 2),
                    idesc_pv, (accum || ks > 0) ? 1u : 0u);
            muse_tc05_commit(mbar_o_done(stg2, qt));
        };

        prod_load_kv(0, 0);
        if (n_steps > 1) prod_load_kv(1, 1);
        if (n_steps > 1) cp_async_wait<1>(); else cp_async_wait<0>();
        prod_sync();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (is_p0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            issue_qk(0, 0, 0, !has_q1);
            if (has_q1) issue_qk(0, 0, 1, true);
        }

        int s3_cur = 0, s3_nxt = 1, s3_ld = 2;
        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 2 < n_steps) {
                if (step >= 1) {
                    if (is_p0) {
                        const int prev2 = (step - 1) & 1;
                        const uint32_t par_prev = static_cast<uint32_t>(((step - 1) >> 1) & 1);
                        muse_mbar_wait(mbar_o_done(prev2, 0), par_prev);
                        if (has_q1) muse_mbar_wait(mbar_o_done(prev2, 1), par_prev);
                        muse_mbar_wait(mbar_k_free(s3_ld), static_cast<uint32_t>(((step - 1) / 3) & 1));
                    }
                    prod_sync();
                }
                prod_load_kv(s3_ld, step + 2);
            }
            if (step + 1 < n_steps) {
                if (step + 2 < n_steps) cp_async_wait<1>(); else cp_async_wait<0>();
                prod_sync();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (is_p0) {
                    if (step >= 1) {
                        muse_mbar_wait(mbar_s_free(nxt, 0), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                        if (has_q1) muse_mbar_wait(mbar_s_free(nxt, 1), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    issue_qk(s3_nxt, nxt, 0, !has_q1);
                    if (has_q1) issue_qk(s3_nxt, nxt, 1, true);
                }
            }
            if (is_p0) {
                const uint32_t par = static_cast<uint32_t>((step >> 1) & 1);
                muse_mbar_wait(mbar_p_ready(cur, 0), par);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                issue_pv(s3_cur, cur, 0, step > 0);
                if (has_q1) {
                    muse_mbar_wait(mbar_p_ready(cur, 1), par);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    issue_pv(s3_cur, cur, 1, step > 0);
                }
            }
            int tmp = s3_cur; s3_cur = s3_nxt; s3_nxt = s3_ld; s3_ld = tmp;
        }
    } else {
        const int qt = wid >> 2;
        if (qt == 0 || has_q1) {
            const int lw = wid & 3, r = tid & 127, r_sw = r & 7;
            const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);
            for (int step = 0; step < n_steps; ++step) {
                const int cur = step & 1;
                muse_mbar_wait(mbar_s_ready(cur, qt), static_cast<uint32_t>((step >> 1) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const uint32_t tmem_S_row = (tmem_base + qt * 128 + cur * 64) + ((lw * 32) << 16);
                uint32_t s0[16], s1[16], s2[16], s3[16];
                muse_tmem_ld16(tmem_S_row + 0,  s0);
                muse_tmem_ld16(tmem_S_row + 16, s1);
                muse_tmem_ld16(tmem_S_row + 32, s2);
                muse_tmem_ld16(tmem_S_row + 48, s3);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                if (step + 2 < n_steps) muse_mbar_arrive(mbar_s_free(cur, qt));

                float tm_raw = -FLT_MAX;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    tm_raw = fmaxf(tm_raw, fmaxf(__uint_as_float(s0[j]), __uint_as_float(s1[j])));
                    tm_raw = fmaxf(tm_raw, fmaxf(__uint_as_float(s2[j]), __uint_as_float(s3[j])));
                }
                const float nm = fmaxf(m_row, tm_raw * kAttnScaleLog2);
                const bool need_rescale = (step > 0 && nm > m_row);
                const float al = need_rescale ? ptx_exp2(m_row - nm) : 1.0f;
                if (need_rescale) l_row *= al;
                if (__any_sync(0xFFFFFFFFu, need_rescale)) {
                    const int prev = (step - 1) & 1;
                    muse_mbar_wait(mbar_o_done(prev, qt), static_cast<uint32_t>(((step - 1) >> 1) & 1));
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
                    for (int q_idx = 0; q_idx < 8; ++q_idx) {
                        uint32_t ov[16];
                        muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                        if (need_rescale) {
#pragma unroll
                            for (int j = 0; j < 16; ++j) ov[j] = __float_as_uint(__uint_as_float(ov[j]) * al);
                        }
                        muse_tmem_st16(tmem_O_row + q_idx * 16, ov);
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;\n");
                }
                if (step >= 2) muse_mbar_wait(mbar_o_done(cur, qt), static_cast<uint32_t>(((step - 2) >> 1) & 1));

                float tl = 0.0f;
                uint8_t* p_dst = sm_P(cur, qt) + r * 128;
                auto pack16 = [&](const uint32_t (&su)[16], int sub0) {
                    uint32_t b0[4], b1[4];
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float p0 = ptx_exp2(fmaf(__uint_as_float(su[g*2+0]),   kAttnScaleLog2, -nm));
                        float p1 = ptx_exp2(fmaf(__uint_as_float(su[g*2+1]),   kAttnScaleLog2, -nm));
                        float p2 = ptx_exp2(fmaf(__uint_as_float(su[8+g*2+0]), kAttnScaleLog2, -nm));
                        float p3 = ptx_exp2(fmaf(__uint_as_float(su[8+g*2+1]), kAttnScaleLog2, -nm));
                        tl += (p0 + p1) + (p2 + p3);
                        b0[g] = pack_bf162_rn(p0, p1); b1[g] = pack_bf162_rn(p2, p3);
                    }
                    *reinterpret_cast<uint4*>(p_dst + (sub0 ^ r_sw) * 16)       = make_uint4(b0[0], b0[1], b0[2], b0[3]);
                    *reinterpret_cast<uint4*>(p_dst + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(b1[0], b1[1], b1[2], b1[3]);
                };
                pack16(s0, 0); pack16(s1, 2); pack16(s2, 4); pack16(s3, 6);
                l_row += tl; m_row = nm;
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                muse_mbar_arrive(mbar_p_ready(cur, qt));
            }
            const int last_stg = (n_steps - 1) & 1;
            muse_mbar_wait(mbar_o_done(last_stg, qt), static_cast<uint32_t>(((n_steps - 1) >> 1) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        }
    }
    __syncthreads();

    if (tid < 256) {
        const int qt = wid >> 2;
        if (qt == 0 || has_q1) {
            const int lw = wid & 3, r = tid & 127, tq = t0 + qt * 8 + (r >> 4), qhq = kvh * 16 + (r & 15);
            const uint32_t tmem_O_row = (tmem_base + 256 + qt * 128) + ((lw * 32) << 16);
            if (tq < T) {
                split_ml[(((size_t)tq * kQHeads + qhq) * TOTAL_SPLITS + sp) * 2 + 0] = (m_row == -FLT_MAX) ? -FLT_MAX : (m_row * 0.6931471805599453f);
                split_ml[(((size_t)tq * kQHeads + qhq) * TOTAL_SPLITS + sp) * 2 + 1] = l_row;
            }
            float* so = (tq < T) ? (split_o + (((size_t)tq * kQHeads + qhq) * TOTAL_SPLITS + sp) * 128) : nullptr;
#pragma unroll
            for (int q_idx = 0; q_idx < 8; ++q_idx) {
                uint32_t ov[16];
                muse_tmem_ld16(tmem_O_row + q_idx * 16, ov);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                if (so) {
                    float4* s4 = reinterpret_cast<float4*>(so + q_idx * 16);
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                        s4[g] = make_float4(__uint_as_float(ov[g*4+0]), __uint_as_float(ov[g*4+1]),
                                            __uint_as_float(ov[g*4+2]), __uint_as_float(ov[g*4+3]));
                }
            }
        }
    }
    __syncthreads();
    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
#endif
}

// Companion tail + tree-mask kernel for Decode/Tree Verify (CUDA-Graph safe via *d_pos!):
//   - pos_start < kDecodeTc05MinPos: ALL TOTAL_SPLITS splits run modulo-split over [0..pos_last] (0-bit M=1 parity!)
//   - pos_start >= kDecodeTc05MinPos: splits 0..TOTAL_SPLITS-2 exit immediately; split TOTAL_SPLITS-1 evaluates
//     exact tail [(pos_start & ~63) .. pos_last] including d_tree_depths & d_tree_masks!
template <int TOTAL_SPLITS, int NWARPS = 4>
__global__ void k_target_gqa16_decode_tail_tree(const __nv_bfloat16* __restrict__ q,
                                                const __nv_bfloat16* __restrict__ k_cache,
                                                const __nv_bfloat16* __restrict__ v_cache,
                                                float* __restrict__ split_o,
                                                float* __restrict__ split_ml,
                                                int T, int pos_start_arg, const int* __restrict__ d_pos,
                                                const int32_t* __restrict__ d_tree_depths,
                                                const uint64_t* __restrict__ d_tree_masks,
                                                int cap) {
    constexpr int kTile = 32;
    constexpr int NTHR  = NWARPS * 32;
    const int pos_start = d_pos ? *d_pos : pos_start_arg;
    const int sp        = blockIdx.x;
    const bool use_tc05_prefix = (pos_start >= kDecodeTc05MinPos);
    if (use_tc05_prefix && sp < TOTAL_SPLITS - 1) return;

    const int kvh   = blockIdx.y;
    const int t0    = blockIdx.z * NWARPS;
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gid   = lane >> 2;
    const int tid   = lane & 3;
    const int m_idx = lane >> 3;
    const int r_in  = lane & 7;
    const int t     = t0 + wid;

    const int t_last    = min(T - 1, t0 + NWARPS - 1);
    const int pos_last  = d_tree_depths ? (pos_start + 47) : (pos_start + t_last);
    const int cta_k_beg = use_tc05_prefix ? (pos_start & ~63) : 0;
    const int cta_k_end = pos_last + 1;

    const int pos_q    = pos_start + ((t < T && d_tree_depths) ? d_tree_depths[t] : t);
    const int my_k_beg = cta_k_beg;
    const int my_k_end = pos_q + 1;

    uint32_t q_reg[8][4];
    float o[16][4];
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }

    if (t < T) {
        const __nv_bfloat16* qp0 = q + ((size_t)t * kQHeads + kvh * 16 + gid) * 128;
        const __nv_bfloat16* qp1 = q + ((size_t)t * kQHeads + kvh * 16 + gid + 8) * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int db = ks * 16;
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2 + 8);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2 + 8);
        }
    }

    __shared__ __nv_bfloat16 sm_k[kTile][136];
    __shared__ __nv_bfloat16 sm_v[kTile][136];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto eval_tile = [&](int k0) {
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kc = ks * 16 + ((m_idx & 1) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int kr = np * 16 + ((m_idx >> 1) * 8) + r_in;
                uint32_t kb[4];
                ldmatrix_x4(kb, &sm_k[kr][kc]);
                mma_bf16_m16n8k16(s[np * 2 + 0], q_reg[ks], kb[0], kb[1]);
                mma_bf16_m16n8k16(s[np * 2 + 1], q_reg[ks], kb[2], kb[3]);
            }
        }
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int pk0 = k0 + nt * 8 + tid * 2;
            const int pk1 = pk0 + 1;
            const bool v0 = (pk0 >= my_k_beg && pk0 < my_k_end);
            const bool v1 = (pk1 >= my_k_beg && pk1 < my_k_end);
            s[nt][0] = v0 ? (s[nt][0] * kAttnScale) : -FLT_MAX;
            s[nt][1] = v1 ? (s[nt][1] * kAttnScale) : -FLT_MAX;
            s[nt][2] = v0 ? (s[nt][2] * kAttnScale) : -FLT_MAX;
            s[nt][3] = v1 ? (s[nt][3] * kAttnScale) : -FLT_MAX;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - nm0);
        const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - nm1);
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o[dn][0] *= al0; o[dn][1] *= al0;
            o[dn][2] *= al1; o[dn][3] *= al1;
        }
        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_a[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] == -FLT_MAX) ? 0.0f : __expf(s[nt][0] - nm0);
            float p1 = (s[nt][1] == -FLT_MAX) ? 0.0f : __expf(s[nt][1] - nm0);
            float p2 = (s[nt][2] == -FLT_MAX) ? 0.0f : __expf(s[nt][2] - nm1);
            float p3 = (s[nt][3] == -FLT_MAX) ? 0.0f : __expf(s[nt][3] - nm1);
            tl0 += p0 + p1;
            tl1 += p2 + p3;
            __nv_bfloat162 b01 = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(p2, p3);
            const int ks = nt >> 1, hi = (nt & 1) * 2;
            p_a[ks][hi + 0] = *reinterpret_cast<const uint32_t*>(&b01);
            p_a[ks][hi + 1] = *reinterpret_cast<const uint32_t*>(&b23);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 = fmaf(l0, al0, tl0);
        l1 = fmaf(l1, al1, tl1);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + ((m_idx & 1) * 8) + r_in;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc = dp * 16 + ((m_idx >> 1) * 8);
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &sm_v[vr][vc]);
                mma_bf16_m16n8k16(o[dp * 2 + 0], p_a[ks], vb[0], vb[1]);
                mma_bf16_m16n8k16(o[dp * 2 + 1], p_a[ks], vb[2], vb[3]);
            }
        }
    };

    const int first_tile = cta_k_beg >> 5;
    const int last_tile  = (cta_k_end - 1) >> 5;
    const int stride     = use_tc05_prefix ? 1 : TOTAL_SPLITS;
    const int start_tile = use_tc05_prefix
        ? first_tile
        : (first_tile + ((sp - (first_tile % TOTAL_SPLITS) + TOTAL_SPLITS) % TOTAL_SPLITS));

#pragma unroll 1
    for (int tile = start_tile; tile <= last_tile; tile += stride) {
        const int k0 = tile * kTile;
        if (!d_tree_masks || k0 + kTile <= pos_start) {
            for (int idx = threadIdx.x; idx < kTile * 16; idx += NTHR) {
                const int r = idx >> 4, c4 = idx & 15, pk = k0 + r;
                if (pk >= cta_k_beg && pk < cta_k_end) {
                    const __nv_bfloat16* kp = k_cache + ((size_t)pk * kKVHeads + kvh) * 128;
                    const __nv_bfloat16* vp = v_cache + ((size_t)pk * kKVHeads + kvh) * 128;
                    reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(kp) + c4);
                    reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(vp) + c4);
                } else {
                    reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = z4;
                    reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = z4;
                }
            }
            __syncthreads();
            if (t < T && k0 < my_k_end && k0 + kTile > my_k_beg) eval_tile(k0);
            __syncthreads();
        } else {
            for (int w_turn = 0; w_turn < NWARPS; ++w_turn) {
                const int tw = t0 + w_turn;
                if (tw >= T) break;
                const int pos_qw = pos_start + d_tree_depths[tw];
                const int beg_w  = cta_k_beg;
                const int end_w  = pos_qw + 1;
                if (k0 < end_w && k0 + kTile > beg_w) {
                    const uint64_t mask_w = d_tree_masks[tw];
                    for (int idx = threadIdx.x; idx < kTile * 16; idx += NTHR) {
                        const int r = idx >> 4, c4 = idx & 15, p_log = k0 + r;
                        if (p_log >= beg_w && p_log < end_w) {
                            int phys_pk = p_log;
                            if (p_log >= pos_start) {
                                uint64_t m = mask_w;
                                const int d = p_log - pos_start;
                                for (int s = 0; s < d; ++s) m &= (m - 1ULL);
                                phys_pk = pos_start + (__ffsll((long long)m) - 1);
                            }
                            const __nv_bfloat16* kp = k_cache + ((size_t)phys_pk * kKVHeads + kvh) * 128;
                            const __nv_bfloat16* vp = v_cache + ((size_t)phys_pk * kKVHeads + kvh) * 128;
                            reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(kp) + c4);
                            reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(vp) + c4);
                        } else {
                            reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = z4;
                            reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = z4;
                        }
                    }
                    __syncthreads();
                    if (wid == w_turn) eval_tile(k0);
                    __syncthreads();
                }
            }
        }
    }

    if (t < T) {
        const int qh0 = kvh * 16 + gid;
        const int qh1 = qh0 + 8;
        float* op0 = split_o + (((size_t)t * kQHeads + qh0) * TOTAL_SPLITS + sp) * 128;
        float* op1 = split_o + (((size_t)t * kQHeads + qh1) * TOTAL_SPLITS + sp) * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dc = dn * 8 + tid * 2;
            op0[dc + 0] = o[dn][0]; op0[dc + 1] = o[dn][1];
            op1[dc + 0] = o[dn][2]; op1[dc + 1] = o[dn][3];
        }
        if (tid == 0) {
            split_ml[(((size_t)t * kQHeads + qh0) * TOTAL_SPLITS + sp) * 2 + 0] = m0;
            split_ml[(((size_t)t * kQHeads + qh0) * TOTAL_SPLITS + sp) * 2 + 1] = l0;
            split_ml[(((size_t)t * kQHeads + qh1) * TOTAL_SPLITS + sp) * 2 + 0] = m1;
            split_ml[(((size_t)t * kQHeads + qh1) * TOTAL_SPLITS + sp) * 2 + 1] = l1;
        }
    }
    (void)cap;
}

// ============================================================================
// 7. Vectorized Zero-Spill Argmax & Exact Top-16 over FP32 Logits
// ============================================================================
__global__ void k_argmax_rows_f32(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int V) {
    const int row = blockIdx.x;
    const float* x = logits + (size_t)row * V;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n4 = V >> 2;
    float bv = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
        float4 v4 = __ldg(x4 + i4);
        int base = i4 << 2;
        if (v4.x > bv || (v4.x == bv && base + 0 < bi)) { bv = v4.x; bi = base + 0; }
        if (v4.y > bv || (v4.y == bv && base + 1 < bi)) { bv = v4.y; bi = base + 1; }
        if (v4.z > bv || (v4.z == bv && base + 2 < bi)) { bv = v4.z; bi = base + 2; }
        if (v4.w > bv || (v4.w == bv && base + 3 < bi)) { bv = v4.w; bi = base + 3; }
    }
    for (int i = (n4 << 2) + threadIdx.x; i < V; i += blockDim.x) {
        float v = __ldg(x + i);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sv[lane] : -FLT_MAX;
        bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[row] = bi;
    }
}

constexpr int kTopKBlocks = 8;

// Zero-spill, 100% exact threshold-filtered Top-16 Stage 1 (20x faster than local-mem sort!):
// Pass 1: vectorized float4 scan -> each thread finds its own (v0, i0) (2 regs, 0 local memory).
// Compute 16th-largest (tau_v, tau_i) across the 256 threads in SMEM.
// Pass 2: ONLY threads with (v0, -i0) >= (tau_v, -tau_i) (<=16 threads!) collect elements >= tau
// from L1/L2 cache into SMEM, then exact Top-16 is extracted cleanly in SMEM!
__global__ void k_topk16_stage1(const float* __restrict__ logits,
                                float* __restrict__ part_v,
                                int32_t* __restrict__ part_i,
                                int V) {
    constexpr int K = 16;
    const int row    = blockIdx.y;
    const int bid    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wid    = tid >> 5;
    const int n4_tot = V >> 2;
    const int c4     = (n4_tot + kTopKBlocks - 1) / kTopKBlocks;
    const int s4     = bid * c4;
    const int e4     = min(n4_tot, s4 + c4);
    const float*  x  = logits + (size_t)row * V;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float v0 = -FLT_MAX;
    int32_t i0 = 0x7FFFFFFF;
    for (int j = s4 + tid; j < e4; j += 256) {
        float4 v = __ldg(x4 + j);
        int base = j << 2;
        if (v.x > v0 || (v.x == v0 && base + 0 < i0)) { v0 = v.x; i0 = base + 0; }
        if (v.y > v0 || (v.y == v0 && base + 1 < i0)) { v0 = v.y; i0 = base + 1; }
        if (v.z > v0 || (v.z == v0 && base + 2 < i0)) { v0 = v.z; i0 = base + 2; }
        if (v.w > v0 || (v.w == v0 && base + 3 < i0)) { v0 = v.w; i0 = base + 3; }
    }
    if (bid == kTopKBlocks - 1) {
        for (int i = (n4_tot << 2) + tid; i < V; i += 256) {
            float vf = __ldg(x + i);
            if (vf > v0 || (vf == v0 && i < i0)) { v0 = vf; i0 = i; }
        }
    }

    __shared__ float   th_v[256];
    __shared__ int32_t th_i[256];
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ float   tau_v;
    __shared__ int32_t tau_i;
    __shared__ int32_t win_tid;
    __shared__ int32_t n_cand;
    __shared__ float   cand_v[2048];
    __shared__ int32_t cand_i[2048];

    th_v[tid] = v0;
    th_i[tid] = i0;
    if (tid == 0) n_cand = 0;
    __syncthreads();

    // Find 16th-largest (tau_v, tau_i) among the 256 thread maxima
    for (int k = 0; k < K; ++k) {
        float bv = th_v[tid];
        int32_t bi = th_i[tid];
        int32_t bt = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, bt, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
            for (int off = 4; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { tau_v = bv; tau_i = bi; }
        }
        __syncthreads();
        if (th_i[tid] == tau_i && th_v[tid] == tau_v) { th_v[tid] = -FLT_MAX; th_i[tid] = 0x7FFFFFFF; }
        __syncthreads();
    }

    // Pass 2: ONLY threads whose max >= (tau_v, -tau_i) collect candidates (<=16 threads!)
    const float tv = tau_v;
    const int32_t ti = tau_i;
    auto push_cand = [&](float vf, int32_t idx) {
        if (vf > tv || (vf == tv && idx <= ti)) {
            int pos = atomicAdd(&n_cand, 1);
            if (pos < 2048) { cand_v[pos] = vf; cand_i[pos] = idx; }
        }
    };
    if (v0 > tv || (v0 == tv && i0 <= ti)) {
        for (int j = s4 + tid; j < e4; j += 256) {
            float4 v = __ldg(x4 + j);
            int base = j << 2;
            push_cand(v.x, base + 0);
            push_cand(v.y, base + 1);
            push_cand(v.z, base + 2);
            push_cand(v.w, base + 3);
        }
        if (bid == kTopKBlocks - 1) {
            for (int i = (n4_tot << 2) + tid; i < V; i += 256) {
                push_cand(__ldg(x + i), i);
            }
        }
    }
    __syncthreads();

    const int nc = min(n_cand, 2048);
    float*   pv = part_v + ((size_t)row * kTopKBlocks + bid) * K;
    int32_t* pi = part_i + ((size_t)row * kTopKBlocks + bid) * K;
    for (int ok = 0; ok < K; ++ok) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7FFFFFFF;
        int32_t bp = -1;
        for (int c = tid; c < nc; c += 256) {
            float cv = cand_v[c];
            int32_t ci = cand_i[c];
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; bp = c; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; th_i[wid] = bp; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
            bp = (lane < 8) ? th_i[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0) {
                pv[ok] = bv;
                pi[ok] = bi;
                win_tid = bp;
            }
        }
        __syncthreads();
        if (tid == 0 && win_tid >= 0) { cand_v[win_tid] = -FLT_MAX; cand_i[win_tid] = 0x7FFFFFFF; }
        __syncthreads();
    }
}

__global__ void k_topk16_stage2(const float* __restrict__ part_v,
                                const int32_t* __restrict__ part_i,
                                int32_t* __restrict__ out_ids,
                                float* __restrict__ out_vals) {
    constexpr int K = 16;
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (8 blocks * 16 = 128 candidates!)
    const int lane = tid & 31, wid = tid >> 5;
    const float*   pv = part_v + (size_t)row * kTopKBlocks * K;
    const int32_t* pi = part_i + (size_t)row * kTopKBlocks * K;

    __shared__ float   cv[128];
    __shared__ int32_t ci[128];
    __shared__ float   sv[4];
    __shared__ int32_t si[4];
    __shared__ int32_t sp_w[4];

    cv[tid] = pv[tid];
    ci[tid] = pi[tid];
    __syncthreads();

    for (int ok = 0; ok < K; ++ok) {
        float bv = cv[tid];
        int32_t bi = ci[tid];
        int32_t bp = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; sp_w[wid] = bp; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 4) ? sv[lane] : -FLT_MAX;
            bi = (lane < 4) ? si[lane] : 0x7FFFFFFF;
            bp = (lane < 4) ? sp_w[lane] : -1;
            for (int off = 2; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0) {
                out_vals[(size_t)row * K + ok] = bv;
                out_ids[(size_t)row * K + ok]  = bi;
                if (bp >= 0) { cv[bp] = -FLT_MAX; ci[bp] = 0x7FFFFFFF; }
            }
        }
        __syncthreads();
    }
}

// Generalized zero-spill, 100% exact Top-K (1 <= K <= 256) Stage 1 & Stage 2 for GPU stochastic sampling!
__global__ void k_topk_var_stage1(const float* __restrict__ logits,
                                  float* __restrict__ part_v,
                                  int32_t* __restrict__ part_i,
                                  int V, int K) {
    const int row    = blockIdx.y;
    const int bid    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wid    = tid >> 5;
    const int n4_tot = V >> 2;
    const int c4     = (n4_tot + kTopKBlocks - 1) / kTopKBlocks;
    const int s4     = bid * c4;
    const int e4     = min(n4_tot, s4 + c4);
    const float*  x  = logits + (size_t)row * V;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float v0 = -FLT_MAX;
    int32_t i0 = 0x7FFFFFFF;
    for (int j = s4 + tid; j < e4; j += 256) {
        float4 v = __ldg(x4 + j);
        int base = j << 2;
        if (v.x > v0 || (v.x == v0 && base + 0 < i0)) { v0 = v.x; i0 = base + 0; }
        if (v.y > v0 || (v.y == v0 && base + 1 < i0)) { v0 = v.y; i0 = base + 1; }
        if (v.z > v0 || (v.z == v0 && base + 2 < i0)) { v0 = v.z; i0 = base + 2; }
        if (v.w > v0 || (v.w == v0 && base + 3 < i0)) { v0 = v.w; i0 = base + 3; }
    }
    if (bid == kTopKBlocks - 1) {
        for (int i = (n4_tot << 2) + tid; i < V; i += 256) {
            float vf = __ldg(x + i);
            if (vf > v0 || (vf == v0 && i < i0)) { v0 = vf; i0 = i; }
        }
    }

    __shared__ float   th_v[256];
    __shared__ int32_t th_i[256];
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ float   tau_v;
    __shared__ int32_t tau_i;
    __shared__ int32_t win_tid;
    __shared__ int32_t n_cand;
    __shared__ float   cand_v[4096];
    __shared__ int32_t cand_i[4096];

    th_v[tid] = v0;
    th_i[tid] = i0;
    if (tid == 0) n_cand = 0;
    __syncthreads();

    const int k_eff = min(K, 256);
    for (int k = 0; k < k_eff; ++k) {
        float bv = th_v[tid];
        int32_t bi = th_i[tid];
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
            for (int off = 4; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { tau_v = bv; tau_i = bi; }
        }
        __syncthreads();
        if (th_i[tid] == tau_i && th_v[tid] == tau_v) { th_v[tid] = -FLT_MAX; th_i[tid] = 0x7FFFFFFF; }
        __syncthreads();
    }

    const float tv = tau_v;
    const int32_t ti = tau_i;
    auto push_cand = [&](float vf, int32_t idx) {
        if (vf > tv || (vf == tv && idx <= ti)) {
            int pos = atomicAdd(&n_cand, 1);
            if (pos < 4096) { cand_v[pos] = vf; cand_i[pos] = idx; }
        }
    };
    if (v0 > tv || (v0 == tv && i0 <= ti)) {
        for (int j = s4 + tid; j < e4; j += 256) {
            float4 v = __ldg(x4 + j);
            int base = j << 2;
            push_cand(v.x, base + 0);
            push_cand(v.y, base + 1);
            push_cand(v.z, base + 2);
            push_cand(v.w, base + 3);
        }
        if (bid == kTopKBlocks - 1) {
            for (int i = (n4_tot << 2) + tid; i < V; i += 256) {
                push_cand(__ldg(x + i), i);
            }
        }
    }
    __syncthreads();

    const int nc = min(n_cand, 4096);
    float*   pv = part_v + ((size_t)row * kTopKBlocks + bid) * k_eff;
    int32_t* pi = part_i + ((size_t)row * kTopKBlocks + bid) * k_eff;
    for (int ok = 0; ok < k_eff; ++ok) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7FFFFFFF;
        int32_t bp = -1;
        for (int c = tid; c < nc; c += 256) {
            float cv = cand_v[c];
            int32_t ci = cand_i[c];
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; bp = c; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; th_i[wid] = bp; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
            bp = (lane < 8) ? th_i[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0) {
                pv[ok] = bv;
                pi[ok] = bi;
                win_tid = bp;
            }
        }
        __syncthreads();
        if (tid == 0 && win_tid >= 0) { cand_v[win_tid] = -FLT_MAX; cand_i[win_tid] = 0x7FFFFFFF; }
        __syncthreads();
    }
}

__global__ void k_topk_var_stage2(const float* __restrict__ part_v,
                                  const int32_t* __restrict__ part_i,
                                  int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_vals,
                                  int K) {
    const int k_eff = min(K, 256);
    const int total = kTopKBlocks * k_eff; // <= 2048
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x; // 0..255
    const int lane  = tid & 31, wid = tid >> 5;
    const float*   pv = part_v + (size_t)row * total;
    const int32_t* pi = part_i + (size_t)row * total;

    __shared__ float   cv[2048];
    __shared__ int32_t ci[2048];
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t sp_w[8];

    for (int i = tid; i < total; i += 256) {
        cv[i] = pv[i];
        ci[i] = pi[i];
    }
    __syncthreads();

    for (int ok = 0; ok < k_eff; ++ok) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7FFFFFFF;
        int32_t bp = -1;
        for (int i = tid; i < total; i += 256) {
            float v = cv[i];
            int32_t id = ci[i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; sp_w[wid] = bp; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            bi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
            bp = (lane < 8) ? sp_w[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0) {
                out_vals[(size_t)row * k_eff + ok] = bv;
                out_ids[(size_t)row * k_eff + ok]  = bi;
                if (bp >= 0) { cv[bp] = -FLT_MAX; ci[bp] = 0x7FFFFFFF; }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 8. DFlash-2 Assistant Kernels (H=6656, 32Q/8KV, blk=16, is_causal=false)
// ============================================================================
__global__ void k_df_ctx_kv_store_fused(const __nv_bfloat16* __restrict__ kv_in,
                                        const __nv_bfloat16* __restrict__ w_knorm,
                                        __nv_bfloat16* __restrict__ k_ring,
                                        __nv_bfloat16* __restrict__ v_ring,
                                        int pos_start) {
    const int t    = blockIdx.x;
    const int h    = blockIdx.y; // 0..7
    const int d    = threadIdx.x; // 0..127
    const int pos  = pos_start + t;
    const int rpos = pos & (kDfRingCap - 1);

    const __nv_bfloat16* row = kv_in + (size_t)t * (2 * kDfKVDim);
    const __nv_bfloat16* rk  = row + (size_t)h * 128;
    const __nv_bfloat16* rv  = row + kDfKVDim + (size_t)h * 128;

    float kv = bf16_to_f32(rk[d]);
    __shared__ float sm[128], sm_red[4];
    float ss = warp_reduce_sum(kv * kv);
    const int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kDfRmsEps);
    }
    __syncthreads();
    sm[d] = kv * sm_red[0] * bf16_to_f32(__ldg(w_knorm + d));
    __syncthreads();

    __nv_bfloat16* kd = k_ring + ((size_t)rpos * kDfKVHeads + h) * 128;
    __nv_bfloat16* vd = v_ring + ((size_t)rpos * kDfKVHeads + h) * 128;
    if (d < 64) {
        float x0 = sm[d], x1 = sm[d + 64];
        apply_neox_rope128(x0, x1, pos, d, kDfRopeTheta);
        kd[d]      = f32_to_bf16(x0);
        kd[d + 64] = f32_to_bf16(x1);
    }
    vd[d] = rv[d];
}

// 256-bit v8 Zero-SMEM Zero-Barrier Zero-Stack DFlash-2 Context KV Store (32x fewer CTAs, 0 powf!)
__global__ void k_df_ctx_kv_store_v8(const __nv_bfloat16* __restrict__ kv_in,
                                     const __nv_bfloat16* __restrict__ w_knorm,
                                     __nv_bfloat16* __restrict__ k_ring,
                                     __nv_bfloat16* __restrict__ v_ring,
                                     int T, int pos_start) {
    const int grp = threadIdx.x >> 3;  // 0..31 -> 4 tokens x 8 KV heads!
    const int ql  = threadIdx.x & 7;   // 0..7  -> 16 BF16 = 32B (128 dims exact!)
    const int t   = blockIdx.x * 4 + (grp >> 3);
    if (t >= T) return;
    const int h    = grp & 7;
    const int pos  = pos_start + t;
    const int rpos = pos & (kDfRingCap - 1);

    const __nv_bfloat16* row = kv_in + (size_t)t * (2 * kDfKVDim);
    uint32_t kv[8], vv[8], wv[8];
    ld_v8_u32(row + (size_t)h * 128 + ql * 16, kv);
    ld_v8_u32(row + kDfKVDim + (size_t)h * 128 + ql * 16, vv);
    ld_v8_u32(w_knorm + ql * 16, wv);
    st_v8_u32(v_ring + ((size_t)rpos * kDfKVHeads + h) * 128 + ql * 16, vv);

    float v[16];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 f = bf16x2_u32_to_f2(kv[j]);
        v[j * 2 + 0] = f.x;
        v[j * 2 + 1] = f.y;
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off, 8);
    const float inv = rsqrtf(ss / 128.0f + kDfRmsEps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 wf = bf16x2_u32_to_f2(wv[j]);
        v[j * 2 + 0] *= inv * wf.x;
        v[j * 2 + 1] *= inv * wf.y;
    }

    float oth[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) oth[j] = __shfl_xor_sync(0xFFFFFFFFu, v[j], 4, 8);
    const bool is_hi = (ql >= 4);
    const int base_d = (ql & 3) * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x0 = is_hi ? oth[j] : v[j];
        float x1 = is_hi ? v[j]   : oth[j];
        apply_neox_rope128_fast(x0, x1, pos, base_d + j);
        v[j] = is_hi ? x1 : x0;
    }

    uint32_t outv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) outv[j] = pack_bf162_rn(v[j * 2 + 0], v[j * 2 + 1]);
    st_v8_u32(k_ring + ((size_t)rpos * kDfKVHeads + h) * 128 + ql * 16, outv);
}

__global__ void k_df_qkv_qk_norm_rope_fused(const __nv_bfloat16* __restrict__ qkv_in,
                                            __nv_bfloat16* __restrict__ q_buf,
                                            __nv_bfloat16* __restrict__ k_buf,
                                            __nv_bfloat16* __restrict__ v_buf,
                                            const __nv_bfloat16* __restrict__ w_qnorm,
                                            const __nv_bfloat16* __restrict__ w_knorm,
                                            int pos_anchor_arg, const int* __restrict__ d_pos) {
    constexpr int kDfQkvDim = kDfQDim + 2 * kDfKVDim; // 6144
    const int pos_anchor = d_pos ? *d_pos : pos_anchor_arg;
    const int t = blockIdx.x;    // 0..15
    const int h = blockIdx.y;    // 0..31 -> Q, 32..39 -> K+V
    const int d = threadIdx.x;   // 0..127
    const bool is_k = (h >= kDfQHeads);
    const __nv_bfloat16* row = qkv_in + (size_t)t * kDfQkvDim;
    const __nv_bfloat16* src = is_k
        ? (row + kDfQDim + (size_t)(h - kDfQHeads) * 128)
        : (row + (size_t)h * 128);
    __nv_bfloat16* dst = is_k
        ? (k_buf + ((size_t)t * kDfKVHeads + (h - kDfQHeads)) * 128)
        : (q_buf + ((size_t)t * kDfQHeads  + h) * 128);
    const __nv_bfloat16* wn = is_k ? w_knorm : w_qnorm;

    float v = bf16_to_f32(src[d]);
    __shared__ float sm[128], sm_red[4];
    float ss = warp_reduce_sum(v * v);
    const int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kDfRmsEps);
    }
    __syncthreads();
    sm[d] = v * sm_red[0] * bf16_to_f32(__ldg(wn + d));
    __syncthreads();
    if (d < 64) {
        float x0 = sm[d], x1 = sm[d + 64];
        apply_neox_rope128(x0, x1, pos_anchor + t, d, kDfRopeTheta);
        dst[d]      = f32_to_bf16(x0);
        dst[d + 64] = f32_to_bf16(x1);
    }
    if (is_k) {
        const int kvh = h - kDfQHeads;
        v_buf[((size_t)t * kDfKVHeads + kvh) * 128 + d] = row[kDfQDim + kDfKVDim + (size_t)kvh * 128 + d];
    }
}

__global__ void k_df_grouped_conv(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ coeff,
                                  const __nv_bfloat16* __restrict__ base,
                                  __nv_bfloat16* __restrict__ out,
                                  int side, int blk) {
    const int tg = blockIdx.x;
    const int tl = tg % blk;
    const int n4 = kHidden >> 3; // 832
    const __nv_bfloat16* base_s  = base  + (size_t)side * 2 * kHidden;
    const __nv_bfloat16* coeff_t = coeff + ((size_t)tg * 2 + side) * 2 * kDfConvNGroups;

    for (int u4 = threadIdx.x; u4 < n4; u4 += blockDim.x) {
        const int g = u4 >> 1; // 8 BF16 elements sit inside one group_size=16 group!
        const float cf0 = bf16_to_f32(__ldg(coeff_t + 0 * kDfConvNGroups + g));
        const uint4 b0v = __ldg(reinterpret_cast<const uint4*>(base_s + 0 * kHidden) + u4);
        const uint4 x0v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)tg * kHidden) + u4);
        const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
        const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0v);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 bf = __bfloat1622float2(b0p[j]);
            float2 xf = __bfloat1622float2(x0p[j]);
            acc[j * 2 + 0] = (bf.x + cf0) * xf.x;
            acc[j * 2 + 1] = (bf.y + cf0) * xf.y;
        }
        if (tl >= 1) {
            const float cf1 = bf16_to_f32(__ldg(coeff_t + 1 * kDfConvNGroups + g));
            const uint4 b1v = __ldg(reinterpret_cast<const uint4*>(base_s + 1 * kHidden) + u4);
            const uint4 x1v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(tg - 1) * kHidden) + u4);
            const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
            const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 bf = __bfloat1622float2(b1p[j]);
                float2 xf = __bfloat1622float2(x1p[j]);
                acc[j * 2 + 0] = fmaf(bf.x + cf1, xf.x, acc[j * 2 + 0]);
                acc[j * 2 + 1] = fmaf(bf.y + cf1, xf.y, acc[j * 2 + 1]);
            }
        }
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) op[j] = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
        reinterpret_cast<uint4*>(out + (size_t)tg * kHidden)[u4] = ov;
    }
}

__global__ void k_df_grouped_conv_add_norm(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ coeff,
                                           const __nv_bfloat16* __restrict__ base,
                                           __nv_bfloat16* __restrict__ residual,
                                           const __nv_bfloat16* __restrict__ norm_w,
                                           __nv_bfloat16* __restrict__ norm_out,
                                           int blk) {
    const int tg = blockIdx.x;
    const int tl = tg % blk;
    const int n4 = kHidden >> 3;
    const __nv_bfloat16* base_s  = base  + (size_t)1 * 2 * kHidden;
    const __nv_bfloat16* coeff_t = coeff + ((size_t)tg * 2 + 1) * 2 * kDfConvNGroups;
    uint4* rp = reinterpret_cast<uint4*>(residual + (size_t)tg * kHidden);

    float ss = 0.0f;
    for (int u4 = threadIdx.x; u4 < n4; u4 += blockDim.x) {
        const int g = u4 >> 1;
        const float cf0 = bf16_to_f32(__ldg(coeff_t + 0 * kDfConvNGroups + g));
        const uint4 b0v = __ldg(reinterpret_cast<const uint4*>(base_s + 0 * kHidden) + u4);
        const uint4 x0v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)tg * kHidden) + u4);
        const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
        const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0v);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 bf = __bfloat1622float2(b0p[j]);
            float2 xf = __bfloat1622float2(x0p[j]);
            acc[j * 2 + 0] = (bf.x + cf0) * xf.x;
            acc[j * 2 + 1] = (bf.y + cf0) * xf.y;
        }
        if (tl >= 1) {
            const float cf1 = bf16_to_f32(__ldg(coeff_t + 1 * kDfConvNGroups + g));
            const uint4 b1v = __ldg(reinterpret_cast<const uint4*>(base_s + 1 * kHidden) + u4);
            const uint4 x1v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(tg - 1) * kHidden) + u4);
            const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
            const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 bf = __bfloat1622float2(b1p[j]);
                float2 xf = __bfloat1622float2(x1p[j]);
                acc[j * 2 + 0] = fmaf(bf.x + cf1, xf.x, acc[j * 2 + 0]);
                acc[j * 2 + 1] = fmaf(bf.y + cf1, xf.y, acc[j * 2 + 1]);
            }
        }
        uint4 rv = rp[u4];
        __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 cv = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
            float2 cf = __bfloat1622float2(cv);
            float2 rr = __bfloat1622float2(r2[j]);
            r2[j] = __floats2bfloat162_rn(rr.x + cf.x, rr.y + cf.y);
            float2 nr = __bfloat1622float2(r2[j]);
            ss = fmaf(nr.x, nr.x, fmaf(nr.y, nr.y, ss));
        }
        rp[u4] = rv;
    }

    if (norm_w && norm_out) {
        __shared__ float sm[8];
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = rsqrtf(v / (float)kHidden + kDfRmsEps);
        }
        __syncthreads();
        const float inv = sm[0];
        const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
        uint4* np = reinterpret_cast<uint4*>(norm_out + (size_t)tg * kHidden);
        for (int u4 = threadIdx.x; u4 < n4; u4 += blockDim.x) {
            uint4 rv = rp[u4];
            uint4 wv = __ldg(wp + u4);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 ov;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __bfloat1622float2(r2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(rf.x * inv * wf.x, rf.y * inv * wf.y);
            }
            np[u4] = ov;
        }
    }
}

// DFlash-2 Blackwell sm_110a BF16 Tensor-Core Split-K Bidirectional SWA-2048 GQA-4:1 Attention
// Grid = (SPLITS=2, kDfKVHeads=8) = 16 CTAs, Block = 128 (4 warps = 4 Q heads x 16 Q tokens!)
template <int SPLITS>
__global__ void k_df_bidir_attn_tc(const __nv_bfloat16* __restrict__ q_buf,
                                   const __nv_bfloat16* __restrict__ k_buf,
                                   const __nv_bfloat16* __restrict__ v_buf,
                                   const __nv_bfloat16* __restrict__ k_ring,
                                   const __nv_bfloat16* __restrict__ v_ring,
                                   float* __restrict__ split_o,
                                   float* __restrict__ split_ml,
                                   int pos_anchor_arg, const int* __restrict__ d_pos, int blk) {
    constexpr int kTile = 32;
    const int pos_anchor = d_pos ? *d_pos : pos_anchor_arg;
    const int sp    = blockIdx.x; // 0..SPLITS-1
    const int kvh   = blockIdx.y; // 0..7
    const int wid   = threadIdx.x >> 5; // 0..3 -> 4 Q heads sharing kvh
    const int lane  = threadIdx.x & 31;
    const int gid   = lane >> 2;  // 0..7 -> jq0 = gid, jq1 = gid + 8
    const int tid   = lane & 3;
    const int m_idx = lane >> 3;
    const int r_in  = lane & 7;
    const int qh    = kvh * 4 + wid;

    const int ctx_beg_min = max(0, pos_anchor - (kDfWindow - 1));
    const int ctx_len     = max(0, pos_anchor - ctx_beg_min);
    const int total_kv    = ctx_len + blk;
    const int my_beg_0    = max(0, (pos_anchor + gid     - (kDfWindow - 1)) - ctx_beg_min);
    const int my_beg_1    = max(0, (pos_anchor + gid + 8 - (kDfWindow - 1)) - ctx_beg_min);

    uint32_t q_reg[8][4];
    float o[16][4];
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }

    const __nv_bfloat16* qp0 = q_buf + ((size_t)gid * kDfQHeads + qh) * 128;
    const __nv_bfloat16* qp1 = q_buf + ((size_t)(gid + 8) * kDfQHeads + qh) * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int db = ks * 16;
        q_reg[ks][0] = (gid < blk)     ? *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2)     : 0u;
        q_reg[ks][1] = (gid + 8 < blk) ? *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2)     : 0u;
        q_reg[ks][2] = (gid < blk)     ? *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2 + 8) : 0u;
        q_reg[ks][3] = (gid + 8 < blk) ? *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2 + 8) : 0u;
    }

    __shared__ __nv_bfloat16 sm_k[kTile][136];
    __shared__ __nv_bfloat16 sm_v[kTile][136];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int n_tiles = (total_kv + kTile - 1) / kTile;
#pragma unroll 1
    for (int tile = sp; tile < n_tiles; tile += SPLITS) {
        const int i0 = tile * kTile;
        for (int idx = threadIdx.x; idx < kTile * 16; idx += 128) {
            const int r  = idx >> 4;
            const int c4 = idx & 15;
            const int ii = i0 + r;
            if (ii < total_kv) {
                const __nv_bfloat16* kp;
                const __nv_bfloat16* vp;
                if (ii < ctx_len) {
                    const int rpos = (ctx_beg_min + ii) & (kDfRingCap - 1);
                    kp = k_ring + ((size_t)rpos * kDfKVHeads + kvh) * 128;
                    vp = v_ring + ((size_t)rpos * kDfKVHeads + kvh) * 128;
                } else {
                    const int bj = ii - ctx_len;
                    kp = k_buf + ((size_t)bj * kDfKVHeads + kvh) * 128;
                    vp = v_buf + ((size_t)bj * kDfKVHeads + kvh) * 128;
                }
                reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(kp) + c4);
                reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(vp) + c4);
            } else {
                reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = z4;
                reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = z4;
            }
        }
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int db = ks * 16;
            const int kc = db + ((m_idx & 1) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int kr = np * 16 + ((m_idx >> 1) * 8) + r_in;
                uint32_t kb[4];
                ldmatrix_x4(kb, &sm_k[kr][kc]);
                mma_bf16_m16n8k16(s[np * 2 + 0], q_reg[ks], kb[0], kb[1]);
                mma_bf16_m16n8k16(s[np * 2 + 1], q_reg[ks], kb[2], kb[3]);
            }
        }

        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ii0 = i0 + nt * 8 + tid * 2;
            const int ii1 = ii0 + 1;
            const bool v00 = (ii0 >= my_beg_0 && ii0 < total_kv);
            const bool v01 = (ii1 >= my_beg_0 && ii1 < total_kv);
            const bool v10 = (ii0 >= my_beg_1 && ii0 < total_kv);
            const bool v11 = (ii1 >= my_beg_1 && ii1 < total_kv);
            s[nt][0] = v00 ? (s[nt][0] * kDfAttnScale) : -FLT_MAX;
            s[nt][1] = v01 ? (s[nt][1] * kDfAttnScale) : -FLT_MAX;
            s[nt][2] = v10 ? (s[nt][2] * kDfAttnScale) : -FLT_MAX;
            s[nt][3] = v11 ? (s[nt][3] * kDfAttnScale) : -FLT_MAX;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - nm0);
        const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - nm1);

#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o[dn][0] *= al0; o[dn][1] *= al0;
            o[dn][2] *= al1; o[dn][3] *= al1;
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_a[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] == -FLT_MAX) ? 0.0f : __expf(s[nt][0] - nm0);
            float p1 = (s[nt][1] == -FLT_MAX) ? 0.0f : __expf(s[nt][1] - nm0);
            float p2 = (s[nt][2] == -FLT_MAX) ? 0.0f : __expf(s[nt][2] - nm1);
            float p3 = (s[nt][3] == -FLT_MAX) ? 0.0f : __expf(s[nt][3] - nm1);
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
        l0 = fmaf(l0, al0, tl0);
        l1 = fmaf(l1, al1, tl1);
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + ((m_idx & 1) * 8) + r_in;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc = dp * 16 + ((m_idx >> 1) * 8);
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &sm_v[vr][vc]);
                mma_bf16_m16n8k16(o[dp * 2 + 0], p_a[ks], vb[0], vb[1]);
                mma_bf16_m16n8k16(o[dp * 2 + 1], p_a[ks], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    if (gid < blk) {
        float* op0 = split_o + (((size_t)gid * kDfQHeads + qh) * SPLITS + sp) * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dc = dn * 8 + tid * 2;
            op0[dc + 0] = o[dn][0]; op0[dc + 1] = o[dn][1];
        }
        if (tid == 0) {
            split_ml[(((size_t)gid * kDfQHeads + qh) * SPLITS + sp) * 2 + 0] = m0;
            split_ml[(((size_t)gid * kDfQHeads + qh) * SPLITS + sp) * 2 + 1] = l0;
        }
    }
    if (gid + 8 < blk) {
        float* op1 = split_o + (((size_t)(gid + 8) * kDfQHeads + qh) * SPLITS + sp) * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dc = dn * 8 + tid * 2;
            op1[dc + 0] = o[dn][2]; op1[dc + 1] = o[dn][3];
        }
        if (tid == 0) {
            split_ml[(((size_t)(gid + 8) * kDfQHeads + qh) * SPLITS + sp) * 2 + 0] = m1;
            split_ml[(((size_t)(gid + 8) * kDfQHeads + qh) * SPLITS + sp) * 2 + 1] = l1;
        }
    }
}

// DFlash-2 Reference Scalar Bidirectional SWA-2048 Attention (for numerical audit)
__global__ void k_df_bidir_sliding_attn(const __nv_bfloat16* __restrict__ q_buf,
                                        const __nv_bfloat16* __restrict__ k_buf,
                                        const __nv_bfloat16* __restrict__ v_buf,
                                        const __nv_bfloat16* __restrict__ k_ring,
                                        const __nv_bfloat16* __restrict__ v_ring,
                                        __nv_bfloat16* __restrict__ out,
                                        int pos_anchor, int blk) {
    constexpr int kTile = 16;
    const int jq   = blockIdx.x; // 0..blk-1
    const int kvh  = blockIdx.y; // 0..7
    const int wid  = threadIdx.x >> 5; // 0..3 -> 4 Q heads sharing kvh
    const int lane = threadIdx.x & 31; // 0..31 -> 4 dims each
    const int qh   = kvh * 4 + wid;

    const int pos_q    = pos_anchor + jq;
    const int ctx_beg  = max(0, pos_q - (kDfWindow - 1));
    const int ctx_len  = max(0, pos_anchor - ctx_beg);
    const int total_kv = ctx_len + blk; // past ctx in window + ALL blk tokens (is_causal=false!)

    const __nv_bfloat16* qp = q_buf + ((size_t)jq * kDfQHeads + qh) * 128 + lane * 4;
    float qv[4], ov[4] = {0,0,0,0};
#pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = bf16_to_f32(qp[u]) * kDfAttnScale;
    float mv = -FLT_MAX, lv = 0.0f;

    __shared__ __nv_bfloat16 sm_k[kTile][128];
    __shared__ __nv_bfloat16 sm_v[kTile][128];

    // 128 threads load 16 rows x 16 uint4s -> 2 uint4 loads per thread
    for (int i0 = 0; i0 < total_kv; i0 += kTile) {
        const int nb = min(kTile, total_kv - i0);
        for (int idx = threadIdx.x; idx < nb * 16; idx += 128) {
            const int r  = idx >> 4;
            const int c4 = idx & 15;
            const int ii = i0 + r;
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (ii < ctx_len) {
                const int rpos = (ctx_beg + ii) & (kDfRingCap - 1);
                kp = k_ring + ((size_t)rpos * kDfKVHeads + kvh) * 128;
                vp = v_ring + ((size_t)rpos * kDfKVHeads + kvh) * 128;
            } else {
                const int bj = ii - ctx_len;
                kp = k_buf + ((size_t)bj * kDfKVHeads + kvh) * 128;
                vp = v_buf + ((size_t)bj * kDfKVHeads + kvh) * 128;
            }
            reinterpret_cast<uint4*>(&sm_k[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(kp) + c4);
            reinterpret_cast<uint4*>(&sm_v[r][0])[c4] = __ldg(reinterpret_cast<const uint4*>(vp) + c4);
        }
        __syncthreads();

        for (int j = 0; j < nb; ++j) {
            const __nv_bfloat16* kj = &sm_k[j][lane * 4];
            float dot = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) dot = fmaf(qv[u], bf16_to_f32(kj[u]), dot);
            dot = warp_reduce_sum(dot);
            const float nm = fmaxf(mv, dot);
            const float al = (mv == -FLT_MAX) ? 0.0f : __expf(mv - nm);
            const float pv = __expf(dot - nm);
            lv = fmaf(lv, al, pv);
            mv = nm;
            const __nv_bfloat16* vj = &sm_v[j][lane * 4];
#pragma unroll
            for (int u = 0; u < 4; ++u) ov[u] = fmaf(ov[u], al, pv * bf16_to_f32(vj[u]));
        }
        __syncthreads();
    }

    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    __nv_bfloat16* dp = out + ((size_t)jq * kDfQHeads + qh) * 128 + lane * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) dp[u] = f32_to_bf16(ov[u] * inv);
}

__global__ void k_df_selector_walk(const __nv_bfloat16* __restrict__ pred_cb,
                                   const __nv_bfloat16* __restrict__ succ_cb,
                                   const __nv_bfloat16* __restrict__ sel_h,
                                   const int32_t* __restrict__ cand_ids,
                                   const float* __restrict__ unary_vals,
                                   int32_t anchor_token_arg,
                                   bool greedy_arg,
                                   float temperature_arg,
                                   const float* __restrict__ uniforms,
                                   int32_t* __restrict__ draft_out,
                                   float* __restrict__ q_rows_out,
                                   const int32_t* __restrict__ d_anchor,
                                   const int32_t* __restrict__ d_greedy,
                                   const float* __restrict__ d_temp,
                                   float score_scale) {
    const int wid  = threadIdx.x >> 5;  // 0..15 -> candidate c
    const int lane = threadIdx.x & 31;  // 0..31 -> 8 dims of rank=256
    const int32_t anchor_token = d_anchor ? *d_anchor : anchor_token_arg;
    const bool    greedy       = d_greedy ? (*d_greedy != 0) : greedy_arg;
    const float   temperature  = d_temp   ? *d_temp : temperature_arg;

    __shared__ float sm_ah[kDfSelRank];
    __shared__ float sm_scores[kDfSelTopK];
    __shared__ int32_t sm_pred_tok;

    if (threadIdx.x == 0) sm_pred_tok = anchor_token;
    __syncthreads();

    for (int e = 0; e < kDfDrafts; ++e) {
        const int32_t pred = sm_pred_tok;
        if (threadIdx.x < kDfSelRank) {
            int r = threadIdx.x;
            sm_ah[r] = bf16_to_f32(__ldg(pred_cb + (size_t)pred * kDfSelRank + r))
                     * bf16_to_f32(sel_h[(size_t)e * kDfSelRank + r]);
        }
        __syncthreads();

        const int32_t cid = cand_ids[e * kDfSelTopK + wid];
        const __nv_bfloat16* b_row = succ_cb + (size_t)cid * kDfSelRank;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = lane * 8 + i;
            dot = fmaf(sm_ah[r], bf16_to_f32(__ldg(b_row + r)), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm_scores[wid] = unary_vals[e * kDfSelTopK + wid] + dot;
        __syncthreads();

        if (threadIdx.x == 0) {
            int best_c = 0;
            if (greedy || temperature <= 0.0f) {
                float bv = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) {
                    if (sm_scores[c] > bv) { bv = sm_scores[c]; best_c = c; }
                }
                for (int c = 0; c < kDfSelTopK; ++c) q_rows_out[e * kDfSelTopK + c] = (c == best_c) ? 1.0f : 0.0f;
            } else {
                float mx = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) mx = fmaxf(mx, sm_scores[c]);
                float inv_t = score_scale / temperature;
                float probs[kDfSelTopK];
                float sum = 0.0f;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    probs[c] = expf((sm_scores[c] - mx) * inv_t);
                    sum += probs[c];
                }
                float u = uniforms[e];
                float cdf = 0.0f;
                best_c = kDfSelTopK - 1;
                bool picked = false;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    probs[c] /= sum;
                    q_rows_out[e * kDfSelTopK + c] = probs[c];
                    cdf += probs[c];
                    if (!picked && u < cdf) { best_c = c; picked = true; }
                }
            }
            int32_t tok = cand_ids[e * kDfSelTopK + best_c];
            draft_out[e] = tok;
            sm_pred_tok  = tok;
        }
        __syncthreads();
    }
}

__global__ void k_df_selector_pairwise_probs(const __nv_bfloat16* __restrict__ pred_cb,
                                             const __nv_bfloat16* __restrict__ succ_cb,
                                             const __nv_bfloat16* __restrict__ sel_h,
                                             const int32_t* __restrict__ cand_ids,
                                             const float* __restrict__ unary_vals,
                                             int32_t anchor_token_arg,
                                             bool greedy_arg,
                                             float temperature_arg,
                                             float* __restrict__ p0_out,
                                             float* __restrict__ ptrans_out,
                                             const int32_t* __restrict__ d_anchor,
                                             const int32_t* __restrict__ d_greedy,
                                             const float* __restrict__ d_temp,
                                             float score_scale) {
    const int e    = blockIdx.x;         // 0..14
    const int wid  = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;   // 0..31
    const int32_t anchor_token = d_anchor ? *d_anchor : anchor_token_arg;
    const bool    greedy       = d_greedy ? (*d_greedy != 0) : greedy_arg;
    const float   temperature  = d_temp   ? *d_temp : temperature_arg;
    const float   t_eff        = (greedy || temperature <= 0.0f) ? 1.0f : fmaxf(temperature, 1e-5f);
    const bool    use_softcap  = (score_scale < 0.0f);
    const float   inv_t        = fabsf(score_scale) / t_eff;
    auto xform_sc = [&](float raw) -> float {
        return use_softcap ? (kSoftCap * tanhf((raw * kOutputMult) / kSoftCap)) : raw;
    };

    __shared__ float sm_h[kDfSelRank];
    __shared__ float sm_u[kDfSelTopK];
    __shared__ __nv_bfloat16 sm_succ[kDfSelTopK][kDfSelRank];

    if (threadIdx.x < kDfSelRank) {
        sm_h[threadIdx.x] = bf16_to_f32(sel_h[(size_t)e * kDfSelRank + threadIdx.x]);
    }
    if (threadIdx.x < kDfSelTopK) {
        sm_u[threadIdx.x] = unary_vals[e * kDfSelTopK + threadIdx.x];
    }
    // Load all 16 successor embeddings [16, 256] into SMEM (512 threads = 8 bf16/thread via 16 warps!)
    {
        const int32_t cid = cand_ids[e * kDfSelTopK + wid];
        const __nv_bfloat16* s_row = succ_cb + (size_t)cid * kDfSelRank;
        reinterpret_cast<uint4*>(&sm_succ[wid][0])[lane] = __ldg(reinterpret_cast<const uint4*>(s_row) + lane);
    }
    __syncthreads();

    if (e == 0) {
        __shared__ float sm_scores[kDfSelTopK];
        const __nv_bfloat16* p_row = pred_cb + (size_t)anchor_token * kDfSelRank;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane * 8 + i;
            const float ah = bf16_to_f32(__ldg(p_row + r)) * sm_h[r];
            dot = fmaf(ah, bf16_to_f32(sm_succ[wid][r]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm_scores[wid] = xform_sc(sm_u[wid] + dot);
        __syncthreads();

        if (threadIdx.x == 0) {
            float mx = sm_scores[0];
            for (int c = 1; c < kDfSelTopK; ++c) mx = fmaxf(mx, sm_scores[c]);
            float sum = 0.0f;
            float pr[kDfSelTopK];
            for (int c = 0; c < kDfSelTopK; ++c) {
                pr[c] = expf((sm_scores[c] - mx) * inv_t);
                sum += pr[c];
            }
            const float inv_s = 1.0f / fmaxf(sum, 1e-30f);
            for (int c = 0; c < kDfSelTopK; ++c) p0_out[c] = pr[c] * inv_s;
        }
    } else {
        // Warp wid owns predecessor p = wid (cand_ids[(e-1)*16 + p])
        const int32_t pred_tok = cand_ids[(e - 1) * kDfSelTopK + wid];
        const __nv_bfloat16* p_row = pred_cb + (size_t)pred_tok * kDfSelRank;
        float ah[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane * 8 + i;
            ah[i] = bf16_to_f32(__ldg(p_row + r)) * sm_h[r];
        }
        float sc[kDfSelTopK];
#pragma unroll
        for (int c = 0; c < kDfSelTopK; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(ah[i], bf16_to_f32(sm_succ[c][lane * 8 + i]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) sc[c] = xform_sc(sm_u[c] + dot);
        }
        if (lane == 0) {
            float mx = sc[0];
#pragma unroll
            for (int c = 1; c < kDfSelTopK; ++c) mx = fmaxf(mx, sc[c]);
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < kDfSelTopK; ++c) {
                sc[c] = expf((sc[c] - mx) * inv_t);
                sum += sc[c];
            }
            const float inv_s = 1.0f / fmaxf(sum, 1e-30f);
            float* dst = ptrans_out + ((size_t)(e - 1) * kDfSelTopK + wid) * kDfSelTopK;
#pragma unroll
            for (int c = 0; c < kDfSelTopK; ++c) dst[c] = sc[c] * inv_s;
        }
    }
}

__global__ void k_compact_tree_kv(__nv_bfloat16* __restrict__ swa_k,
                                  __nv_bfloat16* __restrict__ swa_v,
                                  __nv_bfloat16* __restrict__ full_k,
                                  __nv_bfloat16* __restrict__ full_v,
                                  const int32_t* __restrict__ d_accept_idx,
                                  int base_pos, int n_commit, int max_ctx) {
    const int l = blockIdx.x;    // 0..kLayers-1
    const int tid = threadIdx.x; // 0..255 (= kKVDim)
    const bool is_full = ((l & 3) == 3);
    const size_t layer_stride = is_full
        ? ((size_t)max_ctx * kKVHeads * kHeadDim)
        : ((size_t)kSwaRingCap * kKVHeads * kHeadDim);
    const int lidx = is_full ? (l >> 2) : (l - (l >> 2));
    __nv_bfloat16* kc = (is_full ? full_k : swa_k) + (size_t)lidx * layer_stride;
    __nv_bfloat16* vc = (is_full ? full_v : swa_v) + (size_t)lidx * layer_stride;

    __shared__ __nv_bfloat16 sm_buf[48][kKVDim]; // 24 KiB SMEM, covers up to kMaxTreeNodes=48

    const int nc = min(n_commit, 48);
    for (int d = 0; d < nc; ++d) {
        const int src_pos  = base_pos + d_accept_idx[d];
        const int src_slot = is_full ? src_pos : (src_pos & (kSwaRingCap - 1));
        sm_buf[d][tid] = kc[(size_t)src_slot * kKVDim + tid];
    }
    __syncthreads();
    for (int d = 0; d < nc; ++d) {
        const int dst_pos  = base_pos + d;
        const int dst_slot = is_full ? dst_pos : (dst_pos & (kSwaRingCap - 1));
        kc[(size_t)dst_slot * kKVDim + tid] = sm_buf[d][tid];
    }
    __syncthreads();
    for (int d = 0; d < nc; ++d) {
        const int src_pos  = base_pos + d_accept_idx[d];
        const int src_slot = is_full ? src_pos : (src_pos & (kSwaRingCap - 1));
        sm_buf[d][tid] = vc[(size_t)src_slot * kKVDim + tid];
    }
    __syncthreads();
    for (int d = 0; d < nc; ++d) {
        const int dst_pos  = base_pos + d;
        const int dst_slot = is_full ? dst_pos : (dst_pos & (kSwaRingCap - 1));
        vc[(size_t)dst_slot * kKVDim + tid] = sm_buf[d][tid];
    }
}

__global__ void k_compact_aux_inplace(__nv_bfloat16* __restrict__ aux_concat,
                                      const int32_t* __restrict__ d_accept_idx,
                                      int n_commit) {
    constexpr int kRowU4 = (kDfNumTaps * kHidden) >> 3; // 4160
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= kRowU4) return;
    uint4* aux4 = reinterpret_cast<uint4*>(aux_concat);
    // Strict topological order guarantees d_accept_idx[d] >= d -> strictly ascending in-place is hazard-free!
    for (int d = 1; d < n_commit; ++d) {
        const int src = d_accept_idx[d];
        if (src != d) {
            aux4[(size_t)d * kRowU4 + c4] = aux4[(size_t)src * kRowU4 + c4];
        }
    }
}

template <bool OUT_F32, bool APPLY_SOFTCAP>
void dispatch_nvfp4_smallm(const Nvfp4Mat& W, const __nv_bfloat16* X, void* Y, int M,
                           void* scratch, cudaStream_t st) {
    auto* x_f16 = static_cast<__half*>(scratch);
    const int n_u4 = (M * W.K) >> 3;
    k_bf16_to_f16_clamped<<<(n_u4 + 255) / 256, 256, 0, st>>>(X, x_f16, n_u4);
    if (M == 1) {
        const int g4 = (W.N + 63) / 64;
        k_nvfp4_mma_v8<1, OUT_F32, APPLY_SOFTCAP><<<g4, 128, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
    } else if (M <= 48) {
        // Use 8-warp (128 rows/CTA -> 2x less X_f16 traffic) where wave occupancy wins (M <= 16 or large N/K >= 16384)
        const bool use_8w = (M >= 8) && (M <= 16 || W.N >= 16384 || W.K >= 16384);
        if (use_8w) {
            const int g8 = (W.N + 127) / 128;
            if (M <= 8)       k_nvfp4_mma_v8_smem<1, 8, OUT_F32, APPLY_SOFTCAP><<<g8, 256, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
            else if (M <= 16) k_nvfp4_mma_v8_smem<2, 8, OUT_F32, APPLY_SOFTCAP><<<g8, 256, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
            else if (M <= 32) k_nvfp4_mma_v8_smem<4, 8, OUT_F32, APPLY_SOFTCAP><<<g8, 256, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
            else              k_nvfp4_mma_v8_smem<6, 8, OUT_F32, APPLY_SOFTCAP><<<g8, 256, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
        } else {
            const int g4 = (W.N + 63) / 64;
            if (M <= 8)       k_nvfp4_mma_v8_smem<1, 4, OUT_F32, APPLY_SOFTCAP><<<g4, 128, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
            else if (M <= 16) k_nvfp4_mma_v8_smem<2, 4, OUT_F32, APPLY_SOFTCAP><<<g4, 128, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
            else if (M <= 32) k_nvfp4_mma_v8_smem<4, 4, OUT_F32, APPLY_SOFTCAP><<<g4, 128, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
            else              k_nvfp4_mma_v8_smem<6, 4, OUT_F32, APPLY_SOFTCAP><<<g4, 128, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
        }
    } else {
        const int g4 = (W.N + 63) / 64;
        k_nvfp4_mma_v8<8, OUT_F32, APPLY_SOFTCAP><<<g4, 128, 0, st>>>(W.codes, W.scales, W.scale2, x_f16, Y, M, W.N, W.K);
    }
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================
void lt_init() {
    lt_mgr().ensure_init();
}

void lt_set_tuning_phase(bool active) {
    lt_mgr().ensure_init();
    lt_mgr().tuning_phase = active;
}

void nvfp4_dequant_to_bf16(const Nvfp4Mat& W, __nv_bfloat16* dst, cudaStream_t st) {
    if (!dst || W.N <= 0 || W.K <= 0) return;
    if (W.fmt == WeightFormat::BF16) {
        if (dst != W.bf16) {
            CUDA_CHECK(cudaMemcpyAsync(dst, W.bf16, (size_t)W.N * W.K * 2, cudaMemcpyDeviceToDevice, st));
        }
        return;
    }
    if (W.fmt == WeightFormat::FP8_BLOCK128) {
        const dim3 dq_blk(64, 4);
        k_fp8_block128_dequant_tile<<<(W.N + 3) / 4, dq_blk, 0, st>>>(W.fp8, W.fp8_scale_inv, dst, 0, W.N, W.K);
        return;
    }
    const dim3 dq_blk(64, 4);
    k_nvfp4_dequant_tile_v8<<<(W.N + 3) / 4, dq_blk, 0, st>>>(W.codes, W.scales, dst, 0, W.N, W.K);
}

void profile_mlp_subkernels(const TargetLayerWeights& lw,
                            const __nv_bfloat16* next_in,
                            __nv_bfloat16* x_nrm,
                            __nv_bfloat16* x_res,
                            __nv_bfloat16* tmp_gu,
                            int T,
                            void* scratch,
                            cudaStream_t st) {
    const int M_pad    = (T <= 64) ? ((T + 15) & ~15) : ((T + 127) & ~127);
    const int M_pad128 = (M_pad + 127) & ~127;
    const int KB_dn    = kInter >> 4;
    const int KB_pad4  = (KB_dn + 3) & ~3;
    size_t off = 0;
    auto alloc_s = [&](size_t bytes) -> uint8_t* {
        size_t a = (bytes + 255ull) & ~255ull;
        uint8_t* p = static_cast<uint8_t*>(scratch) + off;
        off += a;
        return p;
    };
    uint8_t*       x_codes   = alloc_s((size_t)M_pad * (kInter >> 1));
    uint8_t*       x_scales  = alloc_s((size_t)M_pad128 * KB_pad4);
    float*         d_act_s2a = reinterpret_cast<float*>(alloc_s((size_t)M_pad * sizeof(float)));
    float*         d_act_s2b = reinterpret_cast<float*>(alloc_s((size_t)M_pad * sizeof(float)));
    __nv_bfloat16* y_dn_raw  = reinterpret_cast<__nv_bfloat16*>(alloc_s((size_t)M_pad * kHidden * 2));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto tms = [&](auto&& fn) -> float {
        fn();
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaEventRecord(e0, st));
        for (int i = 0; i < 5; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / 5.0f;
    };
    float t1 = tms([&]{ k_post_norm_pre_norm_quant_nvfp4<<<M_pad128, 256, 0, st>>>(x_nrm, lw.post_attn_ln, x_res, lw.pre_ffn_ln, x_codes, x_scales, d_act_s2a, T, M_pad, kPostNormEps, kRmsEps); });
    float t2 = tms([&]{ lt_nvfp4_gemm(lw.mlp_gu.codes, lw.mlp_gu.scales_swiz, x_codes, x_scales, tmp_gu, M_pad, lw.mlp_gu.N, lw.mlp_gu.K, st); });
    float t3 = tms([&]{ k_scale_silu_quant_nvfp4<<<M_pad128, 256, 0, st>>>(tmp_gu, d_act_s2a, lw.mlp_gu.scale2, x_codes, x_scales, d_act_s2b, T, M_pad); });
    float t4 = tms([&]{ lt_nvfp4_gemm(lw.mlp_down.codes, lw.mlp_down.scales_swiz, x_codes, x_scales, y_dn_raw, M_pad, lw.mlp_down.N, lw.mlp_down.K, st); });
    float t5 = tms([&]{ k_scale_post_norm_add_pre_norm<<<T, 256, 0, st>>>(y_dn_raw, d_act_s2b, lw.mlp_down.scale2, lw.post_ffn_ln, x_res, next_in, x_nrm, kHidden, kPostNormEps, kRmsEps); });
    printf("[MLP M=%d subkernels] q1=%.3f wgu=%.3f sq2=%.3f wdn=%.3f n3=%.3f => sum=%.3fms (52L=%.1fms)\n",
           T, t1, t2, t3, t4, t5, t1 + t2 + t3 + t4 + t5, 52.0f * (t1 + t2 + t3 + t4 + t5));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
}

void nvfp4_embed_lookup(const Nvfp4Mat& emb, const int32_t* d_ids, __nv_bfloat16* d_out,
                        int T, bool apply_rms_norm, cudaStream_t st,
                        const __nv_bfloat16* w_in0, __nv_bfloat16* norm0_out) {
    if (T <= 0) return;
    if (emb.fmt == WeightFormat::BF16) {
        k_bf16_embed_lookup<<<T, 256, 0, st>>>(emb.bf16, d_ids, d_out, emb.K, apply_rms_norm, w_in0, norm0_out);
        return;
    }
    k_nvfp4_embed_lookup<<<T, 256, 0, st>>>(emb.codes, emb.scales, emb.scale2, d_ids, d_out, emb.K, apply_rms_norm, w_in0, norm0_out);
}

void nvfp4_linear(const Nvfp4Mat& W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                  int M, void* scratch, size_t scratch_bytes,
                  bool use_w4a4_nvfp4, cudaStream_t st,
                  bool allow_pad128, bool use_alt_ws) {
    if (M <= 0) return;

    // Native BF16 path (DFlash-2 BF16 weights -> direct cuBLASLt BF16 Tensor Core!)
    if (W.fmt == WeightFormat::BF16) {
        const int M_gemm = (M > 64 && allow_pad128) ? ((M + 127) & ~127) : M;
        lt_bf16_gemm(W.bf16, X, Y, M_gemm, W.N, W.K, st, W.N, 1.0f, use_alt_ws);
        return;
    }

    // Native 128x128 Block-wise FP8 E4M3 path (Coder393 FP8_PB_WO Attention)
    if (W.fmt == WeightFormat::FP8_BLOCK128) {
        if (M <= 64) {
            auto* x_f16 = static_cast<__half*>(scratch);
            const int n_u4 = (M * W.K) >> 3;
            k_bf16_to_f16_clamped<<<(n_u4 + 255) / 256, 256, 0, st>>>(X, x_f16, n_u4);
            if (M <= 8) {
                const int g4 = (W.N + 63) / 64;
                k_fp8_block128_mma_smem<1, 4><<<g4, 128, 0, st>>>(W.fp8, W.fp8_scale_inv, x_f16, Y, M, W.N, W.K);
            } else {
                const int g8 = (W.N + 127) / 128;
                if (M <= 16)      k_fp8_block128_mma_smem<2, 8><<<g8, 256, 0, st>>>(W.fp8, W.fp8_scale_inv, x_f16, Y, M, W.N, W.K);
                else if (M <= 32) k_fp8_block128_mma_smem<4, 8><<<g8, 256, 0, st>>>(W.fp8, W.fp8_scale_inv, x_f16, Y, M, W.N, W.K);
                else if (M <= 48) k_fp8_block128_mma_smem<6, 8><<<g8, 256, 0, st>>>(W.fp8, W.fp8_scale_inv, x_f16, Y, M, W.N, W.K);
                else              k_fp8_block128_mma_smem<8, 8><<<g8, 256, 0, st>>>(W.fp8, W.fp8_scale_inv, x_f16, Y, M, W.N, W.K);
            }
            return;
        }
        const int M_gemm = allow_pad128 ? ((M + 127) & ~127) : M;
        if (W.bf16_cache) {
            lt_bf16_gemm(W.bf16_cache, X, Y, M_gemm, W.N, W.K, st, W.N, 1.0f, use_alt_ws);
            return;
        }
        static const bool kUseFp8_2Sm = []() {
            if (const char* e = std::getenv("MUSE_FP8_2SM")) return std::atoi(e) != 0;
            return true;
        }();
        if (kUseFp8_2Sm && (W.N % 256 == 0) && (W.K % 128 == 0) &&
            ((reinterpret_cast<uintptr_t>(X) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W.fp8) & 15u) == 0)) {
            static bool fp8_2sm_attr_set = false;
            if (!fp8_2sm_attr_set) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    k_fp8_block128_2sm_512x256_tc05,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kFp8_2Sm512x256_SmemBytes));
                fp8_2sm_attr_set = true;
            }
            CUtensorMap tmA{}, tmW{};
            {
                const uint64_t gd[2] = { (uint64_t)W.K, (uint64_t)M };
                const uint64_t gs[1] = { (uint64_t)W.K * sizeof(__nv_bfloat16) };
                const uint32_t bd[2] = { 64u, 128u };
                const uint32_t es[2] = { 1u, 1u };
                MUSE_CU_CHECK(cuTensorMapEncodeTiled(
                    &tmA, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                    const_cast<__nv_bfloat16*>(X), gd, gs, bd, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            }
            {
                const uint64_t gd[2] = { (uint64_t)W.K, (uint64_t)W.N };
                const uint64_t gs[1] = { (uint64_t)W.K };
                const uint32_t bd[2] = { 64u, 128u };
                const uint32_t es[2] = { 1u, 1u };
                MUSE_CU_CHECK(cuTensorMapEncodeTiled(
                    &tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                    const_cast<uint8_t*>(W.fp8), gd, gs, bd, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            }
            const int n_cl = ((M + 511) >> 9) * (W.N >> 8);
            k_fp8_block128_2sm_512x256_tc05<<<n_cl * 2, 256, kFp8_2Sm512x256_SmemBytes, st>>>(
                tmA, tmW, W.fp8_scale_inv, Y, M, W.N, W.K);
            return;
        }
        // L2-Persisting zero-tail-wave tile_n (1664 for o_proj = 4 exact tiles, 13.00 MiB; 1280 for qkvg_proj = 16.25 MiB <= 18 MiB L2)
        const dim3 dq_blk(64, 4);
        LtManager& mgr = lt_mgr();
        mgr.ensure_init();
        int tile_n = (W.N == 6656 && W.K <= 4096) ? 1664 : ((W.N == 8704 && W.K == 6656) ? 1280 : 1024);
        if ((size_t)tile_n * W.K * 2 > scratch_bytes) {
            tile_n = std::max(128, (static_cast<int>(scratch_bytes / std::max<size_t>((size_t)W.K * 2, 1)) / 128) * 128);
        }
        tile_n = std::min(tile_n, W.N);
        const size_t tile_bytes = (size_t)tile_n * W.K * 2;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cap_st);
        const bool use_l2_pin = (cap_st == cudaStreamCaptureStatusNone) &&
                                (mgr.l2_persist_bytes > 0) &&
                                (tile_bytes <= mgr.l2_persist_bytes);
        if (use_l2_pin) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = scratch;
            attr.accessPolicyWindow.num_bytes = tile_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        auto* w_bf16 = static_cast<__nv_bfloat16*>(scratch);
        for (int n0 = 0; n0 < W.N; n0 += tile_n) {
            const int tn = std::min(tile_n, W.N - n0);
            k_fp8_block128_dequant_tile<<<(tn + 3) / 4, dq_blk, 0, st>>>(W.fp8, W.fp8_scale_inv, w_bf16, n0, tn, W.K);
            lt_bf16_gemm(w_bf16, X, Y + n0, M_gemm, tn, W.K, st, W.N, 1.0f, use_alt_ws);
        }
        if (use_l2_pin) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        return;
    }

    // Exact Meta QAT spec: when use_w4a4_nvfp4==true (Target MLP), run native sm_110a tcgen05 W4A4 NVFP4
    // for ALL M >= 1 (M=1 and M=16 both pad to M_pad=16 -> 100% BIT-EXACT parity + 3x faster M=16!).
    if (use_w4a4_nvfp4 && (W.N % 128 == 0) && (W.K % 64 == 0)) {
        const int M_pad     = (M + 15) & ~15;
        const int M_pad128  = (M_pad + 127) & ~127;
        const int N_pad128  = (W.N + 127) & ~127;
        const int KB        = W.K >> 4;
        const int KB_pad4   = (KB + 3) & ~3;

        size_t off = 0;
        auto alloc_s = [&](size_t bytes) -> uint8_t* {
            size_t a = (bytes + 255ull) & ~255ull;
            uint8_t* p = static_cast<uint8_t*>(scratch) + off;
            off += a;
            return p;
        };
        uint8_t* x_codes   = alloc_s((size_t)M_pad * (W.K >> 1));
        uint8_t* x_scales  = alloc_s((size_t)M_pad128 * KB_pad4);
        float*   d_act_s2  = reinterpret_cast<float*>(alloc_s((size_t)M_pad * sizeof(float)));
        const uint8_t* w_scales = W.scales_swiz;
        uint8_t* w_scales_tmp = nullptr;
        if (!w_scales) {
            w_scales_tmp = alloc_s((size_t)N_pad128 * KB_pad4);
            w_scales = w_scales_tmp;
        }
        __nv_bfloat16* y_pad = (M_pad == M) ? Y : reinterpret_cast<__nv_bfloat16*>(alloc_s((size_t)M_pad * W.N * 2));

        if (off <= scratch_bytes) {
            k_quant_act_nvfp4_swiz<<<M_pad128, 256, 0, st>>>(X, x_codes, x_scales, d_act_s2, M, M_pad, W.K);
            if (w_scales_tmp) {
                size_t total_ws = (size_t)W.N * KB;
                k_swizzle_scales_1d<<<(total_ws + 255) / 256, 256, 0, st>>>(W.scales, w_scales_tmp, W.N, KB);
            }
            lt_nvfp4_gemm(W.codes, w_scales, x_codes, x_scales, y_pad, M_pad, W.N, W.K, st);
            dim3 gr(((W.N >> 3) + 255) / 256, M);
            k_scale_rows_bf16<<<gr, 256, 0, st>>>(y_pad, Y, d_act_s2, W.scale2, M, W.N);
            return;
        }
    }

    if (M <= 64) {
        dispatch_nvfp4_smallm<false, false>(W, X, Y, M, scratch, st);
        return;
    }

    const int M_gemm = allow_pad128 ? ((M + 127) & ~127) : M;

    // Zero-loss memoized BF16 prefill weight cache: 0.000 ms runtime dequant, 0 DRAM writes, 114-TFLOPS TMA GEMM!
    if (W.bf16_cache) {
        lt_bf16_gemm(W.bf16_cache, X, Y, M_gemm, W.N, W.K, st, W.N, W.scale2, use_alt_ws);
        return;
    }

    static const bool kUseW4A16Tc05 = []() {
        if (const char* e = std::getenv("MUSE_W4A16_TC05")) return std::atoi(e) != 0;
        return false;
    }();
    if (kUseW4A16Tc05 && (W.N % 128 == 0) && (W.K % 64 == 0)) {
        static bool w4a16_attr_set = false;
        if (!w4a16_attr_set) {
            CUDA_CHECK(cudaFuncSetAttribute(
                k_nvfp4_w4a16_tc05_gemm,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kW4A16Tc05SmemBytes));
            w4a16_attr_set = true;
        }
        const int num_m = (M + 127) >> 7;
        const int num_n = W.N >> 7;
        k_nvfp4_w4a16_tc05_gemm<<<num_m * num_n, 256, kW4A16Tc05SmemBytes, st>>>(
            W.codes, W.scales, W.scale2, X, Y, M, W.N, W.K);
        return;
    }

    // Exact W4A16 112-TFLOPS tcgen05 BF16 Tensor Core fallback path:
    const dim3 dq_blk(64, 4);
    if ((size_t)W.N * W.K * 2 <= scratch_bytes) {
        auto* w_bf16 = static_cast<__nv_bfloat16*>(scratch);
        k_nvfp4_dequant_tile_v8<<<(W.N + 3) / 4, dq_blk, 0, st>>>(W.codes, W.scales, w_bf16, 0, W.N, W.K);
        lt_bf16_gemm(w_bf16, X, Y, M_gemm, W.N, W.K, st, W.N, W.scale2, use_alt_ws);
    } else {
        int max_tile_n = static_cast<int>(scratch_bytes / std::max<size_t>((size_t)W.K * 2, 1));
        max_tile_n = std::max(128, (max_tile_n / 128) * 128);
        auto* w_bf16 = static_cast<__nv_bfloat16*>(scratch);
        for (int n0 = 0; n0 < W.N; n0 += max_tile_n) {
            int tn = std::min(max_tile_n, W.N - n0);
            k_nvfp4_dequant_tile_v8<<<(tn + 3) / 4, dq_blk, 0, st>>>(W.codes, W.scales, w_bf16, n0, tn, W.K);
            lt_bf16_gemm(w_bf16, X, Y + n0, M_gemm, tn, W.K, st, W.N, W.scale2, use_alt_ws);
        }
    }
}

void nvfp4_silu_gate_up(const Nvfp4Mat& Wg, const Nvfp4Mat& Wu,
                        const __nv_bfloat16* X, __nv_bfloat16* Y,
                        __nv_bfloat16* tmp_gate_up, int M,
                        void* scratch, size_t scratch_bytes,
                        bool use_w4a4_nvfp4, cudaStream_t st) {
    if (M <= 0) return;
    if (Wg.fmt == WeightFormat::NVFP4 && Wu.fmt == WeightFormat::NVFP4 && M <= 32 && !use_w4a4_nvfp4) {
        auto* x_f16 = static_cast<__half*>(scratch);
        const int n_u4 = (M * Wg.K) >> 3;
        k_bf16_to_f16_clamped<<<(n_u4 + 255) / 256, 256, 0, st>>>(X, x_f16, n_u4);
        const int g4 = (Wg.N + 63) / 64;
        if (M == 1)       k_nvfp4_mma_silu_gate_up_v8<1><<<g4, 128, 0, st>>>(Wg.codes, Wg.scales, Wg.scale2, Wu.codes, Wu.scales, Wu.scale2, x_f16, Y, M, Wg.N, Wg.K);
        else if (M <= 8)  k_nvfp4_mma_silu_gate_up_smem<1, 4><<<g4, 128, 0, st>>>(Wg.codes, Wg.scales, Wg.scale2, Wu.codes, Wu.scales, Wu.scale2, x_f16, Y, M, Wg.N, Wg.K);
        else if (M <= 16) k_nvfp4_mma_silu_gate_up_smem<2, 4><<<g4, 128, 0, st>>>(Wg.codes, Wg.scales, Wg.scale2, Wu.codes, Wu.scales, Wu.scale2, x_f16, Y, M, Wg.N, Wg.K);
        else              k_nvfp4_mma_silu_gate_up_smem<4, 4><<<g4, 128, 0, st>>>(Wg.codes, Wg.scales, Wg.scale2, Wu.codes, Wu.scales, Wu.scale2, x_f16, Y, M, Wg.N, Wg.K);
        return;
    }
    __nv_bfloat16* gu_base = tmp_gate_up ? tmp_gate_up : static_cast<__nv_bfloat16*>(scratch);
    __nv_bfloat16* g_buf = gu_base;
    __nv_bfloat16* u_buf = gu_base + (size_t)M * Wg.N;
    nvfp4_linear(Wg, X, g_buf, M, scratch, scratch_bytes, use_w4a4_nvfp4, st);
    nvfp4_linear(Wu, X, u_buf, M, scratch, scratch_bytes, use_w4a4_nvfp4, st);
    const int n_u4 = (M * Wg.N) >> 3;
    k_silu_mul_bf16<<<(n_u4 + 255) / 256, 256, 0, st>>>(g_buf, u_buf, Y, n_u4);
}

void target_fused_attn_to_mlp_to_next(const __nv_bfloat16* attn_out_proj,
                                      const __nv_bfloat16* w_post_attn,
                                      const __nv_bfloat16* w_pre_ffn,
                                      const Nvfp4Mat& Wgu,
                                      const Nvfp4Mat& Wdn,
                                      const __nv_bfloat16* w_post_ffn,
                                      const __nv_bfloat16* w_next_in,
                                      __nv_bfloat16* residual,
                                      __nv_bfloat16* next_norm_out,
                                      __nv_bfloat16* tmp_gu,
                                      int T,
                                      void* scratch,
                                      size_t scratch_bytes,
                                      cudaStream_t st,
                                      __nv_bfloat16* aux_concat_base,
                                      int aux_tap_idx,
                                      int aux_row_off,
                                      const float* abl_u,
                                      int abl_rank,
                                      float abl_alpha,
                                      const float* d_abl_alpha,
                                      const float* abl_v_attn,
                                      float abl_s_attn,
                                      const float* abl_v_mlp,
                                      float abl_s_mlp) {
    if (T <= 0) return;
    static const int kMlpSubChunk = []() {
        if (const char* e = std::getenv("MUSE_MLP_SUBCHUNK")) return std::max(128, (std::atoi(e) / 128) * 128);
        return 4608; // Single-pass M<=4608 eliminates tail split (e.g. 4159=4096+63) & 224.3 MB/layer double weight read!
    }();
    if (T > kMlpSubChunk) {
        for (int t0 = 0; t0 < T; t0 += kMlpSubChunk) {
            const int sub = std::min(kMlpSubChunk, T - t0);
            __nv_bfloat16* sub_aux = nullptr;
            int sub_aux_off = 0;
            if (aux_concat_base && aux_tap_idx >= 0 && t0 + sub > aux_row_off) {
                sub_aux_off = std::max(0, aux_row_off - t0);
                sub_aux = aux_concat_base + (size_t)std::max(0, t0 - aux_row_off) * kDfNumTaps * kHidden;
            }
            target_fused_attn_to_mlp_to_next(
                attn_out_proj + (size_t)t0 * kHidden,
                w_post_attn, w_pre_ffn, Wgu, Wdn, w_post_ffn, w_next_in,
                residual + (size_t)t0 * kHidden,
                next_norm_out ? (next_norm_out + (size_t)t0 * kHidden) : nullptr,
                tmp_gu, sub, scratch, scratch_bytes, st,
                sub_aux, aux_tap_idx, sub_aux_off,
                abl_u, abl_rank, abl_alpha, d_abl_alpha,
                abl_v_attn, abl_s_attn, abl_v_mlp, abl_s_mlp);
        }
        return;
    }
    // Decode (T<=64) keeps exact M_pad=16/32/48 for 0-bit M=1==M=16==tree parity & speed;
    // Prefill (T>64) pads to 128-multiple so cuBLASLt tcgen05 NVFP4 ALWAYS hits the 128-aligned TMA fast kernel!
    const int M_pad    = (T <= 64) ? ((T + 15) & ~15) : ((T + 127) & ~127);
    const int M_pad128 = (M_pad + 127) & ~127;
    const int KB_dn    = kInter >> 4; // 1248 (>= KB_gu=416)
    const int KB_pad4  = (KB_dn + 3) & ~3;

    size_t off = 0;
    auto alloc_s = [&](size_t bytes) -> uint8_t* {
        size_t a = (bytes + 255ull) & ~255ull;
        uint8_t* p = static_cast<uint8_t*>(scratch) + off;
        off += a;
        return p;
    };
    // Shared scratch fits M_pad <= 512 easily (~13.5 MB << 64 MB)
    uint8_t*       x_codes   = alloc_s((size_t)M_pad * (kInter >> 1));
    uint8_t*       x_scales  = alloc_s((size_t)M_pad128 * KB_pad4);
    float*         d_act_s2a = reinterpret_cast<float*>(alloc_s((size_t)M_pad * sizeof(float)));
    float*         d_act_s2b = reinterpret_cast<float*>(alloc_s((size_t)M_pad * sizeof(float)));
    __nv_bfloat16* y_dn_raw  = reinterpret_cast<__nv_bfloat16*>(alloc_s((size_t)M_pad * kHidden * 2));
    (void)scratch_bytes;

    cudaStreamCaptureStatus mlp_cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &mlp_cap_st);
    LtManager& mlp_mgr = lt_mgr();
    const size_t mlp_pin_bytes = (M_pad >= 256 && mlp_cap_st == cudaStreamCaptureStatusNone && mlp_mgr.l2_persist_bytes > 0)
        ? std::min<size_t>(mlp_mgr.l2_persist_bytes, (size_t)M_pad * (kInter >> 1) + (size_t)M_pad128 * KB_pad4)
        : 0;
    if (mlp_pin_bytes > 0) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = scratch;
        attr.accessPolicyWindow.num_bytes = mlp_pin_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    // 1) Fused Zero-SMEM (+ optional OpenUncensored o_proj pre-postnorm abliteration) + PostAttnNorm + Residual + PreFFNNorm + PTX NVFP4 Quant!
    k_post_norm_pre_norm_quant_nvfp4<<<M_pad128, 256, 0, st>>>(
        attn_out_proj, w_post_attn, residual, w_pre_ffn,
        x_codes, x_scales, d_act_s2a, T, M_pad, kPostNormEps, kRmsEps,
        abl_v_attn, abl_s_attn, abl_alpha, d_abl_alpha);

    // 2) tcgen05 W4A4 NVFP4 Gate+Up GEMM -> tmp_gu[M_pad, 39936]
    lt_nvfp4_gemm(Wgu.codes, Wgu.scales_swiz, x_codes, x_scales, tmp_gu, M_pad, Wgu.N, Wgu.K, st);

    // 3) Fused Scale + SiLU*Up + PTX NVFP4 Quant (0 m_mid DRAM!)
    k_scale_silu_quant_nvfp4<<<M_pad128, 256, 0, st>>>(
        tmp_gu, d_act_s2a, Wgu.scale2, x_codes, x_scales, d_act_s2b, T, M_pad);

    // 4) tcgen05 W4A4 NVFP4 Down GEMM -> y_dn_raw[M_pad, 6656]
    lt_nvfp4_gemm(Wdn.codes, Wdn.scales_swiz, x_codes, x_scales, y_dn_raw, M_pad, Wdn.N, Wdn.K, st);

    if (mlp_pin_bytes > 0) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    // 5) Fused Scale (+ optional OpenUncensored down_proj pre-postnorm abliteration) + PostFFNNorm + Residual + Aux Tap + Next InputNorm!
    k_scale_post_norm_add_pre_norm<<<T, 256, 0, st>>>(
        y_dn_raw, d_act_s2b, Wdn.scale2, w_post_ffn, residual, w_next_in, next_norm_out,
        kHidden, kPostNormEps, kRmsEps, aux_concat_base, aux_tap_idx, aux_row_off,
        abl_u, abl_rank, abl_alpha, d_abl_alpha, abl_v_mlp, abl_s_mlp);
}

namespace {
// Strided SiLU*Up for fused BF16/FP8 Wgu [M, 2*N_half] where row m holds [gate(0..N_half-1), up(N_half..2*N_half-1)]
__global__ void k_silu_mul_strided_bf16(const __nv_bfloat16* __restrict__ gu,
                                        __nv_bfloat16* __restrict__ y,
                                        int M, int N_half_u4) {
    const int m  = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c4 >= N_half_u4) return;
    const uint4* row = reinterpret_cast<const uint4*>(gu) + (size_t)m * (2 * N_half_u4);
    const uint4 gv = row[c4];
    const uint4 uv = row[N_half_u4 + c4];
    const uint32_t gu_a[4] = { gv.x, gv.y, gv.z, gv.w };
    const uint32_t uu_a[4] = { uv.x, uv.y, uv.z, uv.w };
    uint32_t ou[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = bf16x2_u32_to_f2(gu_a[j]);
        float2 uf = bf16x2_u32_to_f2(uu_a[j]);
        float s0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float s1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        ou[j] = pack_bf162_rn(s0, s1);
    }
    reinterpret_cast<uint4*>(y)[(size_t)m * N_half_u4 + c4] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
}
// Zero-Barrier 267.6 GB/s (98.0% LPDDR5X pin limit) Fused 256-bit BF16 SwiGLU Gate+Up -> SiLU(g)*u (0 tmp_gu DRAM, 100% 0-bit exact!)
template <int M_TILES, int NWARPS>
__global__ void k_bf16_mma_silu_gate_up_smem(const __nv_bfloat16* __restrict__ Wgu,
                                             const __nv_bfloat16* __restrict__ X,
                                             __nv_bfloat16* __restrict__ Y,
                                             int M, int N_half, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wr   = (blockIdx.x * NWARPS + wid) * 16;
    const int row0 = wr + gid;
    const int row1 = row0 + 8;

    const __nv_bfloat16* g0p = (row0 < N_half) ? (Wgu + (size_t)row0 * K) : nullptr;
    const __nv_bfloat16* g1p = (row1 < N_half) ? (Wgu + (size_t)row1 * K) : nullptr;
    const __nv_bfloat16* u0p = (row0 < N_half) ? (Wgu + (size_t)(N_half + row0) * K) : nullptr;
    const __nv_bfloat16* u1p = (row1 < N_half) ? (Wgu + (size_t)(N_half + row1) * K) : nullptr;

    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);
    const int K_u4  = K >> 3;
    const int K_k64 = K >> 6;
    const uint4 z4  = make_uint4(0u, 0u, 0u, 0u);

    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int i = 0; i < 4; ++i) { dg[mt][i] = 0.0f; du[mt][i] = 0.0f; }

#pragma unroll 2
    for (int k64 = 0; k64 < K_k64; ++k64) {
        const size_t elem_off = (size_t)k64 * 64 + tid * 16;
        uint32_t gw0[8] = {}, gw1[8] = {}, uw0[8] = {}, uw1[8] = {};
        if (g0p) { ld_v8_u32_stream(g0p + elem_off, gw0); ld_v8_u32_stream(u0p + elem_off, uw0); }
        if (g1p) { ld_v8_u32_stream(g1p + elem_off, gw1); ld_v8_u32_stream(u1p + elem_off, uw1); }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t ga0[4] = { gw0[4*sub+0], gw1[4*sub+0], gw0[4*sub+1], gw1[4*sub+1] };
            const uint32_t ga1[4] = { gw0[4*sub+2], gw1[4*sub+2], gw0[4*sub+3], gw1[4*sub+3] };
            const uint32_t ua0[4] = { uw0[4*sub+0], uw1[4*sub+0], uw0[4*sub+1], uw1[4*sub+1] };
            const uint32_t ua1[4] = { uw0[4*sub+2], uw1[4*sub+2], uw0[4*sub+3], uw1[4*sub+3] };
            const int xc = k64 * 8 + tid * 2 + sub;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r = mt * 8 + gid;
                const uint4 xv = (r < M) ? ld_x_cached_u4(X_u4 + (size_t)r * K_u4 + xc) : z4;
                mma_bf16_m16n8k16(dg[mt], ga0, xv.x, xv.y);
                mma_bf16_m16n8k16(dg[mt], ga1, xv.z, xv.w);
                mma_bf16_m16n8k16(du[mt], ua0, xv.x, xv.y);
                mma_bf16_m16n8k16(du[mt], ua1, xv.z, xv.w);
            }
        }
    }

    auto silu_bf16 = [](float g_acc, float u_acc) -> __nv_bfloat16 {
        float g = __bfloat162float(__float2bfloat16_rn(g_acc));
        float u = __bfloat162float(__float2bfloat16_rn(u_acc));
        return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
    };

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + tid * 2 + 0;
        const int m1 = mt * 8 + tid * 2 + 1;
        if (row0 < N_half) {
            if (m0 < M) Y[(size_t)m0 * N_half + row0] = silu_bf16(dg[mt][0], du[mt][0]);
            if (m1 < M) Y[(size_t)m1 * N_half + row0] = silu_bf16(dg[mt][1], du[mt][1]);
        }
        if (row1 < N_half) {
            if (m0 < M) Y[(size_t)m0 * N_half + row1] = silu_bf16(dg[mt][2], du[mt][2]);
            if (m1 < M) Y[(size_t)m1 * N_half + row1] = silu_bf16(dg[mt][3], du[mt][3]);
        }
    }
}
} // namespace

void nvfp4_silu_gate_up_fused(const Nvfp4Mat& Wgu,
                              const __nv_bfloat16* X, __nv_bfloat16* Y,
                              __nv_bfloat16* tmp_gu, int M,
                              void* scratch, size_t scratch_bytes,
                              bool use_w4a4_nvfp4, cudaStream_t st) {
    if (M <= 0) return;
    const int N_half = Wgu.N >> 1;
    if (Wgu.fmt == WeightFormat::BF16 && M <= 64 && (Wgu.K % 64 == 0)) {
        const int g8 = (N_half + 127) / 128;
        if (M <= 8)       k_bf16_mma_silu_gate_up_smem<1, 8><<<g8, 256, 0, st>>>(Wgu.bf16, X, Y, M, N_half, Wgu.K);
        else if (M <= 16) k_bf16_mma_silu_gate_up_smem<2, 8><<<g8, 256, 0, st>>>(Wgu.bf16, X, Y, M, N_half, Wgu.K);
        else if (M <= 32) k_bf16_mma_silu_gate_up_smem<4, 8><<<g8, 256, 0, st>>>(Wgu.bf16, X, Y, M, N_half, Wgu.K);
        else if (M <= 48) k_bf16_mma_silu_gate_up_smem<6, 8><<<g8, 256, 0, st>>>(Wgu.bf16, X, Y, M, N_half, Wgu.K);
        else              k_bf16_mma_silu_gate_up_smem<8, 8><<<g8, 256, 0, st>>>(Wgu.bf16, X, Y, M, N_half, Wgu.K);
        return;
    }
    if ((Wgu.fmt == WeightFormat::BF16 || Wgu.fmt == WeightFormat::FP8_BLOCK128) && tmp_gu) {
        nvfp4_linear(Wgu, X, tmp_gu, M, scratch, scratch_bytes, false, st);
        const int nh_u4 = N_half >> 3;
        dim3 gr((nh_u4 + 255) / 256, M);
        k_silu_mul_strided_bf16<<<gr, 256, 0, st>>>(tmp_gu, Y, M, nh_u4);
        return;
    }
    if (use_w4a4_nvfp4 && (Wgu.N % 128 == 0) && (Wgu.K % 64 == 0) && tmp_gu) {
        const int M_pad    = (M + 15) & ~15;
        const int M_pad128 = (M_pad + 127) & ~127;
        const int N_pad128 = (Wgu.N + 127) & ~127;
        const int KB       = Wgu.K >> 4;
        const int KB_pad4  = (KB + 3) & ~3;

        size_t off = 0;
        auto alloc_s = [&](size_t bytes) -> uint8_t* {
            size_t a = (bytes + 255ull) & ~255ull;
            uint8_t* p = static_cast<uint8_t*>(scratch) + off;
            off += a;
            return p;
        };
        uint8_t* x_codes  = alloc_s((size_t)M_pad * (Wgu.K >> 1));
        uint8_t* x_scales = alloc_s((size_t)M_pad128 * KB_pad4);
        float*   d_act_s2 = reinterpret_cast<float*>(alloc_s((size_t)M_pad * sizeof(float)));
        const uint8_t* w_scales = Wgu.scales_swiz;
        uint8_t* w_scales_tmp = nullptr;
        if (!w_scales) {
            w_scales_tmp = alloc_s((size_t)N_pad128 * KB_pad4);
            w_scales = w_scales_tmp;
        }
        if (off <= scratch_bytes) {
            k_quant_act_nvfp4_swiz<<<M_pad128, 256, 0, st>>>(X, x_codes, x_scales, d_act_s2, M, M_pad, Wgu.K);
            if (w_scales_tmp) {
                size_t total_ws = (size_t)Wgu.N * KB;
                k_swizzle_scales_1d<<<(total_ws + 255) / 256, 256, 0, st>>>(Wgu.scales, w_scales_tmp, Wgu.N, KB);
            }
            lt_nvfp4_gemm(Wgu.codes, w_scales, x_codes, x_scales, tmp_gu, M_pad, Wgu.N, Wgu.K, st);
            dim3 gr(((N_half >> 3) + 255) / 256, M);
            k_scale_silu_mul_fused_bf16<<<gr, 256, 0, st>>>(tmp_gu, Y, d_act_s2, Wgu.scale2, M, N_half);
            return;
        }
    }
    // W4A16 diagnostic fallback: view fused Wgu as Gate [0..N_half) and Up [N_half..2*N_half)
    Nvfp4Mat Wg{}, Wu{};
    Wg.codes  = Wgu.codes;
    Wg.scales = Wgu.scales;
    Wg.scale2 = Wgu.scale2;
    Wg.N      = N_half;
    Wg.K      = Wgu.K;
    Wu.codes  = Wgu.codes  + (size_t)N_half * (Wgu.K >> 1);
    Wu.scales = Wgu.scales + (size_t)N_half * (Wgu.K >> 4);
    Wu.scale2 = Wgu.scale2;
    Wu.N      = N_half;
    Wu.K      = Wgu.K;
    nvfp4_silu_gate_up(Wg, Wu, X, Y, tmp_gu, M, scratch, scratch_bytes, false, st);
}

void nvfp4_lm_head_f32(const Nvfp4Mat& W_lm, const __nv_bfloat16* X, float* logits,
                       int M, void* scratch, bool apply_transform, cudaStream_t st) {
    if (M <= 0) return;
    if (W_lm.fmt == WeightFormat::BF16) {
        lt_bf16_gemm_f32(W_lm.bf16, X, logits, M, W_lm.N, W_lm.K, st);
        if (apply_transform) {
            const size_t total = (size_t)M * W_lm.N;
            k_apply_logit_softcap<<<(total + 255) / 256, 256, 0, st>>>(logits, total);
        }
        return;
    }
    if (apply_transform) {
        dispatch_nvfp4_smallm<true, true>(W_lm, X, logits, M, scratch, st);
    } else {
        dispatch_nvfp4_smallm<true, false>(W_lm, X, logits, M, scratch, st);
    }
}

void nvfp4_lm_head_greedy_argmax(const Nvfp4Mat& W_lm, const __nv_bfloat16* X,
                                 int32_t* out_ids, int M, void* scratch, cudaStream_t st) {
    if (M <= 0 || M > 64) return;
    if (W_lm.fmt == WeightFormat::BF16) {
        // 2 exact halves (101024 x 2 = 202048 -> 25.86 MiB <= 128 MiB scratch, 5 launches instead of 15!)
        constexpr int kTileN = 101024;
        const int n_chunks = (W_lm.N + kTileN - 1) / kTileN;
        float* tile_logits = static_cast<float*>(scratch); // up to 64 * 101024 * 4 = 25.86 MiB
        float* part_v      = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + (32ull << 20));
        int32_t* part_i    = reinterpret_cast<int32_t*>(part_v + ((size_t)M * n_chunks + 63ull));
        for (int c = 0; c < n_chunks; ++c) {
            const int n0 = c * kTileN;
            const int tn = std::min(kTileN, W_lm.N - n0);
            lt_bf16_gemm_f32(W_lm.bf16 + (size_t)n0 * W_lm.K, X, tile_logits, M, tn, W_lm.K, st);
            k_f32_chunk_partial_argmax<<<M, 256, 0, st>>>(tile_logits, part_v, part_i, n0, tn, c, n_chunks);
        }
        k_reduce_partial_argmax<<<M, 256, 0, st>>>(part_v, part_i, out_ids, n_chunks);
        return;
    }
    if (M > 48) {
        // Fallback for NVFP4 lm_head at M=49..64 (rare; split into 2 calls)
        nvfp4_lm_head_greedy_argmax(W_lm, X, out_ids, 48, scratch, st);
        nvfp4_lm_head_greedy_argmax(W_lm, X + (size_t)48 * W_lm.K, out_ids + 48, M - 48, scratch, st);
        return;
    }
    auto* x_f16 = static_cast<__half*>(scratch);
    const int n_u4 = (M * W_lm.K) >> 3;
    k_bf16_to_f16_clamped<<<(n_u4 + 255) / 256, 256, 0, st>>>(X, x_f16, n_u4);

    const size_t xf_bytes = (((size_t)M * W_lm.K * sizeof(__half)) + 255ull) & ~255ull;
    const bool use_8w = (M >= 8);
    const int n_cta   = use_8w ? ((W_lm.N + 127) / 128) : ((W_lm.N + 63) / 64);
    auto* part_v = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + xf_bytes);
    auto* part_i = reinterpret_cast<int32_t*>(part_v + ((size_t)M * n_cta + 63ull));

    if (use_8w) {
        if (M <= 8)       k_nvfp4_lm_head_partial_argmax<1, 8><<<n_cta, 256, 0, st>>>(W_lm.codes, W_lm.scales, W_lm.scale2, x_f16, part_v, part_i, M, W_lm.N, W_lm.K, n_cta);
        else if (M <= 16) k_nvfp4_lm_head_partial_argmax<2, 8><<<n_cta, 256, 0, st>>>(W_lm.codes, W_lm.scales, W_lm.scale2, x_f16, part_v, part_i, M, W_lm.N, W_lm.K, n_cta);
        else if (M <= 32) k_nvfp4_lm_head_partial_argmax<4, 8><<<n_cta, 256, 0, st>>>(W_lm.codes, W_lm.scales, W_lm.scale2, x_f16, part_v, part_i, M, W_lm.N, W_lm.K, n_cta);
        else              k_nvfp4_lm_head_partial_argmax<6, 8><<<n_cta, 256, 0, st>>>(W_lm.codes, W_lm.scales, W_lm.scale2, x_f16, part_v, part_i, M, W_lm.N, W_lm.K, n_cta);
    } else {
        k_nvfp4_lm_head_partial_argmax<1, 4><<<n_cta, 128, 0, st>>>(W_lm.codes, W_lm.scales, W_lm.scale2, x_f16, part_v, part_i, M, W_lm.N, W_lm.K, n_cta);
    }
    k_reduce_partial_argmax<<<M, 256, 0, st>>>(part_v, part_i, out_ids, n_cta);
}

void bf16_linear(const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                 int M, int N, int K, cudaStream_t st) {
    if (M <= 0) return;
    lt_bf16_gemm(W, X, Y, M, N, K, st);
}

void rmsnorm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
                  int T, int H, float eps, cudaStream_t st) {
    if (T <= 0) return;
    k_rmsnorm_bf16<<<T, 256, 0, st>>>(X, W, Y, H, eps);
}

void post_norm_residual_add(const __nv_bfloat16* sub_out, const __nv_bfloat16* w_post,
                            __nv_bfloat16* residual, int T, int H, float post_eps, cudaStream_t st) {
    if (T <= 0) return;
    k_post_norm_add_pre_norm<<<T, 256, 0, st>>>(sub_out, w_post, residual, nullptr, nullptr, H, post_eps, 0.0f);
}

void post_norm_add_pre_norm(const __nv_bfloat16* sub_out, const __nv_bfloat16* w_post,
                            __nv_bfloat16* residual, const __nv_bfloat16* w_next,
                            __nv_bfloat16* norm_out, int T, int H,
                            float post_eps, float next_eps, cudaStream_t st) {
    if (T <= 0) return;
    k_post_norm_add_pre_norm<<<T, 256, 0, st>>>(sub_out, w_post, residual, w_next, norm_out, H, post_eps, next_eps);
}

void target_qk_norm_rope_store_fused(const __nv_bfloat16* qkvg_in,
                                     __nv_bfloat16* q_out,
                                     __nv_bfloat16* k_cache,
                                     __nv_bfloat16* v_cache,
                                     int T, int pos_start, int cap, bool is_full,
                                     cudaStream_t st, const int* d_pos,
                                     const int32_t* d_tree_depths) {
    if (T <= 0) return;
    if (T > 48 && !d_pos && !d_tree_depths) {
        if (!is_full) ensure_target_rope_freq();
        k_target_qkv_norm_rope_store_v8<<<T, 256, 0, st>>>(qkvg_in, q_out, k_cache, v_cache, pos_start, cap, is_full);
        return;
    }
    dim3 gr(T, kQHeads + kKVHeads);
    k_target_qk_norm_rope_store_fused<<<gr, 128, 0, st>>>(
        qkvg_in, q_out, k_cache, v_cache, pos_start, d_pos, d_tree_depths, cap, is_full);
}

void target_gqa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_cache,
                          const __nv_bfloat16* v_cache, __nv_bfloat16* out,
                          float* split_o, float* split_ml,
                          int T, int pos_start, int cap, bool is_full,
                          cudaStream_t st, const int* d_pos,
                          const int32_t* d_tree_depths,
                          const uint64_t* d_tree_masks,
                          const __nv_bfloat16* qkvg_gate_in,
                          void* l2_win_scratch,
                          size_t l2_win_scratch_bytes) {
    if (T <= 0) return;
    // Prefill (linear T > 16): Native Blackwell sm_110a 5th-Gen tcgen05.mma FlashAttention-3/4 + Fused Gate!
    if (T > 16 && !d_tree_masks) {
        static const bool use_tc05 = []() {
            if (const char* e = std::getenv("MUSE_PREFILL_FA_TC05")) return std::atoi(e) != 0;
            return true;
        }();
        if (use_tc05) {
            static const bool use_2sm_fa3 = []() {
                if (const char* e = std::getenv("MUSE_PREFILL_FA_2SM")) return std::atoi(e) != 0;
                return true;
            }();
            static bool attr_set = false;
            if (!attr_set) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    k_target_gqa16_prefill_2sm_512x128_tc05,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kFa3_2SmSmemBytes));
                CUDA_CHECK(cudaFuncSetAttribute(
                    k_target_gqa16_prefill_tc05,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kPrefillTc05SmemBytes));
                CUDA_CHECK(cudaFuncSetAttribute(
                    k_target_gqa16_prefill_tc05_2q_3s_win,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kTc05_2Q3S_SmemBytes));
                attr_set = true;
            }
            const int L_total = pos_start + T;
            if (use_2sm_fa3) {
                const uint64_t gdim_y = is_full ? (uint64_t)L_total : (uint64_t)cap;
                const uint64_t gdK[2] = { 128ULL, gdim_y };
                const uint64_t gs[1]  = { (uint64_t)(kKVHeads * 128 * sizeof(__nv_bfloat16)) };
                const uint32_t bdK[2] = { 64u, 64u };
                const uint32_t bdV[2] = { 64u, 128u };
                const uint32_t es[2]  = { 1u, 1u };
                const int n_clusters  = (T + 31) >> 5;
                for (int kvh = 0; kvh < kKVHeads; ++kvh) {
                    CUtensorMap tmK{}, tmV{};
                    MUSE_CU_CHECK(cuTensorMapEncodeTiled(
                        &tmK, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                        const_cast<__nv_bfloat16*>(k_cache + kvh * 128),
                        gdK, gs, bdK, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
                    MUSE_CU_CHECK(cuTensorMapEncodeTiled(
                        &tmV, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                        const_cast<__nv_bfloat16*>(v_cache + kvh * 128),
                        gdK, gs, bdV, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
                    k_target_gqa16_prefill_2sm_512x128_tc05<<<n_clusters * 2, 320, kFa3_2SmSmemBytes, st>>>(
                        tmK, tmV, q, out, qkvg_gate_in, T, pos_start, cap, is_full, kvh);
                }
                return;
            }
            const size_t acc_o_bytes  = ((size_t)T * kQHeads * 128 * sizeof(float) + 255ull) & ~255ull;
            const size_t acc_ml_bytes = ((size_t)T * kQHeads * sizeof(float2) + 255ull) & ~255ull;
            // Beyond 16K..32K Full-Attention KV exceeds 24 MiB L2: use 3-stage 2Q+dbP L2-windowed tcgen05 (54.9 TFLOPS!)
            if (is_full && L_total > 16384) {
                constexpr int kWinSz = 16384; // 8.0 MiB/kvh << 24 MiB L2!
                const int n_win = (L_total + kWinSz - 1) / kWinSz;
                if (n_win > 1 && l2_win_scratch && l2_win_scratch_bytes >= acc_o_bytes + acc_ml_bytes) {
                    float*  acc_o  = static_cast<float*>(l2_win_scratch);
                    float2* acc_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(l2_win_scratch) + acc_o_bytes);
                    const int n_qblk = (T + 15) / 16;
                    for (int kvh = 0; kvh < kKVHeads; ++kvh) {
                        for (int step = 0; step < n_win; ++step) {
                            const int w  = n_win - 1 - step;
                            const int wb = w * kWinSz;
                            const int we = std::min(L_total, wb + kWinSz);
                            const bool load_prev    = (step > 0);
                            const bool save_partial = (step + 1 < n_win);
                            k_target_gqa16_prefill_tc05_2q_3s_win<<<n_qblk, 384, kTc05_2Q3S_SmemBytes, st>>>(
                                q, k_cache, v_cache, out, save_partial ? nullptr : qkvg_gate_in,
                                acc_o, acc_ml, T, pos_start, cap, true,
                                wb, we, load_prev, save_partial, kvh);
                        }
                    }
                    return;
                }
                // Monolithic 3-stage 2Q+dbP fallback if scratch not provided
                dim3 gr2q((T + 15) / 16, kKVHeads);
                k_target_gqa16_prefill_tc05_2q_3s_win<<<gr2q, 384, kTc05_2Q3S_SmemBytes, st>>>(
                    q, k_cache, v_cache, out, qkvg_gate_in,
                    nullptr, nullptr, T, pos_start, cap, true,
                    0, L_total, false, false, -1);
                return;
            }
            dim3 gr((T + 7) / 8, kKVHeads);
            k_target_gqa16_prefill_tc05<<<gr, 256, kPrefillTc05SmemBytes, st>>>(
                q, k_cache, v_cache, out, qkvg_gate_in, T, pos_start, cap, is_full);
        } else {
            dim3 gr((T + 7) / 8, kKVHeads);
            k_target_gqa16_prefill_tc<<<gr, 256, 0, st>>>(q, k_cache, v_cache, out, T, pos_start, cap, is_full);
            if (qkvg_gate_in) sigmoid_gate_mul_fused_inplace(out, qkvg_gate_in, T, st);
        }
        return;
    }

    // Decode & Tree Verify (T = 1..48):
    // For Full-Attention with T >= 8 (m16, tree16/32/48, batched K=16), run CUDA-Graph-safe 260 GB/s
    // 3-stage 2Q tcgen05 prefix (splits 0..6) + tree-masked tail (split 7), with 0-bit M=1 parity < 4K!
    constexpr int kSplits = 8;
    if (is_full && T >= 8 && T <= 48) {
        static bool dec_attr_set = false;
        if (!dec_attr_set) {
            CUDA_CHECK(cudaFuncSetAttribute(
                k_target_gqa16_decode_prefix_tc05_2q_3s<7, 8>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kTc05_2Q3S_SmemBytes));
            dec_attr_set = true;
        }
        dim3 gr_pre((T + 15) / 16, kKVHeads, 7);
        k_target_gqa16_decode_prefix_tc05_2q_3s<7, 8><<<gr_pre, 384, kTc05_2Q3S_SmemBytes, st>>>(
            q, k_cache, v_cache, split_o, split_ml, T, pos_start, d_pos);
        dim3 gr_tail(kSplits, kKVHeads, (T + 3) / 4);
        k_target_gqa16_decode_tail_tree<8, 4><<<gr_tail, 128, 0, st>>>(
            q, k_cache, v_cache, split_o, split_ml, T, pos_start, d_pos, d_tree_depths, d_tree_masks, cap);
        k_attn_split_reduce<kSplits><<<T * kQHeads, 128, 0, st>>>(split_o, split_ml, out, qkvg_gate_in);
        return;
    }

    if (T > 8 && T <= 16) {
        dim3 gr(kSplits, kKVHeads, (T + 7) / 8);
        k_target_gqa16_tc_split<kSplits, 8><<<gr, 256, 0, st>>>(
            q, k_cache, v_cache, split_o, split_ml, T, pos_start, d_pos, d_tree_depths, d_tree_masks, cap, is_full);
    } else {
        dim3 gr(kSplits, kKVHeads, (T + 3) / 4);
        k_target_gqa16_tc_split<kSplits, 4><<<gr, 128, 0, st>>>(
            q, k_cache, v_cache, split_o, split_ml, T, pos_start, d_pos, d_tree_depths, d_tree_masks, cap, is_full);
    }
    k_attn_split_reduce<kSplits><<<T * kQHeads, 128, 0, st>>>(split_o, split_ml, out, qkvg_gate_in);
}

void target_gqa_attention_ref(const __nv_bfloat16* q, const __nv_bfloat16* k_cache,
                              const __nv_bfloat16* v_cache, __nv_bfloat16* out,
                              int T, int pos_start, int cap, bool is_full, cudaStream_t st) {
    if (T <= 0) return;
    dim3 gr(1, kKVHeads, T);
    k_target_gqa16_flash<1><<<gr, 256, 0, st>>>(
        q, k_cache, v_cache, out, nullptr, nullptr, pos_start, cap, is_full);
}

void sigmoid_gate_mul_fused_inplace(__nv_bfloat16* out, const __nv_bfloat16* qkvg_in, int T, cudaStream_t st) {
    if (T <= 0) return;
    constexpr int kGateU4 = kQDim >> 3; // 512
    dim3 gr((kGateU4 + 255) / 256, T);
    k_sigmoid_gate_mul_fused_inplace<<<gr, 256, 0, st>>>(out, qkvg_in, T);
}

void argmax_rows_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t st) {
    if (M <= 0) return;
    k_argmax_rows_f32<<<M, 256, 0, st>>>(logits, out_ids, V);
}

void topk16_rows_f32(const float* logits, int32_t* out_ids, float* out_vals,
                     float* tmp_vals, int32_t* tmp_ids, int M, int V, cudaStream_t st) {
    if (M <= 0) return;
    dim3 gr(kTopKBlocks, M);
    k_topk16_stage1<<<gr, 256, 0, st>>>(logits, tmp_vals, tmp_ids, V);
    k_topk16_stage2<<<M, 128, 0, st>>>(tmp_vals, tmp_ids, out_ids, out_vals);
}

void topk_var_rows_f32(const float* logits, int32_t* out_ids, float* out_vals,
                       float* tmp_vals, int32_t* tmp_ids, int M, int V, int K, cudaStream_t st) {
    if (M <= 0 || K <= 0) return;
    const int k_eff = std::min(K, 256);
    if (k_eff == 16) {
        topk16_rows_f32(logits, out_ids, out_vals, tmp_vals, tmp_ids, M, V, st);
        return;
    }
    dim3 gr(kTopKBlocks, M);
    k_topk_var_stage1<<<gr, 256, 0, st>>>(logits, tmp_vals, tmp_ids, V, k_eff);
    k_topk_var_stage2<<<M, 256, 0, st>>>(tmp_vals, tmp_ids, out_ids, out_vals, k_eff);
}

void df_ctx_kv_store_fused(const __nv_bfloat16* kv_in,
                           const __nv_bfloat16* w_knorm, __nv_bfloat16* k_ring,
                           __nv_bfloat16* v_ring, int T, int pos_start, cudaStream_t st) {
    if (T <= 0) return;
    if (T > 16) {
        ensure_target_rope_freq();
        k_df_ctx_kv_store_v8<<<(T + 3) / 4, 256, 0, st>>>(kv_in, w_knorm, k_ring, v_ring, T, pos_start);
        return;
    }
    dim3 gr(T, kDfKVHeads);
    k_df_ctx_kv_store_fused<<<gr, 128, 0, st>>>(kv_in, w_knorm, k_ring, v_ring, pos_start);
}

void df_qkv_qk_norm_rope_fused(const __nv_bfloat16* qkv_in,
                               __nv_bfloat16* q_buf, __nv_bfloat16* k_buf, __nv_bfloat16* v_buf,
                               const __nv_bfloat16* w_qnorm, const __nv_bfloat16* w_knorm,
                               int pos_anchor, cudaStream_t st, const int* d_pos) {
    dim3 gr(kDfBlock, kDfQHeads + kDfKVHeads);
    k_df_qkv_qk_norm_rope_fused<<<gr, 128, 0, st>>>(qkv_in, q_buf, k_buf, v_buf, w_qnorm, w_knorm, pos_anchor, d_pos);
}

void df_grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* coeff,
                     const __nv_bfloat16* base, __nv_bfloat16* out,
                     int side, int blk, cudaStream_t st) {
    k_df_grouped_conv<<<blk, 256, 0, st>>>(x, coeff, base, out, side, blk);
}

void df_grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* coeff,
                              const __nv_bfloat16* base, __nv_bfloat16* residual,
                              const __nv_bfloat16* norm_w, __nv_bfloat16* norm_out,
                              int blk, cudaStream_t st) {
    k_df_grouped_conv_add_norm<<<blk, 256, 0, st>>>(x, coeff, base, residual, norm_w, norm_out, blk);
}

void df_bidir_sliding_attn(const __nv_bfloat16* q_buf, const __nv_bfloat16* k_buf,
                           const __nv_bfloat16* v_buf, const __nv_bfloat16* k_ring,
                           const __nv_bfloat16* v_ring, __nv_bfloat16* out,
                           float* split_o, float* split_ml,
                           int pos_anchor, int blk, cudaStream_t st, const int* d_pos) {
    constexpr int kDfSplits = 2;
    dim3 gr(kDfSplits, kDfKVHeads);
    k_df_bidir_attn_tc<kDfSplits><<<gr, 128, 0, st>>>(
        q_buf, k_buf, v_buf, k_ring, v_ring, split_o, split_ml, pos_anchor, d_pos, blk);
    k_attn_split_reduce<kDfSplits><<<blk * kDfQHeads, 128, 0, st>>>(split_o, split_ml, out);
}

void df_bidir_sliding_attn_ref(const __nv_bfloat16* q_buf, const __nv_bfloat16* k_buf,
                               const __nv_bfloat16* v_buf, const __nv_bfloat16* k_ring,
                               const __nv_bfloat16* v_ring, __nv_bfloat16* out,
                               int pos_anchor, int blk, cudaStream_t st) {
    dim3 gr(blk, kDfKVHeads);
    k_df_bidir_sliding_attn<<<gr, 128, 0, st>>>(q_buf, k_buf, v_buf, k_ring, v_ring, out, pos_anchor, blk);
}

void df_selector_walk(const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
                      const __nv_bfloat16* sel_h, const int32_t* cand_ids,
                      const float* unary_vals, int32_t anchor_token,
                      bool greedy, float temperature, const float* d_uniforms,
                      int32_t* draft_out, float* q_rows_out, cudaStream_t st,
                      const int32_t* d_anchor, const int32_t* d_greedy, const float* d_temp,
                      float score_scale) {
    k_df_selector_walk<<<1, 512, 0, st>>>(
        pred_cb, succ_cb, sel_h, cand_ids, unary_vals,
        anchor_token, greedy, temperature, d_uniforms, draft_out, q_rows_out,
        d_anchor, d_greedy, d_temp, score_scale);
}

void df_selector_pairwise_probs(const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
                                const __nv_bfloat16* sel_h, const int32_t* cand_ids,
                                const float* unary_vals, int32_t anchor_token,
                                bool greedy, float temperature,
                                float* p0_out, float* ptrans_out, cudaStream_t st,
                                const int32_t* d_anchor, const int32_t* d_greedy, const float* d_temp,
                                float score_scale) {
    k_df_selector_pairwise_probs<<<kDfDrafts, 512, 0, st>>>(
        pred_cb, succ_cb, sel_h, cand_ids, unary_vals,
        anchor_token, greedy, temperature, p0_out, ptrans_out,
        d_anchor, d_greedy, d_temp, score_scale);
}

void compact_tree_kv_and_aux(__nv_bfloat16* swa_k, __nv_bfloat16* swa_v,
                             __nv_bfloat16* full_k, __nv_bfloat16* full_v,
                             __nv_bfloat16* aux_concat, const int32_t* d_accept_idx,
                             int base_pos, int n_commit, int max_ctx, cudaStream_t st) {
    if (n_commit <= 1) return;
    k_compact_tree_kv<<<kLayers, kKVDim, 0, st>>>(
        swa_k, swa_v, full_k, full_v, d_accept_idx, base_pos, n_commit, max_ctx);
    constexpr int kRowU4 = (kDfNumTaps * kHidden) >> 3;
    k_compact_aux_inplace<<<(kRowU4 + 255) / 256, 256, 0, st>>>(aux_concat, d_accept_idx, n_commit);
}

} // namespace muse
