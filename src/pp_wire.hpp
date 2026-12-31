#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef PICO_PP_WIRE_CONFIG_ONLY
#ifdef __linux__
#include <linux/errqueue.h>
#endif
#include <cuda_runtime.h>
#endif

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef SO_ZEROCOPY
#define SO_ZEROCOPY 60
#endif
#ifndef MSG_ZEROCOPY
#define MSG_ZEROCOPY 0x4000000
#endif
#ifndef SO_EE_ORIGIN_ZEROCOPY
#define SO_EE_ORIGIN_ZEROCOPY 5
#endif

namespace pico {
namespace pp_wire {

// ============================================================================
// Runtime Dual-Thor PP=2 Configuration (CLI + PICO_PP_* environment overrides)
// ============================================================================
struct PpConfig {
    int         stage         = 0;          // 0 = Single-Thor standalone, 1 = Stage 1 Worker, 2 = Stage 2 Head (HTTP/WebUI)
    int         split_layer   = 21;         // 20..23 (default 21: symmetric 5+5 QSA layers across Stage 1 L0..20 & Stage 2 L21..39)
    std::string bind_host     = "0.0.0.0";  // Stage 1 TCP listen address
    int         port          = 39655;      // Stage 1 TCP listen port (and default Stage 2 target port)
    std::string peer_host;                  // Stage 2 target Stage 1 hostname or IPv4 address
    int         peer_port     = 39655;      // Stage 2 target Stage 1 TCP port
    std::string allow_peer;                 // Optional Stage 1 allowed peer IPv4 whitelist (empty = allow any connecting peer)
    std::string auth_token;                 // Optional Stage 1/2 shared secret token (PICO_PP_TOKEN / --pp-token)
    int         chunk_unit    = 3072;       // Prefill chunk unit tokens (3072 = 4 x 768 full HC4 tiles)
    int         rolling_depth = 8;          // Prefill rolling pipeline window depth (2..12)
    int         mixed_chunk   = 1024;       // Mixed prefill+decode chunk tokens (128..2048)
    int         solo_tree_n   = 8;          // Solo B=1 speculative tree width (8/10/12/16)
    int         batch_tree_n  = 8;          // Multi-slot speculative tree width (6/8/10/12/16)
    int         wire_mode     = -1;         // -1 = GPU 0-bit lossless codec + MSG_ZEROCOPY, 0 = raw MSG_ZEROCOPY, 1..14 = CPU OpenMP
};

inline void parse_host_port(const std::string& spec, int default_port, std::string& out_host, int& out_port) {
    if (spec.empty()) return;
    auto colon = spec.rfind(':');
    if (colon != std::string::npos && colon > 0 && spec.find(':') == colon) {
        out_host = spec.substr(0, colon);
        int p = std::atoi(spec.substr(colon + 1).c_str());
        out_port = (p > 0 && p <= 65535) ? p : default_port;
    } else {
        out_host = spec;
        out_port = default_port;
    }
}

inline int parse_wire_mode_str(const char* s) {
    if (!s || !*s) return -1;
    if (std::strcmp(s, "gpu") == 0 || std::strcmp(s, "auto") == 0) return -1;
    if (std::strcmp(s, "raw") == 0 || std::strcmp(s, "zerocopy") == 0 || std::strcmp(s, "none") == 0) return 0;
    if (std::strcmp(s, "cpu") == 0) return 8;
    char* endp = nullptr;
    long v = std::strtol(s, &endp, 10);
    if (endp != s && v >= -1 && v <= 14) return static_cast<int>(v);
    return -1;
}

inline PpConfig& mutable_pp_config() {
    static PpConfig cfg = []() {
        PpConfig c;
        if (const char* e = std::getenv("PICO_PP_STAGE")) {
            int v = std::atoi(e);
            if (v >= 0 && v <= 2) c.stage = v;
        }
        if (const char* e = std::getenv("PICO_PP_SPLIT")) {
            int v = std::atoi(e);
            if (v >= 20 && v <= 23) c.split_layer = v;
        }
        if (const char* e = std::getenv("PICO_PP_BIND")) {
            if (*e) c.bind_host = e;
        }
        if (const char* e = std::getenv("PICO_PP_PORT")) {
            int v = std::atoi(e);
            if (v > 0 && v <= 65535) { c.port = v; c.peer_port = v; }
        }
        if (const char* e = std::getenv("PICO_PP_PEER")) {
            if (*e) parse_host_port(e, c.port, c.peer_host, c.peer_port);
        }
        if (const char* e = std::getenv("PICO_PP_ALLOW_PEER")) {
            if (*e) c.allow_peer = e;
        }
        if (const char* e = std::getenv("PICO_PP_TOKEN")) {
            if (*e) c.auth_token = e;
        }
        if (const char* e = std::getenv("PICO_PP_CHUNK")) {
            int v = std::atoi(e);
            if (v >= 512 && v <= 8192) c.chunk_unit = v;
        }
        if (const char* e = std::getenv("PICO_PP_DEPTH")) {
            int v = std::atoi(e);
            if (v >= 2 && v <= 12) c.rolling_depth = v;
        }
        if (const char* e = std::getenv("PICO_PP_MIXED_CHUNK")) {
            int v = std::atoi(e);
            if (v >= 128 && v <= 2048) c.mixed_chunk = v;
        }
        if (const char* e = std::getenv("PICO_PP_WIRE_MODE")) {
            c.wire_mode = parse_wire_mode_str(e);
        } else if (const char* e2 = std::getenv("PICO_WIRE_THREADS")) {
            c.wire_mode = parse_wire_mode_str(e2);
        }
        return c;
    }();
    return cfg;
}

inline const PpConfig& pp_config() { return mutable_pp_config(); }
inline int pp_stage_mode() { return pp_config().stage; }
inline int pp_split_layer() { return pp_config().split_layer; }
inline int wire_omp_threads() { return pp_config().wire_mode; }

#ifndef PICO_PP_WIRE_CONFIG_ONLY

struct PinnedBuf {
    uint8_t* ptr   = nullptr;
    uint8_t* d_ptr = nullptr;
    size_t   cap   = 0;
    void alloc(size_t n, unsigned int flags = cudaHostAllocMapped) {
        if (ptr && cap >= n) return;
        if (ptr) cudaFreeHost(ptr);
        if (cudaHostAlloc(reinterpret_cast<void**>(&ptr), n, flags) != cudaSuccess) {
            throw std::runtime_error("cudaHostAlloc failed");
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, ptr, 0) == cudaSuccess && dp != nullptr) {
            d_ptr = static_cast<uint8_t*>(dp);
        } else {
            d_ptr = ptr;
        }
        cap = n;
    }
    ~PinnedBuf() {
        int dev = 0;
        if (ptr && cudaGetDevice(&dev) == cudaSuccess) cudaFreeHost(ptr);
    }
};

// ============================================================================
// Wave-C2: GPU-Fused 100% 0-Bit Lossless BF16 [T, 4, 2048] Wire Codec
//   - Runs on dedicated async stream_dma (< 0.35 ms, 0 CPU threads, 0 CPU LPDDR5X contention!)
//   - Bijective 1-bit rotate: rot = (u << 1) | (u >> 15) -> lo8 (mantissa7+sign1), hi8 (IEEE exp8)
//   - Stream 0 encodes signed delta vs ref=123 in 4-bit nibble [-7..+7], escape 0x8 + raw byte
//   - Streams 1..3 encode signed cross-stream delta (exp_s - exp_0) in 4-bit nibble [-7..+7], escape 0x8 + raw byte
//   - Verified at startup via memcmp == 0 self-test covering all 65,536 BF16 bit patterns!
// ============================================================================
static constexpr uint32_t kGpuWireMagic = 0x4E505032u; // "NPP2"
static constexpr uint32_t kWireFlagAux  = (1u << 30);
static constexpr uint32_t kWireFlagGpu  = (1u << 29);
static constexpr uint32_t kWireSizeMask = 0x1FFFFFFFu;

__host__ __device__ inline size_t gpu_hc4_lo_off(int T) {
    return (16ull + static_cast<size_t>(T) * 8ull + 15ull) & ~15ull;
}
__host__ __device__ inline size_t gpu_hc4_nib_off(int T) {
    return gpu_hc4_lo_off(T) + static_cast<size_t>(T) * 8192ull;
}
__host__ __device__ inline size_t gpu_hc4_esc_off(int T) {
    return gpu_hc4_nib_off(T) + static_cast<size_t>(T) * 4096ull;
}
__host__ __device__ inline size_t gpu_hc4_total_bytes(int T, uint32_t total_esc) {
    return gpu_hc4_esc_off(T) + static_cast<size_t>(total_esc);
}

__device__ __forceinline__ uint64_t mask_escape_nibbles(uint64_t nib) {
    const uint64_t hi  = nib & 0x8888888888888888ULL;
    const uint64_t lo3 = nib & 0x7777777777777777ULL;
    return hi & (0x8888888888888888ULL - lo3);
}

static __global__ void __launch_bounds__(128, 8)
k_gpu_hc4_pack(const uint16_t* __restrict__ src,
               int T,
               uint8_t* __restrict__ dst,
               uint32_t* __restrict__ d_esc_cnt) {
    const int t  = blockIdx.x;
    if (t >= T) return;
    const int tx = threadIdx.x;
    const int d0 = tx * 16;

    const size_t lo_off  = gpu_hc4_lo_off(T);
    const size_t nib_off = lo_off + static_cast<size_t>(T) * 8192ull;
    const size_t esc_off = nib_off + static_cast<size_t>(T) * 4096ull;

    const uint16_t* row = src + static_cast<size_t>(t) * 8192ull;
    uint8_t*  lo_row    = dst + lo_off + static_cast<size_t>(t) * 8192ull;
    uint64_t* nib_row   = reinterpret_cast<uint64_t*>(dst + nib_off + static_cast<size_t>(t) * 4096ull);
    uint2*    tok_meta  = reinterpret_cast<uint2*>(dst + 16);

    uint8_t e0[16];
    uint8_t my_esc[64];
    int n_esc = 0;

    {
        const uint4* sp = reinterpret_cast<const uint4*>(row + d0);
        uint4 v0 = sp[0], v1 = sp[1];
        uint16_t w[16];
        __builtin_memcpy(w + 0, &v0, 16);
        __builtin_memcpy(w + 8, &v1, 16);
        alignas(16) uint8_t lo16[16];
        uint64_t nib64 = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint16_t u   = w[k];
            uint16_t rot = static_cast<uint16_t>((u << 1) | (u >> 15));
            lo16[k]      = static_cast<uint8_t>(rot & 0xFFu);
            uint8_t ex   = static_cast<uint8_t>(rot >> 8);
            e0[k]        = ex;
            int8_t d8    = static_cast<int8_t>(static_cast<uint8_t>(ex - 123u));
            uint8_t nb;
            if (d8 >= -7 && d8 <= 7) {
                nb = static_cast<uint8_t>(d8) & 0xFu;
            } else {
                nb = 0x8u;
                my_esc[n_esc++] = ex;
            }
            nib64 |= (static_cast<uint64_t>(nb) << (k * 4));
        }
        *reinterpret_cast<uint4*>(lo_row + d0) = *reinterpret_cast<const uint4*>(lo16);
        nib_row[tx] = nib64;
    }

#pragma unroll
    for (int s = 1; s < 4; ++s) {
        const size_t soff = static_cast<size_t>(s) * 2048ull + d0;
        const uint4* sp   = reinterpret_cast<const uint4*>(row + soff);
        uint4 v0 = sp[0], v1 = sp[1];
        uint16_t w[16];
        __builtin_memcpy(w + 0, &v0, 16);
        __builtin_memcpy(w + 8, &v1, 16);
        alignas(16) uint8_t lo16[16];
        uint64_t nib64 = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint16_t u   = w[k];
            uint16_t rot = static_cast<uint16_t>((u << 1) | (u >> 15));
            lo16[k]      = static_cast<uint8_t>(rot & 0xFFu);
            uint8_t ex   = static_cast<uint8_t>(rot >> 8);
            int8_t d8    = static_cast<int8_t>(static_cast<uint8_t>(ex - e0[k]));
            uint8_t nb;
            if (d8 >= -7 && d8 <= 7) {
                nb = static_cast<uint8_t>(d8) & 0xFu;
            } else {
                nb = 0x8u;
                my_esc[n_esc++] = ex;
            }
            nib64 |= (static_cast<uint64_t>(nb) << (k * 4));
        }
        *reinterpret_cast<uint4*>(lo_row + soff) = *reinterpret_cast<const uint4*>(lo16);
        nib_row[s * 128 + tx] = nib64;
    }

    const int lane = tx & 31;
    const int wid  = tx >> 5;
    int scan = n_esc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    __shared__ int warp_tot[4];
    __shared__ uint32_t cta_base;
    if (lane == 31) warp_tot[wid] = scan;
    __syncthreads();

    int w_pref = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wid) w_pref += warp_tot[w];
    }
    const int my_off  = w_pref + (scan - n_esc);
    const int cta_tot = warp_tot[0] + warp_tot[1] + warp_tot[2] + warp_tot[3];

    if (tx == 0) {
        uint32_t base = (cta_tot > 0) ? atomicAdd(d_esc_cnt, static_cast<uint32_t>(cta_tot)) : 0u;
        cta_base = base;
        tok_meta[t] = make_uint2(base, static_cast<uint32_t>(cta_tot));
    }
    __syncthreads();

    uint8_t* esc_dst = dst + esc_off + cta_base + my_off;
    for (int i = 0; i < n_esc; ++i) {
        esc_dst[i] = my_esc[i];
    }
}

static __global__ void k_gpu_hc4_pack_finalize(int T,
                                        uint8_t* __restrict__ dst,
                                        const uint32_t* __restrict__ d_esc_cnt,
                                        uint32_t* __restrict__ h_pinned_esc_cnt) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t tot = *d_esc_cnt;
        *h_pinned_esc_cnt = tot;
        uint32_t* hdr = reinterpret_cast<uint32_t*>(dst);
        hdr[0] = kGpuWireMagic;
        hdr[1] = static_cast<uint32_t>(T);
        hdr[2] = tot;
        hdr[3] = 0u;
    }
}

static __global__ void __launch_bounds__(128, 8)
k_gpu_hc4_unpack(const uint8_t* __restrict__ src,
                 int T,
                 uint16_t* __restrict__ dst) {
    const int t  = blockIdx.x;
    if (t >= T) return;
    const int tx = threadIdx.x;
    const int d0 = tx * 16;

    const size_t lo_off  = gpu_hc4_lo_off(T);
    const size_t nib_off = lo_off + static_cast<size_t>(T) * 8192ull;
    const size_t esc_off = nib_off + static_cast<size_t>(T) * 4096ull;

    const uint2 meta          = reinterpret_cast<const uint2*>(src + 16)[t];
    const uint8_t*  lo_row    = src + lo_off + static_cast<size_t>(t) * 8192ull;
    const uint64_t* nib_row   = reinterpret_cast<const uint64_t*>(src + nib_off + static_cast<size_t>(t) * 4096ull);
    const uint8_t*  esc_cta   = src + esc_off + meta.x;
    uint16_t*       out_row   = dst + static_cast<size_t>(t) * 8192ull;

    uint64_t nib_s[4];
    int n_esc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint64_t nb = nib_row[s * 128 + tx];
        nib_s[s] = nb;
        n_esc += __popcll(mask_escape_nibbles(nb));
    }

    const int lane = tx & 31;
    const int wid  = tx >> 5;
    int scan = n_esc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    __shared__ int warp_tot[4];
    if (lane == 31) warp_tot[wid] = scan;
    __syncthreads();

    int w_pref = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wid) w_pref += warp_tot[w];
    }
    const uint8_t* esc_p   = esc_cta + w_pref + (scan - n_esc);
    const uint8_t* esc_end = esc_cta + meta.y;

    uint8_t e0[16];
    {
        uint4 lv = *reinterpret_cast<const uint4*>(lo_row + d0);
        uint8_t lo16[16];
        __builtin_memcpy(lo16, &lv, 16);
        uint16_t out16[16];
        uint64_t nb = nib_s[0];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint8_t v4 = static_cast<uint8_t>((nb >> (k * 4)) & 0xFu);
            uint8_t ex;
            if (v4 == 0x8u) {
                ex = (esc_p < esc_end) ? *esc_p++ : 0u;
            } else {
                int8_t d8 = static_cast<int8_t>(static_cast<int8_t>(v4 << 4) >> 4);
                ex = static_cast<uint8_t>(123 + static_cast<int>(d8));
            }
            e0[k] = ex;
            uint16_t rot = static_cast<uint16_t>(lo16[k]) | (static_cast<uint16_t>(ex) << 8);
            out16[k] = static_cast<uint16_t>((rot >> 1) | (rot << 15));
        }
        uint4 o0, o1;
        __builtin_memcpy(&o0, out16 + 0, 16);
        __builtin_memcpy(&o1, out16 + 8, 16);
        uint4* dp = reinterpret_cast<uint4*>(out_row + d0);
        dp[0] = o0;
        dp[1] = o1;
    }

#pragma unroll
    for (int s = 1; s < 4; ++s) {
        const size_t soff = static_cast<size_t>(s) * 2048ull + d0;
        uint4 lv = *reinterpret_cast<const uint4*>(lo_row + soff);
        uint8_t lo16[16];
        __builtin_memcpy(lo16, &lv, 16);
        uint16_t out16[16];
        uint64_t nb = nib_s[s];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint8_t v4 = static_cast<uint8_t>((nb >> (k * 4)) & 0xFu);
            uint8_t ex;
            if (v4 == 0x8u) {
                ex = (esc_p < esc_end) ? *esc_p++ : 0u;
            } else {
                int8_t d8 = static_cast<int8_t>(static_cast<int8_t>(v4 << 4) >> 4);
                ex = static_cast<uint8_t>(static_cast<int>(e0[k]) + static_cast<int>(d8));
            }
            uint16_t rot = static_cast<uint16_t>(lo16[k]) | (static_cast<uint16_t>(ex) << 8);
            out16[k] = static_cast<uint16_t>((rot >> 1) | (rot << 15));
        }
        uint4 o0, o1;
        __builtin_memcpy(&o0, out16 + 0, 16);
        __builtin_memcpy(&o1, out16 + 8, 16);
        uint4* dp = reinterpret_cast<uint4*>(out_row + soff);
        dp[0] = o0;
        dp[1] = o1;
    }
}

inline void validate_gpu_hc4_packet(const uint8_t* src, size_t src_bytes, int expected_T) {
    if (expected_T <= 0) {
        throw std::runtime_error("PP GPU wire invalid token count");
    }
    const size_t min_base = gpu_hc4_esc_off(expected_T);
    if (src_bytes < min_base) {
        throw std::runtime_error("PP GPU wire truncated packet");
    }
    uint32_t magic = 0, rT = 0, tot_esc = 0;
    std::memcpy(&magic,   src + 0, 4);
    std::memcpy(&rT,      src + 4, 4);
    std::memcpy(&tot_esc, src + 8, 4);
    const size_t max_esc = static_cast<size_t>(expected_T) * 8192ull;
    if (magic != kGpuWireMagic || rT != static_cast<uint32_t>(expected_T) ||
        static_cast<size_t>(tot_esc) > max_esc ||
        gpu_hc4_total_bytes(expected_T, tot_esc) > src_bytes) {
        throw std::runtime_error("PP GPU wire invalid header/length");
    }
    const uint2* meta_arr = reinterpret_cast<const uint2*>(src + 16);
    for (int t = 0; t < expected_T; ++t) {
        uint2 m;
        std::memcpy(&m, meta_arr + t, sizeof(uint2));
        if (m.y > 8192u || m.x > tot_esc || m.y > tot_esc - m.x) {
            throw std::runtime_error("PP GPU wire corrupt escape span");
        }
    }
}

inline void launch_gpu_hc4_pack(const uint16_t* d_src,
                                int T,
                                uint8_t* d_pinned_dst,
                                uint32_t* d_esc_cnt,
                                uint32_t* d_pinned_esc_cnt,
                                cudaStream_t stream) {
    cudaMemsetAsync(d_esc_cnt, 0, sizeof(uint32_t), stream);
    k_gpu_hc4_pack<<<T, 128, 0, stream>>>(d_src, T, d_pinned_dst, d_esc_cnt);
    k_gpu_hc4_pack_finalize<<<1, 1, 0, stream>>>(T, d_pinned_dst, d_esc_cnt, d_pinned_esc_cnt);
}

inline void launch_gpu_hc4_unpack(const uint8_t* d_pinned_src,
                                  int T,
                                  uint16_t* d_dst,
                                  cudaStream_t stream) {
    k_gpu_hc4_unpack<<<T, 128, 0, stream>>>(d_pinned_src, T, d_dst);
}

// Mandatory startup hardware coherency & 0-bit lossless bijection self-test covering ALL 65,536 BF16 bit patterns!
inline void verify_gpu_wire_codec_self_test() {
    constexpr int T_test = 17;
    constexpr size_t n_elems = static_cast<size_t>(T_test) * 8192ull;
    std::vector<uint16_t> h_in(n_elems), h_out(n_elems, 0xDEADu);
    for (size_t i = 0; i < n_elems; ++i) {
        h_in[i] = static_cast<uint16_t>((i < 65536ull) ? i : ((i * 40503ull + 12345ull) & 0xFFFFull));
    }
    uint16_t *d_in = nullptr, *d_out = nullptr;
    uint32_t *d_cnt = nullptr;
    PinnedBuf p_comp, p_cnt;
    p_comp.alloc(n_elems * 2 + 65536);
    p_cnt.alloc(64);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&d_in, n_elems * 2) != cudaSuccess ||
        cudaMalloc(&d_out, n_elems * 2) != cudaSuccess ||
        cudaMalloc(&d_cnt, sizeof(uint32_t)) != cudaSuccess) {
        throw std::runtime_error("GPU wire self-test alloc failed");
    }
    cudaMemcpyAsync(d_in, h_in.data(), n_elems * 2, cudaMemcpyHostToDevice, st);
    launch_gpu_hc4_pack(d_in, T_test, p_comp.d_ptr, d_cnt, reinterpret_cast<uint32_t*>(p_cnt.d_ptr), st);
    cudaStreamSynchronize(st);

    const uint32_t magic = *reinterpret_cast<const uint32_t*>(p_comp.ptr);
    const uint32_t rT    = *reinterpret_cast<const uint32_t*>(p_comp.ptr + 4);
    if (magic != kGpuWireMagic || rT != static_cast<uint32_t>(T_test)) {
        throw std::runtime_error("GPU wire self-test mapped-host header coherency failed");
    }
    launch_gpu_hc4_unpack(p_comp.d_ptr, T_test, d_out, st);
    cudaMemcpyAsync(h_out.data(), d_out, n_elems * 2, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_cnt);
    cudaStreamDestroy(st);

    if (std::memcmp(h_in.data(), h_out.data(), n_elems * 2) != 0) {
        throw std::runtime_error("GPU wire self-test 0-bit lossless memcmp failed!");
    }
}

// ============================================================================
// Optional CPU OpenMP NEON + Canonical Huffman 0-Bit Lossless Fallback Codec
// ============================================================================
static constexpr uint32_t kWireMagic = 0x50505731u;

struct CanonicalHuffEnc {
    uint16_t code[256]{};
    uint8_t  len[256]{};
};

struct CanonicalHuffDec {
    static constexpr int kFastBits = 11;
    uint16_t fast_sym_len[1 << kFastBits]{};
    uint8_t  slow_syms[256]{};
    uint32_t first_code[16]{};
    uint16_t first_idx[16]{};
    uint8_t  max_len = 0;
};

inline void build_canonical_huff_lengths(const uint32_t freq[256], uint8_t len_out[256]) {
    std::memset(len_out, 0, 256);
    struct SymFreq { int sym; uint32_t f; };
    SymFreq sf[256];
    int n = 0;
    for (int i = 0; i < 256; ++i) {
        if (freq[i] > 0) sf[n++] = {i, freq[i]};
    }
    if (n == 0) { len_out[0] = 1; return; }
    if (n == 1) { len_out[sf[0].sym] = 1; return; }

    for (;;) {
        struct Node { uint64_t w; int parent; int sym; };
        Node nodes[512];
        int leaves[256];
        for (int i = 0; i < n; ++i) {
            nodes[i] = {sf[i].f, -1, sf[i].sym};
            leaves[i] = i;
        }
        std::sort(leaves, leaves + n, [&](int a, int b) {
            return (nodes[a].w != nodes[b].w) ? (nodes[a].w < nodes[b].w) : (nodes[a].sym < nodes[b].sym);
        });
        int l_cur = 0, i_beg = n, i_end = n;
        auto pop_min = [&]() -> int {
            if (i_beg == i_end) return leaves[l_cur++];
            if (l_cur == n) return i_beg++;
            return (nodes[leaves[l_cur]].w <= nodes[i_beg].w) ? leaves[l_cur++] : i_beg++;
        };
        for (int step = 0; step < n - 1; ++step) {
            int a = pop_min(), b = pop_min();
            int p = i_end++;
            nodes[p] = {nodes[a].w + nodes[b].w, -1, -1};
            nodes[a].parent = p;
            nodes[b].parent = p;
        }
        int max_l = 0;
        for (int i = 0; i < n; ++i) {
            int d = 0, cur = i;
            while (nodes[cur].parent >= 0) { ++d; cur = nodes[cur].parent; }
            len_out[nodes[i].sym] = static_cast<uint8_t>(d);
            if (d > max_l) max_l = d;
        }
        if (max_l <= 15) break;
        for (int i = 0; i < n; ++i) sf[i].f = (sf[i].f >> 1) + 1u;
    }
}

inline void build_canonical_enc(const uint8_t len[256], CanonicalHuffEnc& enc) {
    std::memcpy(enc.len, len, 256);
    std::memset(enc.code, 0, sizeof(enc.code));
    int bl_count[16]{};
    for (int i = 0; i < 256; ++i) if (len[i] > 0) ++bl_count[len[i]];
    uint16_t next_code[16]{};
    uint16_t c = 0;
    for (int bits = 1; bits <= 15; ++bits) {
        c = static_cast<uint16_t>((c + bl_count[bits - 1]) << 1);
        next_code[bits] = c;
    }
    for (int s = 0; s < 256; ++s) {
        uint8_t l = len[s];
        if (l > 0) enc.code[s] = next_code[l]++;
    }
}

inline void build_canonical_dec(const uint8_t len[256], CanonicalHuffDec& dec) {
    int bl_count[16]{};
    uint8_t max_l = 0;
    for (int i = 0; i < 256; ++i) {
        if (len[i] > 15) {
            throw std::runtime_error("PP wire invalid huffman code length");
        }
        if (len[i] > 0) { ++bl_count[len[i]]; if (len[i] > max_l) max_l = len[i]; }
    }
    if (max_l == 0) {
        throw std::runtime_error("PP wire empty huffman table");
    }
    dec.max_len = max_l;
    uint32_t next_code[16]{};
    uint32_t c = 0;
    uint16_t idx = 0;
    for (int bits = 1; bits <= 15; ++bits) {
        c = (c + static_cast<uint32_t>(bl_count[bits - 1])) << 1;
        if (c + static_cast<uint32_t>(bl_count[bits]) > (1u << bits)) {
            throw std::runtime_error("PP wire oversubscribed huffman table");
        }
        next_code[bits] = c;
        dec.first_code[bits] = c;
        dec.first_idx[bits] = idx;
        idx = static_cast<uint16_t>(idx + bl_count[bits]);
    }
    uint16_t run_idx[16];
    std::memcpy(run_idx, dec.first_idx, sizeof(run_idx));
    std::memset(dec.fast_sym_len, 0, sizeof(dec.fast_sym_len));
    std::memset(dec.slow_syms, 0, sizeof(dec.slow_syms));
    for (int s = 0; s < 256; ++s) {
        uint8_t l = len[s];
        if (l == 0) continue;
        uint32_t code = next_code[l]++;
        uint16_t ridx = run_idx[l]++;
        if (ridx >= 256) {
            throw std::runtime_error("PP wire huffman table overflow");
        }
        dec.slow_syms[ridx] = static_cast<uint8_t>(s);
        if (l <= CanonicalHuffDec::kFastBits) {
            int pad = CanonicalHuffDec::kFastBits - l;
            uint32_t base = code << pad;
            uint16_t val = static_cast<uint16_t>(s | (uint16_t(l) << 8));
            uint32_t cnt = 1u << pad;
            for (uint32_t k = 0; k < cnt; ++k) dec.fast_sym_len[base + k] = val;
        }
    }
}

struct WireEncoderScratch {
    std::vector<uint8_t> ex_buf;
};

inline size_t bf16_hc4_compress(const uint16_t* src,
                                int T,
                                uint8_t* dst,
                                WireEncoderScratch& scr) {
    const size_t n_elems = static_cast<size_t>(T) * 8192ull;
    if (scr.ex_buf.size() < n_elems) scr.ex_buf.resize(n_elems);
    uint8_t* ex_all = scr.ex_buf.data();

    const int n_th = std::max(1, std::min({wire_omp_threads(), T, 8}));
    const int n_blocks = std::min(T, std::max(1, n_th * 2));

    const size_t hdr_bytes = (4 + 4 + 4 + 256 + static_cast<size_t>(n_blocks) * 4 + 15) & ~size_t(15);
    uint8_t* lo_dst  = dst + hdr_bytes;
    uint8_t* bit_dst = lo_dst + n_elems;

    alignas(64) uint32_t th_freq[16][256]{};

#ifdef _OPENMP
#pragma omp parallel num_threads(n_th)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        uint32_t* lf = th_freq[tid];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int t = 0; t < T; ++t) {
            const uint16_t* row = src + static_cast<size_t>(t) * 8192;
            uint8_t* lo_row     = lo_dst + static_cast<size_t>(t) * 8192;
            uint8_t* ex_row     = ex_all + static_cast<size_t>(t) * 8192;
#ifdef __ARM_NEON
            for (int d = 0; d < 2048; d += 16) {
                uint16x8_t u0a = vld1q_u16(row + d);
                uint16x8_t u0b = vld1q_u16(row + d + 8);
                uint16x8_t r0a = vorrq_u16(vshlq_n_u16(u0a, 1), vshrq_n_u16(u0a, 15));
                uint16x8_t r0b = vorrq_u16(vshlq_n_u16(u0b, 1), vshrq_n_u16(u0b, 15));
                uint8x16x2_t uz0 = vuzpq_u8(vreinterpretq_u8_u16(r0a), vreinterpretq_u8_u16(r0b));
                vst1q_u8(lo_row + d, uz0.val[0]);
                vst1q_u8(ex_row + d, uz0.val[1]);
                for (int s = 1; s < 4; ++s) {
                    const size_t roff = static_cast<size_t>(s) * 2048 + d;
                    uint16x8_t usa = vld1q_u16(row + roff);
                    uint16x8_t usb = vld1q_u16(row + roff + 8);
                    uint16x8_t rsa = vorrq_u16(vshlq_n_u16(usa, 1), vshrq_n_u16(usa, 15));
                    uint16x8_t rsb = vorrq_u16(vshlq_n_u16(usb, 1), vshrq_n_u16(usb, 15));
                    uint8x16x2_t uzs = vuzpq_u8(vreinterpretq_u8_u16(rsa), vreinterpretq_u8_u16(rsb));
                    vst1q_u8(lo_row + roff, uzs.val[0]);
                    vst1q_u8(ex_row + roff, vsubq_u8(uzs.val[1], uz0.val[1]));
                }
            }
#else
            for (int d = 0; d < 2048; ++d) {
                uint16_t u0  = row[d];
                uint16_t r0  = static_cast<uint16_t>((u0 << 1) | (u0 >> 15));
                lo_row[d]    = static_cast<uint8_t>(r0 & 0xFF);
                uint8_t e0   = static_cast<uint8_t>(r0 >> 8);
                ex_row[d]    = e0;
                for (int s = 1; s < 4; ++s) {
                    const size_t roff = static_cast<size_t>(s) * 2048 + d;
                    uint16_t us = row[roff];
                    uint16_t rs = static_cast<uint16_t>((us << 1) | (us >> 15));
                    lo_row[roff] = static_cast<uint8_t>(rs & 0xFF);
                    ex_row[roff] = static_cast<uint8_t>(static_cast<uint8_t>(rs >> 8) - e0);
                }
            }
#endif
            for (size_t k = 0; k < 8192; k += 4) {
                ++lf[ex_row[k + 0]]; ++lf[ex_row[k + 1]];
                ++lf[ex_row[k + 2]]; ++lf[ex_row[k + 3]];
            }
        }
    }

    uint32_t freq[256]{};
    for (int th = 0; th < n_th; ++th) {
        for (int s = 0; s < 256; ++s) freq[s] += th_freq[th][s];
    }
    uint8_t hlen[256];
    build_canonical_huff_lengths(freq, hlen);
    CanonicalHuffEnc enc;
    build_canonical_enc(hlen, enc);

    std::array<std::vector<uint8_t>, 16> blk_bs;
    uint32_t blk_sz[16]{};

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_th) schedule(static)
#endif
    for (int b = 0; b < n_blocks; ++b) {
        const int t0 = (b * T) / n_blocks;
        const int t1 = ((b + 1) * T) / n_blocks;
        const size_t sym_beg = static_cast<size_t>(t0) * 8192;
        const size_t sym_end = static_cast<size_t>(t1) * 8192;
        auto& out = blk_bs[b];
        out.resize((sym_end - sym_beg) * 2 + 16);
        uint8_t* p = out.data();
        uint64_t bitbuf = 0;
        int bitcnt = 0;
        for (size_t i = sym_beg; i < sym_end; ++i) {
            uint8_t sym = ex_all[i];
            uint8_t l   = enc.len[sym];
            bitbuf = (bitbuf << l) | enc.code[sym];
            bitcnt += l;
            if (bitcnt >= 32) {
                bitcnt -= 32;
                uint32_t w = __builtin_bswap32(static_cast<uint32_t>(bitbuf >> bitcnt));
                std::memcpy(p, &w, 4);
                p += 4;
            }
        }
        while (bitcnt > 0) {
            if (bitcnt >= 8) {
                bitcnt -= 8;
                *p++ = static_cast<uint8_t>(bitbuf >> bitcnt);
            } else {
                *p++ = static_cast<uint8_t>(bitbuf << (8 - bitcnt));
                bitcnt = 0;
            }
        }
        blk_sz[b] = static_cast<uint32_t>(p - out.data());
    }

    uint32_t magic = kWireMagic;
    uint32_t uT    = static_cast<uint32_t>(T);
    uint32_t uB    = static_cast<uint32_t>(n_blocks);
    std::memset(dst, 0, hdr_bytes);
    std::memcpy(dst + 0, &magic, 4);
    std::memcpy(dst + 4, &uT, 4);
    std::memcpy(dst + 8, &uB, 4);
    std::memcpy(dst + 12, hlen, 256);
    std::memcpy(dst + 268, blk_sz, static_cast<size_t>(n_blocks) * 4);

    size_t cur_off = 0;
    for (int b = 0; b < n_blocks; ++b) {
        std::memcpy(bit_dst + cur_off, blk_bs[b].data(), blk_sz[b]);
        cur_off += blk_sz[b];
    }
    return hdr_bytes + n_elems + cur_off;
}

inline void bf16_hc4_decompress(const uint8_t* src, size_t src_bytes, uint16_t* dst, int expected_T) {
    if (expected_T <= 0 || src_bytes < 12) {
        throw std::runtime_error("PP wire truncated header");
    }
    uint32_t magic = 0, uT = 0, uB = 0;
    std::memcpy(&magic, src + 0, 4);
    std::memcpy(&uT,    src + 4, 4);
    std::memcpy(&uB,    src + 8, 4);
    if (magic != kWireMagic || uT != static_cast<uint32_t>(expected_T) || uB == 0 || uB > 16) {
        throw std::runtime_error("PP wire corrupt header");
    }
    const int T = static_cast<int>(uT);
    const int n_blocks = static_cast<int>(uB);
    const size_t n_elems = static_cast<size_t>(T) * 8192ull;
    const size_t hdr_bytes = (4 + 4 + 4 + 256 + static_cast<size_t>(n_blocks) * 4 + 15) & ~size_t(15);
    if (hdr_bytes > src_bytes || n_elems > src_bytes - hdr_bytes) {
        throw std::runtime_error("PP wire truncated payload");
    }
    const size_t bit_avail = src_bytes - hdr_bytes - n_elems;

    uint8_t hlen[256];
    std::memcpy(hlen, src + 12, 256);
    uint32_t blk_sz[16]{};
    std::memcpy(blk_sz, src + 268, static_cast<size_t>(n_blocks) * 4);
    size_t blk_off[16]{};
    for (int b = 0; b < n_blocks; ++b) {
        if (b > 0) blk_off[b] = blk_off[b - 1] + blk_sz[b - 1];
        if (blk_sz[b] > bit_avail || blk_off[b] > bit_avail - blk_sz[b]) {
            throw std::runtime_error("PP wire block bounds overflow");
        }
    }

    CanonicalHuffDec dec;
    build_canonical_dec(hlen, dec);

    const uint8_t* lo_src  = src + hdr_bytes;
    const uint8_t* bit_src = lo_src + n_elems;
    const int n_th = std::max(1, std::min(std::max(1, wire_omp_threads()), n_blocks));
    std::atomic<bool> corrupt{false};

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_th) schedule(static)
#endif
    for (int b = 0; b < n_blocks; ++b) {
        if (corrupt.load(std::memory_order_relaxed)) continue;
        const int t0 = (b * T) / n_blocks;
        const int t1 = ((b + 1) * T) / n_blocks;
        const uint8_t* p   = bit_src + blk_off[b];
        const uint8_t* end = p + blk_sz[b];
        uint64_t bitbuf = 0;
        int bitcnt = 0;
        alignas(16) uint8_t ex_row[8192];

        for (int t = t0; t < t1; ++t) {
            bool row_bad = false;
            for (int i = 0; i < 8192; ++i) {
                if (bitcnt < 32) {
                    if (p + 4 <= end) {
                        uint32_t w;
                        std::memcpy(&w, p, 4);
                        p += 4;
                        bitbuf = (bitbuf << 32) | __builtin_bswap32(w);
                        bitcnt += 32;
                    } else {
                        while (bitcnt <= 56 && p < end) {
                            bitbuf = (bitbuf << 8) | (*p++);
                            bitcnt += 8;
                        }
                        if (bitcnt < 15) {
                            bitbuf <<= (15 - bitcnt);
                            bitcnt = 15;
                        }
                    }
                }
                uint32_t peek = static_cast<uint32_t>((bitbuf >> (bitcnt - CanonicalHuffDec::kFastBits)) &
                                                       ((1u << CanonicalHuffDec::kFastBits) - 1u));
                uint16_t sl = dec.fast_sym_len[peek];
                if (sl != 0) {
                    ex_row[i] = static_cast<uint8_t>(sl & 0xFFu);
                    bitcnt -= (sl >> 8);
                } else {
                    int l = CanonicalHuffDec::kFastBits + 1;
                    if (l > dec.max_len || bitcnt < l) { row_bad = true; break; }
                    uint32_t code = static_cast<uint32_t>((bitbuf >> (bitcnt - l)) & ((1u << l) - 1u));
                    while (l < dec.max_len && code >= dec.first_code[l + 1] >> 1) {
                        ++l;
                        if (bitcnt < l) { row_bad = true; break; }
                        code = static_cast<uint32_t>((bitbuf >> (bitcnt - l)) & ((1u << l) - 1u));
                    }
                    if (row_bad) break;
                    bool found = false;
                    while (l <= dec.max_len) {
                        uint32_t fc = dec.first_code[l];
                        uint32_t cnt = (l < 15) ? (dec.first_idx[l + 1] - dec.first_idx[l])
                                                : (256u - dec.first_idx[15]);
                        if (code >= fc && code < fc + cnt) { found = true; break; }
                        ++l;
                        if (l > dec.max_len || bitcnt < l) break;
                        code = static_cast<uint32_t>((bitbuf >> (bitcnt - l)) & ((1u << l) - 1u));
                    }
                    if (!found) { row_bad = true; break; }
                    uint32_t idx32 = static_cast<uint32_t>(dec.first_idx[l]) + (code - dec.first_code[l]);
                    if (idx32 >= 256u) { row_bad = true; break; }
                    ex_row[i] = dec.slow_syms[idx32];
                    bitcnt -= l;
                }
            }
            if (row_bad) {
                corrupt.store(true, std::memory_order_relaxed);
                break;
            }

            const uint8_t* lo_row = lo_src + static_cast<size_t>(t) * 8192;
            uint16_t* out_row     = dst + static_cast<size_t>(t) * 8192;
#ifdef __ARM_NEON
            for (int d = 0; d < 2048; d += 16) {
                uint8x16_t lo0 = vld1q_u8(lo_row + d);
                uint8x16_t e0  = vld1q_u8(ex_row + d);
                uint16x8_t u0a = vreinterpretq_u16_u8(vzip1q_u8(lo0, e0));
                uint16x8_t u0b = vreinterpretq_u16_u8(vzip2q_u8(lo0, e0));
                vst1q_u16(out_row + d,     vorrq_u16(vshrq_n_u16(u0a, 1), vshlq_n_u16(u0a, 15)));
                vst1q_u16(out_row + d + 8, vorrq_u16(vshrq_n_u16(u0b, 1), vshlq_n_u16(u0b, 15)));
                for (int s = 1; s < 4; ++s) {
                    const size_t roff = static_cast<size_t>(s) * 2048 + d;
                    uint8x16_t los = vld1q_u8(lo_row + roff);
                    uint8x16_t es  = vaddq_u8(e0, vld1q_u8(ex_row + roff));
                    uint16x8_t usa = vreinterpretq_u16_u8(vzip1q_u8(los, es));
                    uint16x8_t usb = vreinterpretq_u16_u8(vzip2q_u8(los, es));
                    vst1q_u16(out_row + roff,     vorrq_u16(vshrq_n_u16(usa, 1), vshlq_n_u16(usa, 15)));
                    vst1q_u16(out_row + roff + 8, vorrq_u16(vshrq_n_u16(usb, 1), vshlq_n_u16(usb, 15)));
                }
            }
#else
            for (int d = 0; d < 2048; ++d) {
                uint8_t e0   = ex_row[d];
                uint16_t r0  = static_cast<uint16_t>(lo_row[d]) | (static_cast<uint16_t>(e0) << 8);
                out_row[d]   = static_cast<uint16_t>((r0 >> 1) | (r0 << 15));
                for (int s = 1; s < 4; ++s) {
                    const size_t roff = static_cast<size_t>(s) * 2048 + d;
                    uint8_t es  = static_cast<uint8_t>(e0 + ex_row[roff]);
                    uint16_t rs = static_cast<uint16_t>(lo_row[roff]) | (static_cast<uint16_t>(es) << 8);
                    out_row[roff] = static_cast<uint16_t>((rs >> 1) | (rs << 15));
                }
            }
#endif
        }
    }
    if (corrupt.load(std::memory_order_relaxed)) {
        throw std::runtime_error("PP wire corrupt huffman bitstream");
    }
}

// ============================================================================
// Unified-Memory Zero-Copy TCP DMA (SO_ZEROCOPY / MSG_ZEROCOPY) + TCP_QUICKACK + Keepalive
// ============================================================================
inline void arm_quickack(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
}

inline bool configure_pp_socket(int fd, bool enable_zc) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
    int sndbuf = 8 * 1024 * 1024;
    int rcvbuf = 16 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
    timeval tv{60, 0};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    int idle = 15, intvl = 5, cnt = 3;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
    if (enable_zc) {
        if (setsockopt(fd, SOL_SOCKET, SO_ZEROCOPY, &one, sizeof(one)) == 0) {
            return true;
        }
    }
    return false;
}

inline bool resolve_ipv4_addr(const std::string& host, int port, sockaddr_in& out) {
    std::memset(&out, 0, sizeof(out));
    out.sin_family = AF_INET;
    out.sin_port   = htons(static_cast<uint16_t>(port));
    if (host.empty() || host == "0.0.0.0" || host == "*") {
        out.sin_addr.s_addr = htonl(INADDR_ANY);
        return true;
    }
    if (inet_pton(AF_INET, host.c_str(), &out.sin_addr) == 1) {
        return true;
    }
    addrinfo hints{};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) == 0 && res != nullptr) {
        out.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
        freeaddrinfo(res);
        return true;
    }
    if (res) freeaddrinfo(res);
    return false;
}

inline bool socket_alive(int fd) {
    if (fd < 0) return false;
    char c = 0;
    ssize_t r = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return false;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
    return true;
}

struct ZcTxRingState {
    bool     enabled = false;
    uint32_t next_seq = 0;
    uint32_t ack_head = 0; // contiguous completion frontier: every seq < ack_head (mod 2^32) is confirmed done
    bool     has_completed = false;
    uint32_t completed_seq = 0;
    std::unordered_set<uint32_t> ooo_done;

    static bool seq_le(uint32_t a, uint32_t b) {
        return static_cast<int32_t>(a - b) <= 0;
    }
    static bool seq_lt(uint32_t a, uint32_t b) {
        return static_cast<int32_t>(a - b) < 0;
    }

    bool is_done(uint32_t target_seq) const {
        return has_completed && seq_le(target_seq, completed_seq);
    }

    void reap(int fd) {
        if (!enabled) return;
        char cbuf[256];
        for (;;) {
            msghdr msg{};
            msg.msg_control = cbuf;
            msg.msg_controllen = sizeof(cbuf);
            ssize_t ret = recvmsg(fd, &msg, MSG_ERRQUEUE | MSG_DONTWAIT);
            if (ret < 0) break;
            for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
                if ((cm->cmsg_level == SOL_IP && cm->cmsg_type == IP_RECVERR) ||
                    (cm->cmsg_level == SOL_IPV6 && cm->cmsg_type == IPV6_RECVERR)) {
                    const auto* serr = reinterpret_cast<const sock_extended_err*>(CMSG_DATA(cm));
                    if (serr->ee_errno == 0 && serr->ee_origin == SO_EE_ORIGIN_ZEROCOPY) {
                        uint32_t lo = serr->ee_info;
                        uint32_t hi = serr->ee_data;
                        uint32_t span = hi - lo;
                        if (span >= 65536u) continue;
                        for (uint32_t k = 0; k <= span; ++k) {
                            uint32_t s = lo + k;
                            if (seq_le(ack_head, s) && seq_lt(s, next_seq)) {
                                ooo_done.insert(s);
                            }
                        }
                        while (seq_lt(ack_head, next_seq)) {
                            auto it = ooo_done.find(ack_head);
                            if (it == ooo_done.end()) break;
                            ooo_done.erase(it);
                            completed_seq = ack_head;
                            has_completed = true;
                            ++ack_head;
                        }
                    }
                }
            }
        }
    }

    void wait_seq(int fd, bool slot_armed, uint32_t target_seq) {
        if (!enabled || !slot_armed) return;
        reap(fd);
        int spins = 0;
        while (!is_done(target_seq)) {
            pollfd pfd{fd, POLLERR, 0};
            int pr = poll(&pfd, 1, 2);
            reap(fd);
            if (is_done(target_seq)) return;
            if ((pr > 0 && (pfd.revents & (POLLHUP | POLLNVAL))) || ++spins > 5000) {
                throw std::runtime_error("PP MSG_ZEROCOPY completion timeout");
            }
        }
    }

    void send_pinned(int fd, const void* data, size_t n, bool& out_armed, uint32_t& out_seq) {
        const char* ptr = static_cast<const char*>(data);
        bool use_zc = enabled && (n >= 65536);
        if (use_zc) reap(fd);
        while (n > 0) {
            int flags = MSG_NOSIGNAL | (use_zc ? MSG_ZEROCOPY : 0);
            ssize_t r = send(fd, ptr, n, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (use_zc && (errno == ENOBUFS || errno == ENOMEM || errno == EOPNOTSUPP || errno == EINVAL)) {
                    reap(fd);
                    use_zc = false;
                    continue;
                }
                throw std::runtime_error("transfer");
            }
            if (r == 0) throw std::runtime_error("transfer");
            if (use_zc) {
                out_armed = true;
                out_seq = next_seq++;
                reap(fd);
            }
            ptr += r;
            n -= static_cast<size_t>(r);
        }
    }
};

#endif // PICO_PP_WIRE_CONFIG_ONLY

} // namespace pp_wire
} // namespace pico
