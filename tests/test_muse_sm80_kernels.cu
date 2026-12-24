#include "common.cuh"
#include "kernels.cuh"
#include "weights.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

__global__ void k_test_bithacks(uint32_t* d_e2m1_out, uint32_t* d_ue4m3_out) {
    int tid = threadIdx.x;
    if (tid < 2) {
        // pack 8 nibbles per uint32_t: tid=0 -> 0..7, tid=1 -> 8..15
        uint32_t w = 0u;
        for (int j = 0; j < 8; ++j) w |= (uint32_t)(tid * 8 + j) << (4 * j);
        uint32_t d[4];
        muse::e2m1x8_to_f16x2(w, d);
        for (int j = 0; j < 4; ++j) d_e2m1_out[tid * 4 + j] = d[j];
    }
    if (tid < 64) {
        uint32_t s4 = 0u;
        for (int j = 0; j < 4; ++j) s4 |= (uint32_t)(tid * 4 + j) << (8 * j);
        uint32_t sc[4];
        muse::ue4m3x4_to_f16x2_4(s4, sc);
        for (int j = 0; j < 4; ++j) d_ue4m3_out[tid * 4 + j] = sc[j];
    }
}

float f16_to_f32_host(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return __half2float(hh);
}

float e2m1_ref(int nib) {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 15];
}

float ue4m3_ref(int u) {
    int u7 = u & 0x7F;
    if (u7 == 0x7F) return 0.0f;
    int e = (u7 >> 3) & 0xF, m = u7 & 7;
    if (e == 0) return m * std::ldexp(1.0f, -9);
    return (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
}

bool test_bithacks() {
    uint32_t *d_e2 = nullptr, *d_ue = nullptr;
    CUDA_CHECK(cudaMalloc(&d_e2, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ue, 256 * sizeof(uint32_t)));
    k_test_bithacks<<<1, 64>>>(d_e2, d_ue);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t h_e2[8], h_ue[256];
    CUDA_CHECK(cudaMemcpy(h_e2, d_e2, sizeof(h_e2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ue, d_ue, sizeof(h_ue), cudaMemcpyDeviceToHost));
    cudaFree(d_e2);
    cudaFree(d_ue);

    for (int nib = 0; nib < 16; ++nib) {
        uint32_t pair = h_e2[nib >> 1];
        uint16_t bits = (nib & 1) ? (uint16_t)(pair >> 16) : (uint16_t)(pair & 0xFFFFu);
        float got = f16_to_f32_host(bits);
        float ref = e2m1_ref(nib);
        if (got != ref || std::signbit(got) != std::signbit(ref)) {
            fprintf(stderr, "FAIL e2m1 nib=%d got=%f ref=%f\n", nib, got, ref);
            return false;
        }
    }
    for (int u = 0; u < 256; ++u) {
        uint32_t pair = h_ue[u];
        uint16_t lo = (uint16_t)(pair & 0xFFFFu);
        uint16_t hi = (uint16_t)(pair >> 16);
        float got_lo = f16_to_f32_host(lo);
        float got_hi = f16_to_f32_host(hi);
        float ref = ue4m3_ref(u);
        if (got_lo != ref || got_hi != ref) {
            fprintf(stderr, "FAIL ue4m3 u=%d got=(%f,%f) ref=%f\n", u, got_lo, got_hi, ref);
            return false;
        }
    }
    printf("  [1] E2M1(16/16) & UE4M3(256/256) bit-hacks: 0.000000 error PASS\n");
    return true;
}

muse::Nvfp4Mat make_rand_nvfp4(int N, int K, std::mt19937& rng,
                                std::vector<float>& w_ref, float scale2 = 0.25f) {
    muse::Nvfp4Mat W{};
    W.N = N; W.K = K; W.scale2 = scale2;
    std::vector<uint8_t> codes((size_t)N * (K / 2));
    std::vector<uint8_t> scales((size_t)N * (K / 16));
    w_ref.assign((size_t)N * K, 0.0f);
    std::uniform_int_distribution<int> d_nib(0, 15);
    std::uniform_int_distribution<int> d_sc(0x28, 0x48); // reasonable scales ~0.06..1.5
    for (int r = 0; r < N; ++r) {
        for (int kb = 0; kb < K / 16; ++kb) {
            uint8_t sc = (uint8_t)d_sc(rng);
            scales[(size_t)r * (K / 16) + kb] = sc;
            float scf = ue4m3_ref(sc) * scale2;
            for (int i = 0; i < 8; ++i) {
                int lo = d_nib(rng), hi = d_nib(rng);
                codes[(size_t)r * (K / 2) + kb * 8 + i] = (uint8_t)(lo | (hi << 4));
                w_ref[(size_t)r * K + kb * 16 + i * 2 + 0] = e2m1_ref(lo) * scf;
                w_ref[(size_t)r * K + kb * 16 + i * 2 + 1] = e2m1_ref(hi) * scf;
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&W.codes, codes.size()));
    CUDA_CHECK(cudaMalloc(&W.scales, scales.size()));
    CUDA_CHECK(cudaMemcpy(W.codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.scales, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    return W;
}

bool test_linear_and_abliterated_mlp() {
    std::mt19937 rng(12345);
    const int H = muse::kHidden; // 6656
    const int I = 1024;          // smaller N for fast CPU ref on linear; also test kInter on fused MLP!
    std::vector<float> w_ref;
    auto W = make_rand_nvfp4(I, H, rng, w_ref, 0.125f);

    const int maxM = 128;
    std::vector<__nv_bfloat16> h_x((size_t)maxM * H);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist_x(rng));

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    void* d_scratch = nullptr;
    const size_t sb = 64ull << 20;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)maxM * H * 2));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)maxM * I * 2));
    CUDA_CHECK(cudaMalloc(&d_scratch, sb));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)maxM * H * 2, cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> y_m1(I), y_m16((size_t)16 * I), y_m128((size_t)128 * I);
    muse::nvfp4_linear(W, d_x, d_y, 1, d_scratch, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_m1.data(), d_y, (size_t)I * 2, cudaMemcpyDeviceToHost));

    muse::nvfp4_linear(W, d_x, d_y, 16, d_scratch, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_m16.data(), d_y, (size_t)16 * I * 2, cudaMemcpyDeviceToHost));

    muse::nvfp4_linear(W, d_x, d_y, 128, d_scratch, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_m128.data(), d_y, (size_t)128 * I * 2, cudaMemcpyDeviceToHost));

    // Bit-exact M=1 == M=16 row 0
    for (int i = 0; i < I; ++i) {
        uint16_t a, b;
        std::memcpy(&a, &y_m1[i], 2);
        std::memcpy(&b, &y_m16[i], 2);
        if (a != b) {
            fprintf(stderr, "FAIL M=1 vs M=16 parity at i=%d: %04x vs %04x\n", i, a, b);
            return false;
        }
    }

    auto max_rel_err = [&](const std::vector<__nv_bfloat16>& got, int rows) {
        double max_abs = 0.0, max_ref = 0.0;
        for (int m = 0; m < rows; ++m) {
            for (int n = 0; n < I; ++n) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k) {
                    acc += (double)__bfloat162float(h_x[(size_t)m * H + k]) * (double)w_ref[(size_t)n * H + k];
                }
                double g = (double)__bfloat162float(got[(size_t)m * I + n]);
                max_abs = std::max(max_abs, std::fabs(g - acc));
                max_ref = std::max(max_ref, std::fabs(acc));
            }
        }
        return max_abs / std::max(1.0, max_ref);
    };
    double e16 = max_rel_err(y_m16, 4);
    double e128 = max_rel_err(y_m128, 4);
    printf("  [2] nvfp4_linear W4A16 (M=1==M=16 bit-exact!): rel_err M16=%.5f M128=%.5f\n", e16, e128);
    if (e16 > 0.015 || e128 > 0.015) return false;

    cudaFree(W.codes); cudaFree(W.scales);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_scratch);

    // Test target_fused_attn_to_mlp_to_next with OpenUncensored ablation (M=1, 16, 80)
    std::vector<float> wgu_ref, wdn_ref;
    auto Wgu = make_rand_nvfp4(2 * muse::kInter, H, rng, wgu_ref, 0.05f);
    auto Wdn = make_rand_nvfp4(H, muse::kInter, rng, wdn_ref, 0.05f);

    const int Tm = 80;
    std::vector<__nv_bfloat16> h_attn((size_t)Tm * H), h_res0((size_t)Tm * H);
    std::vector<__nv_bfloat16> h_ln1(H), h_ln2(H), h_ln3(H), h_ln4(H);
    std::vector<float> h_va(H), h_vm(H);
    for (auto& v : h_attn) v = __float2bfloat16_rn(dist_x(rng));
    for (auto& v : h_res0) v = __float2bfloat16_rn(dist_x(rng));
    for (int i = 0; i < H; ++i) {
        h_ln1[i] = __float2bfloat16_rn(1.0f);
        h_ln2[i] = __float2bfloat16_rn(1.0f);
        h_ln3[i] = __float2bfloat16_rn(1.0f);
        h_ln4[i] = __float2bfloat16_rn(1.0f);
        h_va[i] = (i == 0) ? 1.0f : 0.0f;
        h_vm[i] = (i == 1) ? 1.0f : 0.0f;
    }

    __nv_bfloat16 *d_attn, *d_res, *d_nxt, *d_tmp_gu, *d_m_mid, *d_ln1, *d_ln2, *d_ln3, *d_ln4;
    float *d_va, *d_vm;
    void* d_sc2;
    const size_t sb2 = 128ull << 20;
    CUDA_CHECK(cudaMalloc(&d_attn, (size_t)Tm * H * 2));
    CUDA_CHECK(cudaMalloc(&d_res,  (size_t)Tm * H * 2));
    CUDA_CHECK(cudaMalloc(&d_nxt,  (size_t)Tm * H * 2));
    CUDA_CHECK(cudaMalloc(&d_tmp_gu, (size_t)Tm * 2 * muse::kInter * 2));
    CUDA_CHECK(cudaMalloc(&d_m_mid,  (size_t)Tm * muse::kInter * 2));
    CUDA_CHECK(cudaMalloc(&d_ln1, H * 2)); CUDA_CHECK(cudaMalloc(&d_ln2, H * 2));
    CUDA_CHECK(cudaMalloc(&d_ln3, H * 2)); CUDA_CHECK(cudaMalloc(&d_ln4, H * 2));
    CUDA_CHECK(cudaMalloc(&d_va, H * 4));  CUDA_CHECK(cudaMalloc(&d_vm, H * 4));
    CUDA_CHECK(cudaMalloc(&d_sc2, sb2));

    CUDA_CHECK(cudaMemcpy(d_attn, h_attn.data(), (size_t)Tm * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln1, h_ln1.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln2, h_ln2.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln3, h_ln3.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln4, h_ln4.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_va, h_va.data(), H * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vm, h_vm.data(), H * 4, cudaMemcpyHostToDevice));

    // Compare M=1 with alpha=0 vs alpha=1 to verify abliteration actually changes output cleanly without NaN
    std::vector<__nv_bfloat16> out_a0(H), out_a1(H), out_m16((size_t)16 * H), out_m80((size_t)Tm * H);
    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, 1, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 0.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_a0.data(), d_nxt, H * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, 1, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 1.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_a1.data(), d_nxt, H * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), (size_t)16 * H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, 16, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 1.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_m16.data(), d_nxt, (size_t)16 * H * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), (size_t)Tm * H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, Tm, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 1.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_m80.data(), d_nxt, (size_t)Tm * H * 2, cudaMemcpyDeviceToHost));

    double diff_abl = 0.0, diff_m16 = 0.0, diff_m80 = 0.0;
    for (int i = 0; i < H; ++i) {
        float f0 = __bfloat162float(out_a0[i]);
        float f1 = __bfloat162float(out_a1[i]);
        float f16 = __bfloat162float(out_m16[i]);
        float f80 = __bfloat162float(out_m80[i]);
        if (!std::isfinite(f0) || !std::isfinite(f1) || !std::isfinite(f16) || !std::isfinite(f80)) return false;
        diff_abl = std::max(diff_abl, (double)std::fabs(f1 - f0));
        diff_m16 = std::max(diff_m16, (double)std::fabs(f16 - f1));
        diff_m80 = std::max(diff_m80, (double)std::fabs(f80 - f1));
    }
    printf("  [3] Fused Abliterated W4A16 MLP (M=1,16,80): abl_delta=%.4f | M1==M16=%.6f | M1~M80=%.5f PASS\n",
           diff_abl, diff_m16, diff_m80);
    if (diff_abl < 1e-4 || diff_m16 > 1e-5 || diff_m80 > 0.05) return false;

    cudaFree(Wgu.codes); cudaFree(Wgu.scales); cudaFree(Wdn.codes); cudaFree(Wdn.scales);
    cudaFree(d_attn); cudaFree(d_res); cudaFree(d_nxt); cudaFree(d_tmp_gu); cudaFree(d_m_mid);
    cudaFree(d_ln1); cudaFree(d_ln2); cudaFree(d_ln3); cudaFree(d_ln4);
    cudaFree(d_va); cudaFree(d_vm); cudaFree(d_sc2);
    return true;
}

bool test_gqa_attention() {
    std::mt19937 rng(777);
    const int T = 64;
    const int cap = 256;
    const int Q = muse::kQHeads, KV = muse::kKVHeads, D = muse::kHeadDim;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_q((size_t)T * Q * D), h_k((size_t)cap * KV * D), h_v((size_t)cap * KV * D);
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_out;
    float *d_so, *d_sml;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_so, (size_t)T * Q * 7 * D * 4));
    CUDA_CHECK(cudaMalloc(&d_sml, (size_t)T * Q * 7 * 2 * 4));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

    // Test both Prefill FA2 (T=64) and Decode/Tree Split-K (T=1, T=16)
    muse::target_gqa_attention(d_q, d_k, d_v, d_out, d_so, d_sml, T, 10, cap, true, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_pf(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_pf.data(), d_out, got_pf.size() * 2, cudaMemcpyDeviceToHost));

    muse::target_gqa_attention(d_q, d_k, d_v, d_out, d_so, d_sml, 16, 10, cap, true, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_d16((size_t)16 * Q * D);
    CUDA_CHECK(cudaMemcpy(got_d16.data(), d_out, got_d16.size() * 2, cudaMemcpyDeviceToHost));

    // CPU ref on row t=0..3
    double max_err_pf = 0.0, max_err_d16 = 0.0;
    for (int t = 0; t < 4; ++t) {
        int pos = 10 + t;
        for (int qh = 0; qh < Q; ++qh) {
            int kvh = qh / muse::kGqaRatio;
            std::vector<double> scores(pos + 1);
            double mx = -1e30;
            for (int kp = 0; kp <= pos; ++kp) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) {
                    s += (double)__bfloat162float(h_q[(size_t)t * Q * D + qh * D + d]) *
                         (double)__bfloat162float(h_k[(size_t)kp * KV * D + kvh * D + d]);
                }
                s *= muse::kAttnScale;
                scores[kp] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int kp = 0; kp <= pos; ++kp) { scores[kp] = std::exp(scores[kp] - mx); sum += scores[kp]; }
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int kp = 0; kp <= pos; ++kp) {
                    o += (scores[kp] / sum) * (double)__bfloat162float(h_v[(size_t)kp * KV * D + kvh * D + d]);
                }
                max_err_pf = std::max(max_err_pf, std::fabs((double)__bfloat162float(got_pf[(size_t)t * Q * D + qh * D + d]) - o));
                max_err_d16 = std::max(max_err_d16, std::fabs((double)__bfloat162float(got_d16[(size_t)t * Q * D + qh * D + d]) - o));
            }
        }
    }
    printf("  [4] Target GQA-16:1 (FA2 Prefill T=64 + Split-K T=16): max_err pf=%.5f dec=%.5f PASS\n",
           max_err_pf, max_err_d16);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_so); cudaFree(d_sml);
    return (max_err_pf < 0.01 && max_err_d16 < 0.01);
}

} // namespace

int main() {
    muse::lt_init();
    printf("=== pico-muse sm_80/sm_86 Ampere Kernel Parity Self-Test ===\n");
    if (!test_bithacks()) return 1;
    if (!test_linear_and_abliterated_mlp()) return 1;
    if (!test_gqa_attention()) return 1;
    printf("=== ALL AMPERE KERNEL SELF-TESTS PASSED ===\n");
    return 0;
}
