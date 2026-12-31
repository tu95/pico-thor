#include "weights.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace muse {

namespace {

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Bounded short-lived std::thread swizzle (avoids lingering libgomp TLS thread pools)
void swizzle_nvfp4_scales(const uint8_t* h_scales, uint8_t* h_swiz, int N, int KB) {
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* sr = h_scales + (size_t)r * KB;
            for (int kb = 0; kb < KB; ++kb) {
                h_swiz[nvfp4_sf_idx(r, kb, KB)] = sr[kb];
            }
        }
    };
    const unsigned hw = std::thread::hardware_concurrency();
    const int n_threads = (N >= 1024 && hw > 1) ? std::min<int>(4, static_cast<int>(hw)) : 1;
    if (n_threads <= 1) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(n_threads - 1));
    const int chunk = (N + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; ++t) {
        int r0 = t * chunk;
        int r1 = std::min(N, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    worker(0, std::min(N, chunk));
    for (auto& th : ts) th.join();
}

} // namespace

MuseWeights::~MuseWeights() {
    for (void* p : allocs_) {
        if (p) cudaFree(p);
    }
}

void* MuseWeights::alloc_gpu(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t aligned = (bytes + 255ull) & ~255ull;
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, aligned));
    allocs_.push_back(p);
    total_bytes_ += aligned;
    return p;
}

__nv_bfloat16* MuseWeights::load_bf16(const pico::SafetensorsRepo& repo,
                                      const std::string& name,
                                      bool add_one,
                                      std::string& err) {
    const pico::TensorEntry* t = repo.find(name);
    if (!t) {
        err = "Missing BF16 tensor: " + name;
        return nullptr;
    }
    int64_t n = t->numel();
    std::vector<uint16_t> host_bf16(static_cast<size_t>(n));
    if (t->dtype == pico::DType::BF16) {
        if (!repo.read_tensor_raw(*t, host_bf16.data(), err)) return nullptr;
        if (add_one) {
            for (int64_t i = 0; i < n; ++i) {
                host_bf16[i] = f32_to_bf16_bits(bf16_bits_to_f32(host_bf16[i]) + 1.0f);
            }
        }
    } else if (t->dtype == pico::DType::F32 || t->dtype == pico::DType::F16) {
        std::vector<float> tmp;
        if (!repo.read_tensor_f32(*t, tmp, err)) return nullptr;
        for (int64_t i = 0; i < n; ++i) {
            host_bf16[i] = f32_to_bf16_bits(tmp[i] + (add_one ? 1.0f : 0.0f));
        }
    } else {
        err = "Unsupported dtype for BF16 tensor: " + name;
        return nullptr;
    }
    auto* dev = static_cast<__nv_bfloat16*>(alloc_gpu(static_cast<size_t>(n) * 2));
    CUDA_CHECK(cudaMemcpy(dev, host_bf16.data(), static_cast<size_t>(n) * 2, cudaMemcpyHostToDevice));
    return dev;
}

bool MuseWeights::load_nvfp4(const pico::SafetensorsRepo& repo,
                             const std::string& prefix,
                             Nvfp4Mat& out,
                             bool load_input_scale,
                             bool pre_swizzle,
                             std::string& err) {
    const pico::TensorEntry* tw = repo.find(prefix + ".weight");
    if (!tw) {
        err = "Missing weight tensor for: " + prefix;
        return false;
    }
    if (tw->shape.size() != 2) {
        err = "Unexpected non-2D weight shape for: " + prefix;
        return false;
    }

    // Native BF16 path (zero-loss: embed_tokens, lm_head, DFlash-2 in mixed-precision checkpoints)
    if (tw->dtype == pico::DType::BF16) {
        out.fmt    = WeightFormat::BF16;
        out.N      = static_cast<int>(tw->shape[0]);
        out.K      = static_cast<int>(tw->shape[1]);
        out.scale2 = 1.0f;
        std::vector<uint8_t> h_raw(tw->nbytes);
        if (!repo.read_tensor_raw(*tw, h_raw.data(), err)) return false;
        out.bf16 = static_cast<__nv_bfloat16*>(alloc_gpu(tw->nbytes));
        CUDA_CHECK(cudaMemcpy(out.bf16, h_raw.data(), tw->nbytes, cudaMemcpyHostToDevice));
        out.bf16_cache = out.bf16;
        return true;
    }

    // Native 128x128 Block-wise FP8 E4M3 path (zero-loss: Coder393 FP8_PB_WO Attention)
    if (tw->dtype == pico::DType::F8_E4M3) {
        const pico::TensorEntry* tsi = repo.find(prefix + ".weight_scale_inv");
        if (!tsi) {
            err = "Missing weight_scale_inv for FP8 tensor: " + prefix;
            return false;
        }
        out.fmt    = WeightFormat::FP8_BLOCK128;
        out.N      = static_cast<int>(tw->shape[0]);
        out.K      = static_cast<int>(tw->shape[1]);
        out.scale2 = 1.0f;
        if ((out.N % 128) != 0 || (out.K % 128) != 0) {
            err = "FP8_BLOCK128 shape not 128-aligned for: " + prefix;
            return false;
        }
        const int nb = out.N / 128;
        const int kb = out.K / 128;
        if (tsi->shape.size() != 2 || tsi->shape[0] != nb || tsi->shape[1] != kb) {
            err = "Unexpected FP8 weight_scale_inv shape for: " + prefix;
            return false;
        }
        std::vector<uint8_t> h_fp8(tw->nbytes);
        if (!repo.read_tensor_raw(*tw, h_fp8.data(), err)) return false;
        out.fp8 = static_cast<uint8_t*>(alloc_gpu(tw->nbytes));
        CUDA_CHECK(cudaMemcpy(out.fp8, h_fp8.data(), tw->nbytes, cudaMemcpyHostToDevice));

        std::vector<float> h_si;
        if (!repo.read_tensor_f32(*tsi, h_si, err)) return false;
        out.fp8_scale_inv = static_cast<float*>(alloc_gpu(h_si.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(out.fp8_scale_inv, h_si.data(), h_si.size() * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Native ModelOpt NVFP4 path (U8 packed E2M1 + FP8 E4M3 group-16 scales + F32 scale2)
    const pico::TensorEntry* ts  = repo.find(prefix + ".weight_scale");
    const pico::TensorEntry* ts2 = repo.find(prefix + ".weight_scale_2");
    if (!ts || !ts2) {
        err = "Missing NVFP4 scales for: " + prefix;
        return false;
    }
    if (tw->dtype != pico::DType::U8) {
        err = "Unexpected NVFP4 weight dtype for: " + prefix;
        return false;
    }
    out.fmt = WeightFormat::NVFP4;
    out.N   = static_cast<int>(tw->shape[0]);
    out.K   = static_cast<int>(tw->shape[1] * 2);
    const int KB = out.K / 16;
    if (ts->shape.size() != 2 || ts->shape[0] != out.N || ts->shape[1] != KB) {
        err = "Unexpected NVFP4 scale shape for: " + prefix;
        return false;
    }

    std::vector<float> s2;
    if (!repo.read_tensor_f32(*ts2, s2, err) || s2.empty()) return false;
    out.scale2 = s2[0];

    if (load_input_scale) {
        const pico::TensorEntry* tin = repo.find(prefix + ".input_scale");
        if (tin) {
            std::vector<float> ins;
            if (repo.read_tensor_f32(*tin, ins, err) && !ins.empty()) out.input_scale = ins[0];
        }
    }

    std::vector<uint8_t> h_codes(tw->nbytes);
    if (!repo.read_tensor_raw(*tw, h_codes.data(), err)) return false;
    out.codes = static_cast<uint8_t*>(alloc_gpu(tw->nbytes));
    CUDA_CHECK(cudaMemcpy(out.codes, h_codes.data(), tw->nbytes, cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_scales(ts->nbytes);
    if (!repo.read_tensor_raw(*ts, h_scales.data(), err)) return false;
    out.scales = static_cast<uint8_t*>(alloc_gpu(ts->nbytes));
    CUDA_CHECK(cudaMemcpy(out.scales, h_scales.data(), ts->nbytes, cudaMemcpyHostToDevice));

    if (pre_swizzle) {
        const int N_pad128 = (out.N + 127) & ~127;
        const int KB_pad4  = (KB + 3) & ~3;
        std::vector<uint8_t> h_swiz((size_t)N_pad128 * KB_pad4, 0u);
        swizzle_nvfp4_scales(h_scales.data(), h_swiz.data(), out.N, KB);
        out.scales_swiz = static_cast<uint8_t*>(alloc_gpu(h_swiz.size()));
        CUDA_CHECK(cudaMemcpy(out.scales_swiz, h_swiz.data(), h_swiz.size(), cudaMemcpyHostToDevice));
    }
    return true;
}

bool MuseWeights::load_nvfp4_fused_n(const pico::SafetensorsRepo& repo,
                                     const std::vector<std::string>& prefixes,
                                     Nvfp4Mat& out, bool pre_swizzle, std::string& err) {
    const size_t n_parts = prefixes.size();
    const pico::TensorEntry* tw0 = repo.find(prefixes[0] + ".weight");
    if (!tw0 || tw0->shape.size() != 2) {
        err = "Missing/invalid weight in fused for: " + prefixes[0];
        return false;
    }

    // Native BF16 fused concatenation along N (DFlash-2 BF16 qkv_proj)
    if (tw0->dtype == pico::DType::BF16) {
        int total_N = 0, K = static_cast<int>(tw0->shape[1]);
        size_t total_b = 0;
        std::vector<const pico::TensorEntry*> tws(n_parts);
        for (size_t i = 0; i < n_parts; ++i) {
            tws[i] = repo.find(prefixes[i] + ".weight");
            if (!tws[i] || tws[i]->dtype != pico::DType::BF16 || tws[i]->shape.size() != 2 ||
                static_cast<int>(tws[i]->shape[1]) != K) {
                err = "BF16 fused shape/dtype mismatch for: " + prefixes[i];
                return false;
            }
            total_N += static_cast<int>(tws[i]->shape[0]);
            total_b += tws[i]->nbytes;
        }
        std::vector<uint8_t> h_raw(total_b);
        size_t off = 0;
        for (size_t i = 0; i < n_parts; ++i) {
            if (!repo.read_tensor_raw(*tws[i], h_raw.data() + off, err)) return false;
            off += tws[i]->nbytes;
        }
        out.fmt    = WeightFormat::BF16;
        out.N      = total_N;
        out.K      = K;
        out.scale2 = 1.0f;
        out.bf16   = static_cast<__nv_bfloat16*>(alloc_gpu(total_b));
        CUDA_CHECK(cudaMemcpy(out.bf16, h_raw.data(), total_b, cudaMemcpyHostToDevice));
        out.bf16_cache = out.bf16;
        return true;
    }

    // Native FP8_BLOCK128 fused concatenation along N (Coder393 qkvg_proj: 4096+256+256+4096)
    if (tw0->dtype == pico::DType::F8_E4M3) {
        int total_N = 0, K = static_cast<int>(tw0->shape[1]);
        if ((K % 128) != 0) {
            err = "FP8_BLOCK128 fused K not 128-aligned for: " + prefixes[0];
            return false;
        }
        const int kb = K / 128;
        size_t total_fp8_b = 0;
        std::vector<const pico::TensorEntry*> tws(n_parts), tsis(n_parts);
        for (size_t i = 0; i < n_parts; ++i) {
            tws[i]  = repo.find(prefixes[i] + ".weight");
            tsis[i] = repo.find(prefixes[i] + ".weight_scale_inv");
            if (!tws[i] || !tsis[i] || tws[i]->dtype != pico::DType::F8_E4M3 || tws[i]->shape.size() != 2) {
                err = "FP8 fused missing/dtype mismatch for: " + prefixes[i];
                return false;
            }
            int ni = static_cast<int>(tws[i]->shape[0]);
            int ki = static_cast<int>(tws[i]->shape[1]);
            if (ki != K || (ni % 128) != 0 || tsis[i]->shape.size() != 2 ||
                tsis[i]->shape[0] != ni / 128 || tsis[i]->shape[1] != kb) {
                err = "FP8 fused shape mismatch for: " + prefixes[i];
                return false;
            }
            total_N     += ni;
            total_fp8_b += tws[i]->nbytes;
        }
        std::vector<uint8_t> h_fp8(total_fp8_b);
        std::vector<float>   h_si;
        h_si.reserve((size_t)(total_N / 128) * kb);
        size_t foff = 0;
        for (size_t i = 0; i < n_parts; ++i) {
            if (!repo.read_tensor_raw(*tws[i], h_fp8.data() + foff, err)) return false;
            foff += tws[i]->nbytes;
            std::vector<float> si_part;
            if (!repo.read_tensor_f32(*tsis[i], si_part, err)) return false;
            h_si.insert(h_si.end(), si_part.begin(), si_part.end());
        }
        out.fmt           = WeightFormat::FP8_BLOCK128;
        out.N             = total_N;
        out.K             = K;
        out.scale2        = 1.0f;
        out.fp8           = static_cast<uint8_t*>(alloc_gpu(total_fp8_b));
        out.fp8_scale_inv = static_cast<float*>(alloc_gpu(h_si.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(out.fp8, h_fp8.data(), total_fp8_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(out.fp8_scale_inv, h_si.data(), h_si.size() * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    int total_N = 0, K = 0;
    float ref_s2 = 0.0f;
    size_t total_cb = 0, total_sb = 0;
    std::vector<const pico::TensorEntry*> tws(n_parts), tss(n_parts);

    for (size_t i = 0; i < n_parts; ++i) {
        tws[i] = repo.find(prefixes[i] + ".weight");
        tss[i] = repo.find(prefixes[i] + ".weight_scale");
        const pico::TensorEntry* ts2 = repo.find(prefixes[i] + ".weight_scale_2");
        if (!tws[i] || !tss[i] || !ts2) {
            err = "Missing NVFP4 triplet in fused for: " + prefixes[i];
            return false;
        }
        int ni = static_cast<int>(tws[i]->shape[0]);
        int ki = static_cast<int>(tws[i]->shape[1] * 2);
        if (i == 0) K = ki;
        else if (ki != K) { err = "K mismatch in fused: " + prefixes[i]; return false; }
        std::vector<float> s2;
        if (!repo.read_tensor_f32(*ts2, s2, err) || s2.empty()) return false;
        if (i == 0) ref_s2 = s2[0];
        else if (std::fabs(s2[0] - ref_s2) > 1e-10f * std::max(1.0f, std::fabs(ref_s2))) {
            err = "scale2 mismatch in fused for " + prefixes[i];
            return false;
        }
        total_N  += ni;
        total_cb += tws[i]->nbytes;
        total_sb += tss[i]->nbytes;
    }

    std::vector<uint8_t> h_codes(total_cb);
    std::vector<uint8_t> h_scales(total_sb);
    size_t coff = 0, soff = 0;
    for (size_t i = 0; i < n_parts; ++i) {
        if (!repo.read_tensor_raw(*tws[i], h_codes.data() + coff, err)) return false;
        if (!repo.read_tensor_raw(*tss[i], h_scales.data() + soff, err)) return false;
        coff += tws[i]->nbytes;
        soff += tss[i]->nbytes;
    }
    out.fmt    = WeightFormat::NVFP4;
    out.N      = total_N;
    out.K      = K;
    out.scale2 = ref_s2;
    out.codes  = static_cast<uint8_t*>(alloc_gpu(total_cb));
    CUDA_CHECK(cudaMemcpy(out.codes, h_codes.data(), total_cb, cudaMemcpyHostToDevice));
    out.scales = static_cast<uint8_t*>(alloc_gpu(total_sb));
    CUDA_CHECK(cudaMemcpy(out.scales, h_scales.data(), total_sb, cudaMemcpyHostToDevice));

    if (pre_swizzle) {
        const int KB       = out.K / 16;
        const int N_pad128 = (out.N + 127) & ~127;
        const int KB_pad4  = (KB + 3) & ~3;
        std::vector<uint8_t> h_swiz((size_t)N_pad128 * KB_pad4, 0u);
        swizzle_nvfp4_scales(h_scales.data(), h_swiz.data(), out.N, KB);
        out.scales_swiz = static_cast<uint8_t*>(alloc_gpu(h_swiz.size()));
        CUDA_CHECK(cudaMemcpy(out.scales_swiz, h_swiz.data(), h_swiz.size(), cudaMemcpyHostToDevice));
    }
    return true;
}

bool MuseWeights::load_target(const std::string& model_dir, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    pico::SafetensorsRepo repo;
    if (!repo.open(model_dir, err)) return false;

    size_t bytes_before = total_bytes_;
    if (!load_nvfp4(repo, "model.language_model.embed_tokens", embed_tokens, false, false, err)) return false;
    final_norm = load_bf16(repo, "model.language_model.norm.weight", false, err);
    if (!final_norm) return false;
    if (!load_nvfp4(repo, "lm_head", lm_head, false, false, err)) return false;

    for (int l = 0; l < kLayers; ++l) {
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        auto& lw = layers[l];
        lw.input_ln     = load_bf16(repo, p + "input_layernorm.weight", true, err);
        lw.post_attn_ln = load_bf16(repo, p + "post_attention_layernorm.weight", true, err);
        lw.pre_ffn_ln   = load_bf16(repo, p + "pre_feedforward_layernorm.weight", true, err);
        lw.post_ffn_ln  = load_bf16(repo, p + "post_feedforward_layernorm.weight", true, err);
        if (!lw.input_ln || !lw.post_attn_ln || !lw.pre_ffn_ln || !lw.post_ffn_ln) return false;

        if (!load_nvfp4_fused_n(repo, {p + "self_attn.q_proj", p + "self_attn.k_proj",
                                       p + "self_attn.v_proj", p + "self_attn.gate_proj"},
                                lw.qkvg_proj, false, err)) return false;
        if (!load_nvfp4(repo, p + "self_attn.o_proj", lw.o_proj, false, false, err)) return false;

        if (!load_nvfp4_fused_n(repo, {p + "mlp.gate_proj", p + "mlp.up_proj"},
                                lw.mlp_gu, true, err)) return false;
        if (!load_nvfp4(repo, p + "mlp.down_proj", lw.mlp_down, true, true, err)) return false;
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto fmt_name = [](WeightFormat f) -> const char* {
        switch (f) {
            case WeightFormat::BF16:         return "BF16";
            case WeightFormat::FP8_BLOCK128: return "FP8_PB128";
            default:                         return "NVFP4";
        }
    };
    fprintf(stderr, "[MuseWeights] Loaded target (52L text: emb=%s head=%s attn=%s mlp=%s): %.2f GiB in %.2fs\n",
            fmt_name(embed_tokens.fmt), fmt_name(lm_head.fmt),
            fmt_name(layers[0].qkvg_proj.fmt), fmt_name(layers[0].mlp_gu.fmt),
            (double)(total_bytes_ - bytes_before) / (1024.0 * 1024.0 * 1024.0), sec);
    return true;
}

bool MuseWeights::load_dflash(const std::string& draft_dir, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    pico::SafetensorsRepo repo;
    if (!repo.open(draft_dir, err)) return false;

    size_t bytes_before = total_bytes_;
    if (!load_nvfp4(repo, "fc", df.fc, false, false, err)) return false;
    df.hidden_norm = load_bf16(repo, "hidden_norm.weight", false, err);
    df.norm        = load_bf16(repo, "norm.weight", false, err);
    if (!df.hidden_norm || !df.norm) return false;

    df.sel_hidden_proj = load_bf16(repo, "candidate_selector.hidden_projection.weight", false, err);
    df.sel_pred_cb     = load_bf16(repo, "candidate_selector.predecessor_codebook", false, err);
    df.sel_succ_cb     = load_bf16(repo, "candidate_selector.successor_codebook", false, err);
    if (!df.sel_hidden_proj || !df.sel_pred_cb || !df.sel_succ_cb) return false;

    for (int l = 0; l < kDfLayers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = df.layers[l];
        lw.input_ln     = load_bf16(repo, p + "input_layernorm.weight", false, err);
        lw.post_attn_ln = load_bf16(repo, p + "post_attention_layernorm.weight", false, err);
        lw.attn_conv.base_kernel = load_bf16(repo, p + "attention_conv.base_kernel", false, err);
        lw.attn_conv.kernel_proj = load_bf16(repo, p + "attention_conv.kernel_projection.weight", false, err);
        lw.mlp_conv.base_kernel  = load_bf16(repo, p + "mlp_conv.base_kernel", false, err);
        lw.mlp_conv.kernel_proj  = load_bf16(repo, p + "mlp_conv.kernel_projection.weight", false, err);
        lw.q_norm = load_bf16(repo, p + "self_attn.q_norm.weight", false, err);
        lw.k_norm = load_bf16(repo, p + "self_attn.k_norm.weight", false, err);
        if (!lw.input_ln || !lw.post_attn_ln || !lw.attn_conv.base_kernel ||
            !lw.attn_conv.kernel_proj || !lw.mlp_conv.base_kernel ||
            !lw.mlp_conv.kernel_proj || !lw.q_norm || !lw.k_norm) return false;

        if (!load_nvfp4_fused_n(repo, {p + "self_attn.q_proj", p + "self_attn.k_proj",
                                       p + "self_attn.v_proj"}, lw.qkv_proj, false, err)) return false;
        // Zero-copy view of [K(1024), V(1024)] inside fused qkv_proj for df_ingest_ctx
        lw.kv_proj.fmt    = lw.qkv_proj.fmt;
        lw.kv_proj.scale2 = lw.qkv_proj.scale2;
        lw.kv_proj.N      = 2 * kDfKVDim;
        lw.kv_proj.K      = kHidden;
        if (lw.qkv_proj.fmt == WeightFormat::BF16) {
            lw.kv_proj.bf16       = lw.qkv_proj.bf16 + (size_t)kDfQDim * kHidden;
            lw.kv_proj.bf16_cache = lw.kv_proj.bf16;
        } else if (lw.qkv_proj.fmt == WeightFormat::FP8_BLOCK128) {
            lw.kv_proj.fp8           = lw.qkv_proj.fp8 + (size_t)kDfQDim * kHidden;
            lw.kv_proj.fp8_scale_inv = lw.qkv_proj.fp8_scale_inv + (size_t)(kDfQDim / 128) * (kHidden / 128);
        } else {
            lw.kv_proj.codes  = lw.qkv_proj.codes  + (size_t)kDfQDim * (kHidden >> 1);
            lw.kv_proj.scales = lw.qkv_proj.scales + (size_t)kDfQDim * (kHidden >> 4);
        }
        if (!load_nvfp4(repo, p + "self_attn.o_proj", lw.o_proj, false, false, err)) return false;
        if (load_nvfp4_fused_n(repo, {p + "mlp.gate_proj", p + "mlp.up_proj"}, lw.mlp_gu, false, err)) {
            const int n_half = lw.mlp_gu.N >> 1;
            lw.mlp_gate = lw.mlp_gu;
            lw.mlp_gate.N = n_half;
            lw.mlp_up = lw.mlp_gu;
            lw.mlp_up.N = n_half;
            if (lw.mlp_gu.fmt == WeightFormat::BF16) {
                lw.mlp_up.bf16 = lw.mlp_gu.bf16 + (size_t)n_half * lw.mlp_gu.K;
                lw.mlp_up.bf16_cache = lw.mlp_up.bf16;
            } else if (lw.mlp_gu.fmt == WeightFormat::FP8_BLOCK128) {
                lw.mlp_up.fp8 = lw.mlp_gu.fp8 + (size_t)n_half * lw.mlp_gu.K;
                lw.mlp_up.fp8_scale_inv = lw.mlp_gu.fp8_scale_inv + (size_t)(n_half / 128) * (lw.mlp_gu.K / 128);
            } else {
                lw.mlp_up.codes  = lw.mlp_gu.codes  + (size_t)n_half * (lw.mlp_gu.K >> 1);
                lw.mlp_up.scales = lw.mlp_gu.scales + (size_t)n_half * (lw.mlp_gu.K >> 4);
            }
        } else {
            err.clear();
            if (!load_nvfp4(repo, p + "mlp.gate_proj", lw.mlp_gate, false, false, err)) return false;
            if (!load_nvfp4(repo, p + "mlp.up_proj", lw.mlp_up, false, false, err)) return false;
        }
        if (!load_nvfp4(repo, p + "mlp.down_proj", lw.mlp_down, false, false, err)) return false;
    }

    df.loaded = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[MuseWeights] Loaded DFlash-2 (5L %s): %.2f GiB in %.2fs\n",
            (df.fc.fmt == WeightFormat::BF16) ? "BF16" :
            (df.fc.fmt == WeightFormat::FP8_BLOCK128) ? "FP8_PB128" : "NVFP4",
            (double)(total_bytes_ - bytes_before) / (1024.0 * 1024.0 * 1024.0), sec);
    return true;
}

} // namespace muse
