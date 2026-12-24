#include "weights.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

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
    const pico::TensorEntry* tw  = repo.find(prefix + ".weight");
    const pico::TensorEntry* ts  = repo.find(prefix + ".weight_scale");
    const pico::TensorEntry* ts2 = repo.find(prefix + ".weight_scale_2");
    if (!tw || !ts || !ts2) {
        err = "Missing NVFP4 triplet for: " + prefix;
        return false;
    }
    if (tw->shape.size() != 2 || tw->dtype != pico::DType::U8) {
        err = "Unexpected NVFP4 weight shape/dtype for: " + prefix;
        return false;
    }
    out.N = static_cast<int>(tw->shape[0]);
    out.K = static_cast<int>(tw->shape[1] * 2);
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
#pragma omp parallel for schedule(static)
        for (int r = 0; r < out.N; ++r) {
            const uint8_t* sr = h_scales.data() + (size_t)r * KB;
            for (int kb = 0; kb < KB; ++kb) {
                h_swiz[nvfp4_sf_idx(r, kb, KB)] = sr[kb];
            }
        }
        out.scales_swiz = static_cast<uint8_t*>(alloc_gpu(h_swiz.size()));
        CUDA_CHECK(cudaMemcpy(out.scales_swiz, h_swiz.data(), h_swiz.size(), cudaMemcpyHostToDevice));
    }
    return true;
}

bool MuseWeights::load_nvfp4_fused_n(const pico::SafetensorsRepo& repo,
                                     const std::vector<std::string>& prefixes,
                                     Nvfp4Mat& out, bool pre_swizzle, std::string& err) {
    const size_t n_parts = prefixes.size();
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
    out.N = total_N;
    out.K = K;
    out.scale2 = ref_s2;
    out.codes = static_cast<uint8_t*>(alloc_gpu(total_cb));
    CUDA_CHECK(cudaMemcpy(out.codes, h_codes.data(), total_cb, cudaMemcpyHostToDevice));
    out.scales = static_cast<uint8_t*>(alloc_gpu(total_sb));
    CUDA_CHECK(cudaMemcpy(out.scales, h_scales.data(), total_sb, cudaMemcpyHostToDevice));

    if (pre_swizzle) {
        const int KB       = out.K / 16;
        const int N_pad128 = (out.N + 127) & ~127;
        const int KB_pad4  = (KB + 3) & ~3;
        std::vector<uint8_t> h_swiz((size_t)N_pad128 * KB_pad4, 0u);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < out.N; ++r) {
            const uint8_t* sr = h_scales.data() + (size_t)r * KB;
            for (int kb = 0; kb < KB; ++kb) {
                h_swiz[nvfp4_sf_idx(r, kb, KB)] = sr[kb];
            }
        }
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

#ifdef MUSE_BLACKWELL_TARGET
    constexpr bool kPreSwiz = true;
#else
    constexpr bool kPreSwiz = false;
#endif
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
                                lw.mlp_gu, kPreSwiz, err)) return false;
        if (!load_nvfp4(repo, p + "mlp.down_proj", lw.mlp_down, kPreSwiz, true, err)) return false;
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[MuseWeights] Loaded target (52L NVFP4 text + fused QKVGate/MLP-GU + swizzled MLP scales): %.2f GiB in %.2fs\n",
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
        lw.kv_proj.codes  = lw.qkv_proj.codes  + (size_t)kDfQDim * (kHidden >> 1);
        lw.kv_proj.scales = lw.qkv_proj.scales + (size_t)kDfQDim * (kHidden >> 4);
        lw.kv_proj.scale2 = lw.qkv_proj.scale2;
        lw.kv_proj.N      = 2 * kDfKVDim;
        lw.kv_proj.K      = kHidden;
        if (!load_nvfp4(repo, p + "self_attn.o_proj", lw.o_proj, false, false, err)) return false;
        if (!load_nvfp4(repo, p + "mlp.gate_proj", lw.mlp_gate, false, false, err)) return false;
        if (!load_nvfp4(repo, p + "mlp.up_proj", lw.mlp_up, false, false, err)) return false;
        if (!load_nvfp4(repo, p + "mlp.down_proj", lw.mlp_down, false, false, err)) return false;
    }

    df.loaded = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[MuseWeights] Loaded DFlash-2 (5L NVFP4): %.2f GiB in %.2fs\n",
            (double)(total_bytes_ - bytes_before) / (1024.0 * 1024.0 * 1024.0), sec);
    return true;
}

bool MuseWeights::load_mxfp8(const pico::SafetensorsRepo& repo,
                             const std::string& prefix,
                             Mxfp8Mat& out,
                             std::string& err) {
    const pico::TensorEntry* tw = repo.find(prefix + ".weight");
    const pico::TensorEntry* ts = repo.find(prefix + ".weight_scale_inv");
    if (!tw || !ts) {
        err = "Missing MXFP8 pair for: " + prefix;
        return false;
    }
    if (tw->shape.size() != 2 || tw->dtype != pico::DType::F8_E4M3) {
        err = "Unexpected MXFP8 weight shape/dtype for: " + prefix;
        return false;
    }
    out.N = static_cast<int>(tw->shape[0]);
    out.K = static_cast<int>(tw->shape[1]);
    if (out.K % 32 != 0 || ts->shape.size() != 2 ||
        ts->shape[0] != out.N || ts->shape[1] != out.K / 32 ||
        ts->dtype != pico::DType::U8) {
        err = "Unexpected MXFP8 weight_scale_inv shape/dtype for: " + prefix;
        return false;
    }
    size_t wbytes = static_cast<size_t>(out.N) * out.K;
    size_t sbytes = static_cast<size_t>(out.N) * (out.K / 32);
    std::vector<uint8_t> h_w(wbytes), h_s(sbytes);
    if (!repo.read_tensor_raw(*tw, h_w.data(), err)) return false;
    if (!repo.read_tensor_raw(*ts, h_s.data(), err)) return false;

    out.w = static_cast<__nv_fp8_e4m3*>(alloc_gpu(wbytes));
    out.scales = static_cast<uint8_t*>(alloc_gpu(sbytes));
    CUDA_CHECK(cudaMemcpy(out.w, h_w.data(), wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(out.scales, h_s.data(), sbytes, cudaMemcpyHostToDevice));
    return true;
}

bool MuseWeights::load_vision(const std::string& model_dir, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    pico::SafetensorsRepo repo;
    if (!repo.open(model_dir, err)) return false;

    if (!repo.find("model.vision_tower.patch_embedder.patch_embedding.weight")) {
        vis.loaded = false;
        fprintf(stderr, "[MuseWeights] No vision_tower tensors found in %s (text-only mode)\n",
                model_dir.c_str());
        return true;
    }

    size_t bytes_before = total_bytes_;
    vis.patch_emb   = load_bf16(repo, "model.vision_tower.patch_embedder.patch_embedding.weight", false, err);
    vis.pos_emb     = load_bf16(repo, "model.vision_tower.patch_embedder.position_embedding_table.weight", false, err);
    vis.ln_pre_w    = load_bf16(repo, "model.vision_tower.ln_pre.weight", false, err);
    vis.ln_pre_b    = load_bf16(repo, "model.vision_tower.ln_pre.bias", false, err);
    vis.ln_post_w   = load_bf16(repo, "model.vision_tower.ln_post.weight", false, err);
    vis.ln_post_b   = load_bf16(repo, "model.vision_tower.ln_post.bias", false, err);
    vis.adapter_fc1 = load_bf16(repo, "model.vision_adapter.fc1.weight", false, err);
    vis.adapter_fc2 = load_bf16(repo, "model.vision_adapter.fc2.weight", false, err);
    vis.projection  = load_bf16(repo, "model.vision_projection.weight", false, err);
    if (!vis.patch_emb || !vis.pos_emb || !vis.ln_pre_w || !vis.ln_pre_b ||
        !vis.ln_post_w || !vis.ln_post_b || !vis.adapter_fc1 ||
        !vis.adapter_fc2 || !vis.projection) return false;

    for (int l = 0; l < kVisLayers; ++l) {
        std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        auto& lw = vis.layers[l];
        lw.norm1_w   = load_bf16(repo, p + "norm1.weight", false, err);
        lw.norm1_b   = load_bf16(repo, p + "norm1.bias", false, err);
        lw.norm2_w   = load_bf16(repo, p + "norm2.weight", false, err);
        lw.norm2_b   = load_bf16(repo, p + "norm2.bias", false, err);
        lw.q_bias    = load_bf16(repo, p + "attn.q_proj.bias", false, err);
        lw.k_bias    = load_bf16(repo, p + "attn.k_proj.bias", false, err);
        lw.v_bias    = load_bf16(repo, p + "attn.v_proj.bias", false, err);
        lw.proj_bias = load_bf16(repo, p + "attn.proj.bias", false, err);
        lw.fc1_bias  = load_bf16(repo, p + "mlp.fc1.bias", false, err);
        lw.fc2_bias  = load_bf16(repo, p + "mlp.fc2.bias", false, err);
        if (!lw.norm1_w || !lw.norm1_b || !lw.norm2_w || !lw.norm2_b ||
            !lw.q_bias || !lw.k_bias || !lw.v_bias || !lw.proj_bias ||
            !lw.fc1_bias || !lw.fc2_bias) return false;

        if (!load_mxfp8(repo, p + "attn.q_proj", lw.q_proj, err)) return false;
        if (!load_mxfp8(repo, p + "attn.k_proj", lw.k_proj, err)) return false;
        if (!load_mxfp8(repo, p + "attn.v_proj", lw.v_proj, err)) return false;
        if (!load_mxfp8(repo, p + "attn.proj",   lw.proj,   err)) return false;
        if (!load_nvfp4(repo, p + "mlp.fc1",     lw.fc1, false, false, err)) return false;
        if (!load_mxfp8(repo, p + "mlp.fc2",     lw.fc2,    err)) return false;
    }

    vis.loaded = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[MuseWeights] Loaded ViT-G/14 Vision (50L MXFP8+NVFP4 + Adapter + Proj): %.2f GiB in %.2fs\n",
            (double)(total_bytes_ - bytes_before) / (1024.0 * 1024.0 * 1024.0), sec);
    return true;
}

} // namespace muse
