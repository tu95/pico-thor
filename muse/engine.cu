#include "engine.cuh"
#include "kernels.cuh"

#include <cuda.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace muse {
namespace {

inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline float rand_u01(uint64_t& s) {
    return static_cast<float>((xorshift64(s) >> 40) * (1.0 / 16777216.0));
}

// Copy [T - src_row_off, kHidden] starting at src[src_row_off] into strided aux_concat[t, tap_idx * kHidden ..]
__global__ void k_scatter_aux_tap(const __nv_bfloat16* __restrict__ src,
                                  __nv_bfloat16* __restrict__ aux_concat,
                                  int n_rows, int tap_idx, int src_row_off = 0) {
    const int t  = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = kHidden >> 3;
    if (t >= n_rows || c4 >= n4) return;
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)(src_row_off + t) * kHidden);
    uint4*       dp = reinterpret_cast<uint4*>(aux_concat + ((size_t)t * kDfNumTaps + tap_idx) * kHidden);
    dp[c4] = sp[c4];
}

} // namespace

void MuseEngine::invalidate_graphs() {
    auto destroy = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
    destroy(graph_m1_);            destroy(graph_m1_greedy_);
    destroy(graph_m16_);           destroy(graph_m16_greedy_);
    destroy(graph_tree16_);        destroy(graph_tree16_greedy_);
    destroy(graph_tree32_);        destroy(graph_tree32_greedy_);
    destroy(graph_tree48_);        destroy(graph_tree48_greedy_);
    destroy(graph_df_);            destroy(graph_df_tree_);
}

MuseEngine::~MuseEngine() {
    invalidate_graphs();
    if (h_step_args_)      cudaFreeHost(h_step_args_);
    if (h_tree_args_)      cudaFreeHost(h_tree_args_);
    if (h_ids_pin_)        cudaFreeHost(h_ids_pin_);
    if (h_cand_ids_pin_)   cudaFreeHost(h_cand_ids_pin_);
    if (h_p0_pin_)         cudaFreeHost(h_p0_pin_);
    if (h_ptrans_pin_)     cudaFreeHost(h_ptrans_pin_);
    if (h_accept_idx_pin_) cudaFreeHost(h_accept_idx_pin_);
    if (h_argmax_pin_)     cudaFreeHost(h_argmax_pin_);
    if (ev_aux_ready_)     cudaEventDestroy(ev_aux_ready_);
    if (ev_df_ready_)      cudaEventDestroy(ev_df_ready_);
    if (df_stream_)        cudaStreamDestroy(df_stream_);
    if (stream_)           cudaStreamDestroy(stream_);
}

bool MuseEngine::init(const std::string& model_dir,
                      const std::string& draft_dir,
                      int max_context,
                      std::string& err) {
    max_ctx_ = std::max(4096, max_context);
    (void)cuInit(0);
    int low_prio = 0, high_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess && high_prio < low_prio) {
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_,    cudaStreamNonBlocking, high_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&df_stream_, cudaStreamNonBlocking, low_prio));
    } else {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUDA_CHECK(cudaStreamCreateWithFlags(&df_stream_, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_aux_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_df_ready_,  cudaEventDisableTiming));
    lt_init();

    if (!weights_.load_target(model_dir, err)) return false;
    if (!draft_dir.empty()) {
        if (!weights_.load_dflash(draft_dir, err)) return false;
    }
    if (!weights_.load_vision(model_dir, err)) return false;
    if (!vision_enc_.init(weights_.vis, err)) return false;

    // Allocate KV caches (100% BF16 zero-loss!)
    const size_t swa_bytes  = (size_t)kSwaLayers  * kSwaRingCap * kKVHeads * kHeadDim * 2;
    const size_t full_bytes = (size_t)kFullLayers * max_ctx_    * kKVHeads * kHeadDim * 2;
    swa_k_.alloc(swa_bytes);
    swa_v_.alloc(swa_bytes);
    full_k_.alloc(full_bytes);
    full_v_.alloc(full_bytes);
    kv_bytes_ = 2 * (swa_bytes + full_bytes);

    if (weights_.df.loaded) {
        const size_t df_kv_bytes = (size_t)kDfLayers * kDfRingCap * kDfKVHeads * kDfHeadDim * 2;
        df_k_.alloc(df_kv_bytes);
        df_v_.alloc(df_kv_bytes);
        kv_bytes_ += 2 * df_kv_bytes;
    }

    // Allocate workspace (zero-initialized so M_pad128 tail rows never contain NaN/Inf!)
    d_ids_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    x_res_.alloc((size_t)kMaxChunk * kHidden * 2);     x_res_.zero(stream_);
    x_norm_.alloc((size_t)kMaxChunk * kHidden * 2);    x_norm_.zero(stream_);
    q_buf_.alloc((size_t)kMaxChunk * kQDim * 2);       q_buf_.zero(stream_);
    qkvg_buf_.alloc((size_t)kMaxChunk * kQkvgDim * 2); qkvg_buf_.zero(stream_);
    attn_out_.alloc((size_t)kMaxChunk * kQDim * 2);    attn_out_.zero(stream_);
    k_buf_.alloc((size_t)kMaxChunk * kDfKVDim * 2);
    v_buf_.alloc((size_t)kMaxChunk * kDfKVDim * 2);
    mlp_mid_.alloc((size_t)kMaxChunk * kInter * 2);
    mlp_gu_tmp_.alloc((size_t)2 * kMaxChunk * kInter * 2);
    gemm_scratch_.alloc(128ull << 20); // 128 MiB -> unchunked single-tile QKVGate tcgen05 BF16!
    split_o_.alloc((size_t)kMaxTreeNodes * kQHeads * 7 * kHeadDim * sizeof(float));
    split_ml_.alloc((size_t)kMaxTreeNodes * kQHeads * 7 * 2 * sizeof(float));
    d_logits_.alloc((size_t)kMaxTreeNodes * kVocab * sizeof(float));

    if (weights_.df.loaded) {
        // DFlash-2 sliding window is kDfWindow=2048 -> never needs more than kDfWindow rows!
        aux_concat_.alloc((size_t)kDfWindow * kDfNumTaps * kHidden * 2); aux_concat_.zero(stream_);
        df_ctx_proj_.alloc((size_t)kDfWindow * kHidden * 2);             df_ctx_proj_.zero(stream_);
        df_kv_tmp_.alloc((size_t)kDfWindow * 2 * kDfKVDim * 2);          df_kv_tmp_.zero(stream_);
        df_conv_coeff_.alloc((size_t)kDfBlock * 2 * 2 * kDfConvNGroups * 2);
        df_conv_tmp_.alloc((size_t)kDfBlock * kHidden * 2);
        df_sel_h_.alloc((size_t)kDfDrafts * kDfSelRank * 2);
        d_cand_ids_.alloc((size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t));
        d_unary_vals_.alloc((size_t)kDfDrafts * kDfSelTopK * sizeof(float));
        d_topk_tmp_v_.alloc((size_t)kDfDrafts * 64 * kDfSelTopK * sizeof(float));
        d_topk_tmp_i_.alloc((size_t)kDfDrafts * 64 * kDfSelTopK * sizeof(int32_t));
        d_draft_out_.alloc((size_t)kDfDrafts * sizeof(int32_t));
        d_q_rows_.alloc((size_t)kDfDrafts * kDfSelTopK * sizeof(float));
        d_uniforms_.alloc((size_t)kDfDrafts * sizeof(float));
        d_p0_.alloc((size_t)kDfSelTopK * sizeof(float));
        d_ptrans_.alloc((size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float));
    }
    d_argmax_ids_.alloc((size_t)kMaxTreeNodes * sizeof(int32_t));
    d_step_args_.alloc(sizeof(StepArgs));
    d_tree_args_.alloc(sizeof(TreeArgs));
    d_accept_idx_.alloc((size_t)kMaxTreeNodes * sizeof(int32_t));
    CUDA_CHECK(cudaHostAlloc(&h_step_args_,      sizeof(StepArgs), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tree_args_,      sizeof(TreeArgs), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ids_pin_,        (size_t)kMaxTreeNodes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_cand_ids_pin_,   (size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_p0_pin_,         (size_t)kDfSelTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ptrans_pin_,     (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_accept_idx_pin_, (size_t)kMaxTreeNodes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_,     (size_t)kMaxTreeNodes * sizeof(int32_t), cudaHostAllocDefault));

    h_logits_.resize((size_t)kDfBlock * kVocab);
    h_probs_.resize(kVocab);

    // Optional env overrides for quick ablation/diagnostics
    if (const char* e = std::getenv("MUSE_W4A4_MLP")) w4a4_mlp_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_CUDA_GRAPH")) use_graphs_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_DF_TAP_SHIFT")) df_tap_shift_ = std::atoi(e);
    if (const char* e = std::getenv("MUSE_DF_EMBED_NORM")) df_embed_norm_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_DF_UNARY_XFORM")) df_unary_transform_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_MODE")) use_ddtree_ = (std::strcmp(e, "linear") != 0 && std::strcmp(e, "0") != 0);
    if (const char* e = std::getenv("MUSE_TREE_MAX_N")) tree_max_n_ = std::max(16, std::min(std::atoi(e), kMaxTreeNodes));
    if (const char* e = std::getenv("MUSE_TREE_SUFFIX")) tree_use_suffix_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_DYNAMIC")) tree_dynamic_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_COST16")) { tree_cost16_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST32")) { tree_cost32_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST48")) { tree_cost48_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_PREFILL_CHUNK")) prefill_chunk_ = std::max(128, std::min(std::atoi(e), kMaxChunk));

    // Zero-loss memoized BF16 prefill weight cache: if >= 11 GiB free GPU RAM (holds even at 1M context!),
    // pre-populate exact e2m1*ue4m3 BF16 weights for qkvg_proj, o_proj, df.fc, and dl.kv_proj once in 37ms!
    bool precache_w4a16 = true;
    if (const char* e = std::getenv("MUSE_PRECACHE_W4A16")) precache_w4a16 = (std::atoi(e) != 0);
    if (precache_w4a16) {
        size_t fb0 = 0, tb0 = 0;
        cudaMemGetInfo(&fb0, &tb0);
        size_t need_bytes = 0;
        for (int l = 0; l < kLayers; ++l) {
            need_bytes += (size_t)weights_.layers[l].qkvg_proj.N * weights_.layers[l].qkvg_proj.K * 2;
            need_bytes += (size_t)weights_.layers[l].o_proj.N    * weights_.layers[l].o_proj.K    * 2;
        }
        if (weights_.df.loaded) {
            need_bytes += (size_t)weights_.df.fc.N * weights_.df.fc.K * 2;
            for (int l = 0; l < kDfLayers; ++l) {
                need_bytes += (size_t)weights_.df.layers[l].kv_proj.N * weights_.df.layers[l].kv_proj.K * 2;
            }
        }
        if (fb0 >= need_bytes + (2ull << 30)) {
            auto cache_one = [&](Nvfp4Mat& W) {
                W.bf16_cache = static_cast<__nv_bfloat16*>(weights_.alloc_extra_gpu((size_t)W.N * W.K * 2));
                nvfp4_dequant_to_bf16(W, W.bf16_cache, stream_);
            };
            for (int l = 0; l < kLayers; ++l) {
                cache_one(weights_.layers[l].qkvg_proj);
                cache_one(weights_.layers[l].o_proj);
            }
            if (weights_.df.loaded) {
                cache_one(weights_.df.fc);
                for (int l = 0; l < kDfLayers; ++l) {
                    cache_one(weights_.df.layers[l].kv_proj);
                }
            }
#ifndef MUSE_BLACKWELL_TARGET
            // On 80G A100 (no native W4A4), opportunistically cache mlp_down (~12.9 GiB) and mlp_gu (~25.7 GiB)
            // in BF16 for 0.000 ms prefill dequantization overhead when free VRAM >= need + 4 GiB!
            size_t fb1 = 0, tb1 = 0;
            cudaMemGetInfo(&fb1, &tb1);
            size_t dn_bytes = 0, gu_bytes = 0;
            for (int l = 0; l < kLayers; ++l) {
                dn_bytes += (size_t)weights_.layers[l].mlp_down.N * weights_.layers[l].mlp_down.K * 2;
                gu_bytes += (size_t)weights_.layers[l].mlp_gu.N   * weights_.layers[l].mlp_gu.K   * 2;
            }
            if (fb1 >= dn_bytes + (4ull << 30)) {
                for (int l = 0; l < kLayers; ++l) cache_one(weights_.layers[l].mlp_down);
                fb1 -= dn_bytes;
                if (fb1 >= gu_bytes + (4ull << 30)) {
                    for (int l = 0; l < kLayers; ++l) cache_one(weights_.layers[l].mlp_gu);
                }
            }
#endif
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[MuseEngine] Ready! max_ctx=%d, weights=%.2f GiB, KV=%.2f GiB, GPU free=%.2f / %.2f GiB, vision=%s, dflash=%s, ddtree=%s(maxN=%d,suffix=%d,dyn=%d)\n",
            max_ctx_,
            (double)weights_.total_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
            (double)kv_bytes_ / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0),
            (double)total_b / (1024.0 * 1024.0 * 1024.0),
            has_vision() ? "ON" : "OFF",
            weights_.df.loaded ? "ON" : "OFF",
            (weights_.df.loaded && use_ddtree_) ? "ON" : "OFF",
            tree_max_n_, tree_use_suffix_ ? 1 : 0, tree_dynamic_ ? 1 : 0);
    return true;
}

void MuseEngine::set_subspace_basis(const HostSubspaceBasis& basis, float alpha_override) {
    if (!basis.valid()) return;
    if (!d_ablate_u_.ptr) {
        d_ablate_u_.alloc((size_t)2 * kHidden * sizeof(float));
        d_ablate_u_.zero(stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ablate_u_.ptr, basis.u.data(),
                               basis.u.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    ablate_is_ou_     = false;
    ablate_recipe_    = "mabl_residual_subspace";
    ablate_rank_      = basis.hdr.rank;
    ablate_layer_beg_ = std::max(0, basis.hdr.layer_beg);
    ablate_layer_end_ = std::min(kLayers - 1, basis.hdr.layer_end);
    ablate_alpha_     = (alpha_override >= 0.0f) ? alpha_override : basis.hdr.def_alpha;
    invalidate_graphs();
    reset_prefix_cache();
}

void MuseEngine::set_openuncensored_edit(const HostOpenUncensoredEdit& edit, float alpha_override) {
    if (!edit.valid()) return;
    const size_t nbytes = edit.v_interleaved.size() * sizeof(float);
    if (!d_ablate_ou_v_.ptr) {
        d_ablate_ou_v_.alloc(nbytes);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ablate_ou_v_.ptr, edit.v_interleaved.data(),
                               nbytes, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    h_ablate_ou_s_    = edit.s_interleaved;
    ablate_is_ou_     = true;
    ablate_recipe_    = edit.recipe;
    ablate_rank_      = 1;
    ablate_layer_beg_ = 0;
    ablate_layer_end_ = kLayers - 1;
    ablate_alpha_     = (alpha_override >= 0.0f) ? alpha_override : 1.0f;
    invalidate_graphs();
    reset_prefix_cache();
}

bool MuseEngine::load_subspace_file(const std::string& path, float alpha_override, std::string& err) {
    const bool is_st = (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors");
    if (is_st) {
        HostOpenUncensoredEdit ou;
        if (!ou.load_safetensors(path, err)) return false;
        set_openuncensored_edit(ou, alpha_override);
        fprintf(stderr, "[MuseEngine] Loaded OpenUncensored HF abliteration safetensors: %s (recipe=%s, 52L o_proj+down_proj pre-postnorm, alpha=%.2f, %.2f MiB VRAM)\n",
                path.c_str(), ablate_recipe_.c_str(), ablate_alpha_,
                (double)(ou.v_interleaved.size() * sizeof(float)) / (1024.0 * 1024.0));
        return true;
    }
    HostSubspaceBasis b;
    if (!b.load(path, err)) {
        // Fallback: try safetensors even if filename doesn't end in .safetensors
        std::string st_err;
        HostOpenUncensoredEdit ou;
        if (ou.load_safetensors(path, st_err)) {
            err.clear();
            set_openuncensored_edit(ou, alpha_override);
            fprintf(stderr, "[MuseEngine] Loaded OpenUncensored HF abliteration safetensors: %s (recipe=%s, 52L o_proj+down_proj pre-postnorm, alpha=%.2f, %.2f MiB VRAM)\n",
                    path.c_str(), ablate_recipe_.c_str(), ablate_alpha_,
                    (double)(ou.v_interleaved.size() * sizeof(float)) / (1024.0 * 1024.0));
            return true;
        }
        return false;
    }
    set_subspace_basis(b, alpha_override);
    fprintf(stderr, "[MuseEngine] Loaded LoRA-free orthogonal subspace: %s (rank=%d, src_L=%d, layers=[%d..%d], alpha=%.2f, %.1f KiB VRAM)\n",
            path.c_str(), ablate_rank_, b.hdr.src_layer, ablate_layer_beg_, ablate_layer_end_, ablate_alpha_,
            (double)(ablate_rank_ * kHidden * sizeof(float)) / 1024.0);
    return true;
}

void MuseEngine::collect_last_token_residuals(const std::vector<int32_t>& prompt_ids,
                                              std::vector<float>& out_layers_f32) {
    out_layers_f32.assign((size_t)kLayers * kHidden, 0.0f);
    const int T = static_cast<int>(prompt_ids.size());
    if (T <= 0 || T > kMaxChunk) return;

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, prompt_ids.data(), (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, true, stream_, weights_.layers[0].input_ln, x_nrm);

    const size_t swa_layer_stride  = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    const size_t full_layer_stride = (size_t)max_ctx_    * kKVHeads * kHeadDim;
    std::vector<uint16_t> h_row(kHidden);

    for (int l = 0; l < kLayers; ++l) {
        const auto& lw = weights_.layers[l];
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, true);
        const bool is_full = is_full_layer(l);
        __nv_bfloat16* kc = is_full
            ? (full_k_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride)
            : (swa_k_.as<__nv_bfloat16>()  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
        __nv_bfloat16* vc = is_full
            ? (full_v_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride)
            : (swa_v_.as<__nv_bfloat16>()  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
        const int cap = is_full ? max_ctx_ : kSwaRingCap;

        target_qk_norm_rope_store_fused(qkvg, q_buf, kc, vc, T, 0, cap, is_full, stream_);
        target_gqa_attention(q_buf, kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                             T, 0, cap, is_full, stream_, nullptr, nullptr, nullptr, qkvg);
        nvfp4_linear(lw.o_proj, a_out, x_nrm, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, true);
        const __nv_bfloat16* next_in = (l + 1 < kLayers) ? weights_.layers[l + 1].input_ln : nullptr;
        __nv_bfloat16* next_out      = (l + 1 < kLayers) ? x_nrm : nullptr;
        target_fused_attn_to_mlp_to_next(
            x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
            lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, next_in,
            x_res, next_out, m_tmp, T,
            gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);

        CUDA_CHECK(cudaMemcpyAsync(h_row.data(), x_res + (size_t)(T - 1) * kHidden,
                                   kHidden * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        float* dst = out_layers_f32.data() + (size_t)l * kHidden;
        for (int d = 0; d < kHidden; ++d) {
            uint32_t u = static_cast<uint32_t>(h_row[d]) << 16;
            std::memcpy(&dst[d], &u, sizeof(float));
        }
    }
    reset_prefix_cache();
}

void MuseEngine::forward_target_body(int T, int pos_start, const int* d_pos,
                                     bool capture_aux, int logits_tail, bool run_argmax,
                                     const int32_t* d_tree_depths,
                                     const uint64_t* d_tree_masks,
                                     int aux_row_off,
                                     bool need_logits,
                                     cudaEvent_t ev_after_tap,
                                     float eff_abl_alpha,
                                     const float* d_abl_alpha,
                                     const VisPatchSlice* vis_slices,
                                     int n_vis_slices) {
    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    // 1) Fused Single-Launch Embedding + weightless embed_norm + Layer-0 input_ln!
    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, /*apply_rms_norm=*/true, stream_,
                       weights_.layers[0].input_ln, x_nrm);
    if (vis_slices && n_vis_slices > 0) {
        for (int si = 0; si < n_vis_slices; ++si) {
            const auto& vs = vis_slices[si];
            if (vs.count <= 0 || !vs.d_emb) continue;
            __nv_bfloat16* dst_res = x_res + (size_t)vs.dst_tok_off * kHidden;
            __nv_bfloat16* dst_nrm = x_nrm + (size_t)vs.dst_tok_off * kHidden;
            CUDA_CHECK(cudaMemcpyAsync(dst_res, vs.d_emb, (size_t)vs.count * kHidden * 2,
                                       cudaMemcpyDeviceToDevice, stream_));
            rmsnorm_bf16(dst_res, weights_.layers[0].input_ln, dst_nrm,
                         vs.count, kHidden, kRmsEps, stream_);
        }
    }

    const size_t swa_layer_stride  = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    const size_t full_layer_stride = (size_t)max_ctx_    * kKVHeads * kHeadDim;
    const int aux_rows = std::max(0, T - aux_row_off);
    const dim3 aux_gr(((kHidden >> 3) + 255) / 256, std::max(1, aux_rows));

    for (int l = 0; l < kLayers; ++l) {
        if (capture_aux && aux_rows > 0 && df_tap_shift_ == -1) {
            for (int ti = 0; ti < kDfNumTaps; ++ti) {
                if (l == kDfTapLayers[ti]) {
                    k_scatter_aux_tap<<<aux_gr, 256, 0, stream_>>>(x_res, aux_concat_.as<__nv_bfloat16>(), aux_rows, ti, aux_row_off);
                }
            }
        }

        const auto& lw = weights_.layers[l];
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        const bool is_full = is_full_layer(l);
        __nv_bfloat16* kc = is_full
            ? (full_k_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride)
            : (swa_k_.as<__nv_bfloat16>()  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
        __nv_bfloat16* vc = is_full
            ? (full_v_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride)
            : (swa_v_.as<__nv_bfloat16>()  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
        const int cap = is_full ? max_ctx_ : kSwaRingCap;

        target_qk_norm_rope_store_fused(qkvg, q_buf, kc, vc, T, pos_start, cap, is_full, stream_, d_pos, d_tree_depths);
        target_gqa_attention(q_buf, kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                             T, pos_start, cap, is_full, stream_, d_pos, d_tree_depths, d_tree_masks, qkvg);
        nvfp4_linear(lw.o_proj, a_out, x_nrm, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        if (w4a4_mlp_) {
            const __nv_bfloat16* next_in = (l + 1 < kLayers) ? weights_.layers[l + 1].input_ln : nullptr;
            __nv_bfloat16* next_out      = (l + 1 < kLayers) ? x_nrm : nullptr;
            int tap_idx = -1;
            if (capture_aux && aux_rows > 0 && df_tap_shift_ == 0) {
                for (int ti = 0; ti < kDfNumTaps; ++ti) {
                    if (l == kDfTapLayers[ti]) { tap_idx = ti; break; }
                }
            }
            const bool abl_active = has_subspace() && (d_abl_alpha != nullptr || eff_abl_alpha != 0.0f);
            const bool ou_active  = abl_active && ablate_is_ou_;
            const bool res_active = abl_active && !ablate_is_ou_ && l >= ablate_layer_beg_ && l <= ablate_layer_end_;
            const float* v_attn_l = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 0) * kHidden) : nullptr;
            const float  s_attn_l = ou_active ? h_ablate_ou_s_[l * 2 + 0] : 0.0f;
            const float* v_mlp_l  = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 1) * kHidden) : nullptr;
            const float  s_mlp_l  = ou_active ? h_ablate_ou_s_[l * 2 + 1] : 0.0f;
            target_fused_attn_to_mlp_to_next(
                x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
                lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, next_in,
                x_res, next_out, m_tmp, T,
                gemm_scratch_.ptr, gemm_scratch_.bytes, stream_,
                (tap_idx >= 0) ? aux_concat_.as<__nv_bfloat16>() : nullptr,
                tap_idx, aux_row_off,
                res_active ? d_ablate_u_.as<float>() : nullptr,
                res_active ? ablate_rank_ : 0,
                eff_abl_alpha,
                abl_active ? d_abl_alpha : nullptr,
                v_attn_l, s_attn_l, v_mlp_l, s_mlp_l, m_mid);
        } else {
            post_norm_add_pre_norm(x_nrm, lw.post_attn_ln, x_res, lw.pre_ffn_ln, x_nrm,
                                   T, kHidden, kPostNormEps, kRmsEps, stream_);
            nvfp4_silu_gate_up_fused(lw.mlp_gu, x_nrm, m_mid, m_tmp, T,
                                     gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            nvfp4_linear(lw.mlp_down, m_mid, x_nrm, T,
                         gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            if (l + 1 < kLayers) {
                post_norm_add_pre_norm(x_nrm, lw.post_ffn_ln, x_res, weights_.layers[l + 1].input_ln, x_nrm,
                                       T, kHidden, kPostNormEps, kRmsEps, stream_);
            } else {
                post_norm_residual_add(x_nrm, lw.post_ffn_ln, x_res, T, kHidden, kPostNormEps, stream_);
            }
            if (capture_aux && aux_rows > 0 && df_tap_shift_ == 0) {
                for (int ti = 0; ti < kDfNumTaps; ++ti) {
                    if (l == kDfTapLayers[ti]) {
                        k_scatter_aux_tap<<<aux_gr, 256, 0, stream_>>>(x_res, aux_concat_.as<__nv_bfloat16>(), aux_rows, ti, aux_row_off);
                    }
                }
            }
        }
        // Fire ev_after_tap IMMEDIATELY after the last DFlash-2 tap layer (Layer 49!),
        // giving async df_stream_ a full 13.5ms (1K) / 52ms (4K) overlap window across Layer 50, Layer 51, and lm_head!
        if (ev_after_tap && l == kDfTapLayers[kDfNumTaps - 1]) {
            CUDA_CHECK(cudaEventRecord(ev_after_tap, stream_));
        }
    }

    if (logits_tail > 0) {
        const int off = T - logits_tail;
        rmsnorm_bf16(x_res + (size_t)off * kHidden, weights_.final_norm, x_nrm,
                     logits_tail, kHidden, kRmsEps, stream_);
        if (run_argmax && !need_logits && logits_tail <= 48) {
            nvfp4_lm_head_greedy_argmax(weights_.lm_head, x_nrm, d_argmax_ids_.as<int32_t>(),
                                        logits_tail, gemm_scratch_.ptr, stream_);
        } else {
            nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(),
                              logits_tail, gemm_scratch_.ptr, /*apply_transform=*/true, stream_);
            if (run_argmax) {
                argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), logits_tail, kVocab, stream_);
            }
        }
    }
}

void MuseEngine::forward_target(const int32_t* host_ids, int T, int pos_start,
                                bool capture_aux, int logits_tail, int aux_row_off,
                                bool greedy_only, cudaEvent_t ev_after_tap,
                                float eff_abl_alpha,
                                const VisPatchSlice* vis_slices,
                                int n_vis_slices) {
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();
    const bool is_m1  = (T == 1  && !capture_aux && logits_tail == 1 && !ev_after_tap && !vis_slices && n_vis_slices == 0);
    const bool is_m16 = (T == 16 &&  capture_aux && logits_tail == 16 && !ev_after_tap);
    if (use_graphs_ && (is_m1 || is_m16)) {
        cudaGraphExec_t& exec = is_m1
            ? (greedy_only ? graph_m1_greedy_  : graph_m1_)
            : (greedy_only ? graph_m16_greedy_ : graph_m16_);
        std::memcpy(h_ids_pin_, host_ids, (size_t)T * sizeof(int32_t));
        h_step_args_->pos       = pos_start;
        h_step_args_->abl_alpha = abl_a;
        CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        if (!exec) {
            const int*   d_pos = &d_step_args_.as<StepArgs>()->pos;
            const float* d_abl = &d_step_args_.as<StepArgs>()->abl_alpha;
            forward_target_body(T, pos_start, d_pos, capture_aux, logits_tail,
                                /*run_argmax=*/true, nullptr, nullptr, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_target_body(T, 0, d_pos, capture_aux, logits_tail,
                                /*run_argmax=*/true, nullptr, nullptr, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return;
        }
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, host_ids, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    forward_target_body(T, pos_start, nullptr, capture_aux, logits_tail,
                        /*run_argmax=*/greedy_only, nullptr, nullptr, aux_row_off, /*need_logits=*/!greedy_only,
                        ev_after_tap, abl_a, nullptr, vis_slices, n_vis_slices);
}

void MuseEngine::forward_target_tree(const MuseTreePlan& plan, int active_n, int pos_start,
                                     bool greedy_only, float eff_abl_alpha) {
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();
    active_n = std::max(1, std::min(active_n, kMaxTreeNodes));
    const int valid_n = std::min(plan.n_nodes, active_n);
    h_tree_args_->pos       = pos_start;
    h_tree_args_->abl_alpha = abl_a;
    for (int i = 0; i < valid_n; ++i) {
        h_ids_pin_[i]             = plan.tok[i];
        h_tree_args_->depth[i]    = plan.depth[i];
        h_tree_args_->anc_mask[i] = plan.anc_mask[i];
    }
    for (int i = valid_n; i < active_n; ++i) {
        h_ids_pin_[i]             = plan.tok[0];
        h_tree_args_->depth[i]    = 0;
        h_tree_args_->anc_mask[i] = 1ULL;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)active_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tree_args_.ptr, h_tree_args_, sizeof(TreeArgs), cudaMemcpyHostToDevice, stream_));

    auto* d_ta = d_tree_args_.as<TreeArgs>();
    const int*      d_pos    = &d_ta->pos;
    const float*    d_abl    = &d_ta->abl_alpha;
    const int32_t*  d_depths = d_ta->depth;
    const uint64_t* d_masks  = d_ta->anc_mask;

    if (use_graphs_ && (active_n == 16 || active_n == 32 || active_n == 48)) {
        cudaGraphExec_t& exec = (active_n == 16) ? (greedy_only ? graph_tree16_greedy_ : graph_tree16_)
                              : (active_n == 32) ? (greedy_only ? graph_tree32_greedy_ : graph_tree32_)
                                                 : (greedy_only ? graph_tree48_greedy_ : graph_tree48_);
        if (!exec) {
            forward_target_body(active_n, pos_start, d_pos, /*capture_aux=*/true, active_n,
                                /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_target_body(active_n, 0, d_pos, /*capture_aux=*/true, active_n,
                                /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return;
        }
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        return;
    }
    forward_target_body(active_n, pos_start, d_pos, /*capture_aux=*/true, active_n,
                        /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                        nullptr, abl_a, d_abl);
}

void MuseEngine::df_ingest_ctx(int n_tok, int pos_start, cudaStream_t st) {
    if (!weights_.df.loaded || n_tok <= 0) return;
    if (!st) st = stream_;
    const bool alt_ws = (st != stream_);
    auto* ctx_p = df_ctx_proj_.as<__nv_bfloat16>();

    nvfp4_linear(weights_.df.fc, aux_concat_.as<__nv_bfloat16>(), ctx_p, n_tok,
                 gemm_scratch_.ptr, gemm_scratch_.bytes, false, st, /*allow_pad128=*/true, alt_ws);
    rmsnorm_bf16(ctx_p, weights_.df.hidden_norm, ctx_p, n_tok, kHidden, kDfRmsEps, st);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    auto* kv_fused = df_kv_tmp_.as<__nv_bfloat16>(); // dedicated [kDfWindow, 2048] -> 100% isolated from Layer 50/51!
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];
        nvfp4_linear(dl.kv_proj, ctx_p, kv_fused, n_tok, gemm_scratch_.ptr, gemm_scratch_.bytes, false, st, /*allow_pad128=*/true, alt_ws);
        df_ctx_kv_store_fused(kv_fused, dl.k_norm,
                              df_k_.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              df_v_.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              n_tok, pos_start, st);
    }
}

void MuseEngine::df_propose_body(int32_t anchor_token, int pos_anchor,
                                 bool greedy, float temperature,
                                 const StepArgs* d_args,
                                 bool pairwise_tree) {
    const int*     d_pos    = d_args ? &d_args->pos    : nullptr;
    const int32_t* d_anchor = d_args ? &d_args->anchor : nullptr;
    const int32_t* d_greedy = d_args ? &d_args->greedy : nullptr;
    const float*   d_temp   = d_args ? &d_args->temp   : nullptr;

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
    auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* k_buf = k_buf_.as<__nv_bfloat16>();
    auto* v_buf = v_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();

    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, kDfBlock, df_embed_norm_, stream_);
    rmsnorm_bf16(x_res, weights_.df.layers[0].input_ln, x_nrm, kDfBlock, kHidden, kDfRmsEps, stream_);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    auto* qkv_fused = qkvg_buf_.as<__nv_bfloat16>(); // [16, 8704] >= [16, 6144]
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];

        bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.attn_conv.base_kernel, c_tmp, 0, kDfBlock, stream_);

        nvfp4_linear(dl.qkv_proj, c_tmp, qkv_fused, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_qkv_qk_norm_rope_fused(qkv_fused, q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm, pos_anchor, stream_, d_pos);
        df_bidir_sliding_attn(q_buf, k_buf, v_buf,
                              df_k_.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              df_v_.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              a_out, split_o_.as<float>(), split_ml_.as<float>(),
                              pos_anchor, kDfBlock, stream_, d_pos);

        nvfp4_linear(dl.o_proj, a_out, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.attn_conv.base_kernel, x_res, dl.post_attn_ln, x_nrm, kDfBlock, stream_);

        bf16_linear(dl.mlp_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.mlp_conv.base_kernel, c_tmp, 0, kDfBlock, stream_);

        nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, nullptr, kDfBlock,
                           gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        nvfp4_linear(dl.mlp_down, m_mid, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);

        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? weights_.df.layers[l + 1].input_ln : weights_.df.norm;
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.mlp_conv.base_kernel, x_res, next_nw, x_nrm, kDfBlock, stream_);
    }

    const __nv_bfloat16* draft_h = x_nrm + kHidden; // [15, 6656]
    nvfp4_lm_head_f32(weights_.lm_head, draft_h, d_logits_.as<float>(), kDfDrafts,
                      gemm_scratch_.ptr, df_unary_transform_, stream_);
    topk16_rows_f32(d_logits_.as<float>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                    d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), kDfDrafts, kVocab, stream_);
    bf16_linear(weights_.df.sel_hidden_proj, draft_h, df_sel_h_.as<__nv_bfloat16>(),
                kDfDrafts, kDfSelRank, kHidden, stream_);
    if (pairwise_tree) {
        df_selector_pairwise_probs(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                                   df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                                   anchor_token, greedy, temperature,
                                   d_p0_.as<float>(), d_ptrans_.as<float>(), stream_,
                                   d_anchor, d_greedy, d_temp);
    } else {
        df_selector_walk(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                         df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                         anchor_token, greedy, temperature, d_uniforms_.as<float>(),
                         d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(), stream_,
                         d_anchor, d_greedy, d_temp);
    }
}

void MuseEngine::df_propose_pairwise(int32_t anchor_token, int pos_anchor,
                                     bool greedy, float temperature) {
    h_ids_pin_[0] = anchor_token;
    for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[j] = kDfMaskToken;
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, kDfBlock * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (use_graphs_) {
        h_step_args_->pos    = pos_anchor;
        h_step_args_->anchor = anchor_token;
        h_step_args_->greedy = greedy ? 1 : 0;
        h_step_args_->temp   = temperature;
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        const StepArgs* d_args = d_step_args_.as<StepArgs>();
        if (!graph_df_tree_) {
            df_propose_body(anchor_token, pos_anchor, greedy, temperature, d_args, /*pairwise_tree=*/true);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_body(0, 0, true, 0.0f, d_args, /*pairwise_tree=*/true);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&graph_df_tree_, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(graph_df_tree_, stream_));
        }
    } else {
        df_propose_body(anchor_token, pos_anchor, greedy, temperature, nullptr, /*pairwise_tree=*/true);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_cand_ids_pin_, d_cand_ids_.ptr, (size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_p0_pin_,       d_p0_.ptr,       (size_t)kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_ptrans_pin_,   d_ptrans_.ptr,   (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseEngine::df_propose(int32_t anchor_token, int pos_anchor,
                            bool greedy, float temperature,
                            const float uniforms[kDfDrafts],
                            int32_t out_drafts[kDfDrafts],
                            int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                            float out_q_rows[kDfDrafts * kDfSelTopK]) {
    h_ids_pin_[0] = anchor_token;
    for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[j] = kDfMaskToken;
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, kDfBlock * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (!greedy) {
        CUDA_CHECK(cudaMemcpyAsync(d_uniforms_.ptr, uniforms, kDfDrafts * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    if (use_graphs_) {
        h_step_args_->pos    = pos_anchor;
        h_step_args_->anchor = anchor_token;
        h_step_args_->greedy = greedy ? 1 : 0;
        h_step_args_->temp   = temperature;
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        const StepArgs* d_args = d_step_args_.as<StepArgs>();
        if (!graph_df_) {
            df_propose_body(anchor_token, pos_anchor, greedy, temperature, d_args);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_body(0, 0, true, 0.0f, d_args);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&graph_df_, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(graph_df_, stream_));
        }
    } else {
        df_propose_body(anchor_token, pos_anchor, greedy, temperature, nullptr);
    }

    CUDA_CHECK(cudaMemcpyAsync(out_drafts,   d_draft_out_.ptr, kDfDrafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (!greedy) {
        CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_cand_ids_.ptr,  kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out_q_rows,   d_q_rows_.ptr,    kDfDrafts * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseEngine::compute_probs(const float* logits, float temp, float top_p, int top_k,
                               std::vector<float>& probs) {
    probs.assign(kVocab, 0.0f);
    // Find top-K indices if top_k > 0 && top_k < kVocab (fast O(V) partial pass!)
    const int k = (top_k > 0 && top_k < kVocab) ? top_k : kVocab;
    std::vector<std::pair<float, int32_t>> top;
    if (k < kVocab) {
        top.reserve(k + 1);
        float kth = -FLT_MAX;
        for (int32_t i = 0; i < kVocab; ++i) {
            float v = logits[i];
            if ((int)top.size() < k) {
                top.push_back({v, i});
                if ((int)top.size() == k) {
                    std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    kth = top.back().first;
                }
            } else if (v > kth) {
                int pos = k - 1;
                while (pos > 0 && v > top[pos - 1].first) { top[pos] = top[pos - 1]; --pos; }
                top[pos] = {v, i};
                kth = top.back().first;
            }
        }
        if ((int)top.size() < k) {
            std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
        }
    } else {
        top.resize(kVocab);
        for (int32_t i = 0; i < kVocab; ++i) top[i] = {logits[i], i};
        std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
    }

    const float mx = top[0].first;
    const float inv_t = 1.0f / std::max(temp, 1e-5f);
    double sum = 0.0;
    for (auto& kv : top) {
        kv.first = std::exp((kv.first - mx) * inv_t);
        sum += kv.first;
    }
    double inv_sum = 1.0 / std::max(sum, 1e-30);
    double cum = 0.0;
    double kept_sum = 0.0;
    size_t kept_n = 0;
    for (size_t i = 0; i < top.size(); ++i) {
        double p = top[i].first * inv_sum;
        cum += p;
        kept_sum += p;
        kept_n = i + 1;
        if (top_p < 1.0f && cum >= (double)top_p) break;
    }
    double renorm = 1.0 / std::max(kept_sum, 1e-30);
    for (size_t i = 0; i < kept_n; ++i) {
        probs[static_cast<size_t>(top[i].second)] = static_cast<float>(top[i].first * inv_sum * renorm);
    }
}

int32_t MuseEngine::sample_one(const float* logits, float temp, float top_p, int top_k, uint64_t& rng) {
    if (temp <= 0.0f) {
        int32_t best_i = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < kVocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }
    compute_probs(logits, temp, top_p, top_k, h_probs_);
    float u = rand_u01(rng);
    double cdf = 0.0;
    int32_t last_nz = 0;
    for (int32_t i = 0; i < kVocab; ++i) {
        if (h_probs_[i] > 0.0f) {
            last_nz = i;
            cdf += h_probs_[i];
            if (u < cdf) return i;
        }
    }
    return last_nz;
}

std::vector<int32_t> MuseEngine::generate(const std::vector<int32_t>& prompt_ids,
                                          const GenParams& params,
                                          GenStats& stats,
                                          std::function<bool(int32_t)> on_token) {
    stats = GenStats{};
    stats.prompt_tokens = static_cast<int>(prompt_ids.size());
    std::vector<int32_t> out;
    if (prompt_ids.empty() || params.max_tokens <= 0) return out;

    const int plen = static_cast<int>(prompt_ids.size());
    if (plen + params.max_tokens + kDfBlock > max_ctx_) {
        stats.finish_reason = "length";
        return out;
    }

    auto is_stop = [&](int32_t id) {
        for (int32_t s : params.stop_tokens) if (id == s) return true;
        return false;
    };

    const bool use_df = params.use_dflash && weights_.df.loaded;
    const bool greedy = (params.temperature <= 0.0f);
    const float eff_abl = has_subspace()
        ? ((params.ablate_alpha >= 0.0f) ? params.ablate_alpha : ablate_alpha_)
        : 0.0f;
    if (std::fabs(eff_abl - cached_ablate_alpha_) > 1e-6f) {
        reset_prefix_cache();
        cached_ablate_alpha_ = eff_abl;
    }
    uint64_t rng = params.seed ? params.seed : 0x9E3779B97F4A7C15ULL;

    // 1) Prefill (keep prefix cache clean: recompute from 0 unless exact prefix match on full prompt < SWA window)
    // Because SWA rings wrap modulo 2048, we only reuse prefix when prompt extends cached_ids_ AND delta starts cleanly;
    // for rock-solid simplicity & zero stale SWA risk, check prefix reuse when cached_ids_ is exact prefix of prompt_ids[0..plen-2]:
    if (!params.images.empty() && !has_vision()) {
        fprintf(stderr, "[MuseEngine] ERROR: image inputs provided but vision weights are not loaded!\n");
        stats.finish_reason = "error";
        return out;
    }
    std::vector<std::tuple<int32_t, int32_t, uint64_t>> cur_img_spans;
    cur_img_spans.reserve(params.images.size());
    for (const auto& im : params.images) {
        cur_img_spans.emplace_back(im.token_offset, im.num_merged_tokens(), im.content_hash);
    }

    int prefix_hit = 0;
    if (!cached_ids_.empty()) {
        int lim = std::min(static_cast<int>(cached_ids_.size()), plen - 1);
        while (prefix_hit < lim && cached_ids_[prefix_hit] == prompt_ids[prefix_hit]) ++prefix_hit;
        // SWA ring only retains the last 2048 tokens of cached_ids_; if cached_ids_.size() > prefix_hit,
        // SWA ring positions were overwritten beyond prefix_hit! So reuse only when prefix_hit == cached_ids_.size().
        if (prefix_hit != static_cast<int>(cached_ids_.size())) prefix_hit = 0;
        if (use_df && !df_cached_valid_) prefix_hit = 0;
        // Image content-hash safety: two different images with identical resolution produce identical <|patch|> IDs.
        if (prefix_hit > 0) {
            if (cur_img_spans.size() < cached_images_.size() ||
                !std::equal(cached_images_.begin(), cached_images_.end(), cur_img_spans.begin())) {
                prefix_hit = 0;
            } else if (cur_img_spans.size() > cached_images_.size() &&
                       std::get<0>(cur_img_spans[cached_images_.size()]) < prefix_hit) {
                prefix_hit = 0;
            }
        }
    }
    if (prefix_hit == 0) df_cached_valid_ = use_df;
    else if (!use_df)    df_cached_valid_ = false;
    stats.cached_tokens = prefix_hit;

    struct VisTempAllocs {
        std::vector<__nv_bfloat16*> ptrs;
        cudaStream_t st = nullptr;
        ~VisTempAllocs() {
            bool any = false;
            for (void* p : ptrs) if (p) { any = true; break; }
            if (any) {
                cudaStreamSynchronize(st);
                for (__nv_bfloat16* p : ptrs) if (p) cudaFree(p);
            }
        }
    } vis_embs{std::vector<__nv_bfloat16*>(params.images.size(), nullptr), stream_};

    for (size_t i = 0; i < params.images.size(); ++i) {
        const auto& im = params.images[i];
        const int32_t m   = im.num_merged_tokens();
        const int32_t beg = im.token_offset;
        const int32_t end = beg + m;
        if (m <= 0 || beg < 0 || end > plen) {
            fprintf(stderr, "[MuseEngine] ERROR: invalid image span (%d..%d) for plen=%d\n", beg, end, plen);
            stats.finish_reason = "error";
            return out;
        }
        if (end > prefix_hit && beg < plen) {
            CUDA_CHECK(cudaMalloc(&vis_embs.ptrs[i], static_cast<size_t>(m) * kHidden * 2));
            if (!vision_enc_.encode_image(im, vis_embs.ptrs[i], stream_)) {
                stats.finish_reason = "error";
                return out;
            }
        }
    }

    auto t_pf0 = std::chrono::steady_clock::now();
    const int df_keep_from = std::max(0, plen - kDfWindow);
    const bool can_async_df = use_df && df_stream_ && weights_.df.fc.bf16_cache != nullptr &&
                              weights_.df.layers[0].kv_proj.bf16_cache != nullptr;
    bool df_async_pending = false;
    for (int off = prefix_hit; off < plen; off += prefill_chunk_) {
        const int n = std::min(prefill_chunk_, plen - off);
        const bool is_last = (off + n == plen);
        const bool need_df = use_df && (off + n > df_keep_from);
        const int aux_off  = need_df ? std::max(0, df_keep_from - off) : n;
        const bool overlap_df = is_last && need_df && can_async_df;
        std::vector<VisPatchSlice> chunk_vis;
        for (size_t i = 0; i < params.images.size(); ++i) {
            if (!vis_embs.ptrs[i]) continue;
            const int32_t beg = params.images[i].token_offset;
            const int32_t end = beg + params.images[i].num_merged_tokens();
            const int32_t ov0 = std::max(off, beg);
            const int32_t ov1 = std::min(off + n, end);
            if (ov1 > ov0) {
                chunk_vis.push_back({
                    vis_embs.ptrs[i] + static_cast<size_t>(ov0 - beg) * kHidden,
                    ov0 - off,
                    ov1 - ov0
                });
            }
        }
        forward_target(prompt_ids.data() + off, n, off, need_df, is_last ? 1 : 0, aux_off,
                       is_last && greedy, overlap_df ? ev_aux_ready_ : nullptr, eff_abl,
                       chunk_vis.empty() ? nullptr : chunk_vis.data(),
                       static_cast<int>(chunk_vis.size()));
        if (need_df) {
            if (overlap_df) {
                CUDA_CHECK(cudaStreamWaitEvent(df_stream_, ev_aux_ready_, 0));
                df_ingest_ctx(n - aux_off, off + aux_off, df_stream_);
                CUDA_CHECK(cudaEventRecord(ev_df_ready_, df_stream_));
                df_async_pending = true;
            } else {
                df_ingest_ctx(n - aux_off, off + aux_off, stream_);
            }
        }
    }
    int32_t cur_tok = 0;
    if (greedy) {
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = h_argmax_pin_[0];
    } else {
        CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = sample_one(h_logits_.data(), params.temperature, params.top_p, params.top_k, rng);
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    cached_ids_.assign(prompt_ids.begin(), prompt_ids.end());
    cached_images_ = std::move(cur_img_spans);
    auto join_async_df = [&]() {
        if (df_async_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_df_ready_, 0));
            df_async_pending = false;
        }
    };

    // First generated token from prefill last position
    int cur_pos = plen;
    out.push_back(cur_tok);
    stats.completion_tokens = 1;
    if (on_token && !on_token(cur_tok)) { join_async_df(); stats.finish_reason = "cancelled"; return out; }
    if (is_stop(cur_tok) || params.max_tokens == 1) {
        join_async_df();
        stats.finish_reason = is_stop(cur_tok) ? "stop" : "length";
        return out;
    }

    auto t_dec0 = std::chrono::steady_clock::now();
    // Note: if use_ddtree_ && tree_use_suffix_, suffix_idx_.init_from_prompt runs on CPU while df_stream_ finishes on GPU!
    if (!use_df) {
        join_async_df();
        // Bare M=1 decode loop
        while (stats.completion_tokens < params.max_tokens && cur_pos + 1 < max_ctx_) {
            forward_target(&cur_tok, 1, cur_pos, false, 1, 0, greedy, nullptr, eff_abl);
            cached_ids_.push_back(cur_tok);
            ++cur_pos;
            if (greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                cur_tok = h_argmax_pin_[0];
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                cur_tok = sample_one(h_logits_.data(), params.temperature, params.top_p, params.top_k, rng);
            }
            out.push_back(cur_tok);
            ++stats.completion_tokens;
            if (on_token && !on_token(cur_tok)) { stats.finish_reason = "cancelled"; break; }
            if (is_stop(cur_tok)) { stats.finish_reason = "stop"; break; }
        }
    } else if (use_ddtree_) {
        // Pairwise-DDTree + Online Suffix Automaton Speculative Decode Loop (100% lossless!)
        if (tree_use_suffix_) {
            suffix_idx_.init_from_prompt(prompt_ids.data(), plen);
            suffix_idx_.append(&cur_tok, 1);
            lookup_model_.reset();
        }
        MuseTreePlan df_plan, fused_plan;
        LookupTraceMeta trace;
        join_async_df();

        while (stats.completion_tokens < params.max_tokens && cur_pos + 16 < max_ctx_) {
            df_propose_pairwise(cur_tok, cur_pos, greedy, params.temperature);

            const int ctx_rem = max_ctx_ - cur_pos - 2;
            const int step_max_n = std::min(tree_max_n_, std::min(kMaxTreeNodes, ctx_rem));
            if (step_max_n < 16) break;

            build_pairwise_ddtree(cur_tok, h_cand_ids_pin_, h_p0_pin_, h_ptrans_pin_,
                                  step_max_n, std::min(kTreeDfDrafts, ctx_rem), df_plan);

            const MuseTreePlan* plan_ptr = &df_plan;
            trace = LookupTraceMeta{};
            if (tree_use_suffix_) {
                const int max_d = std::min(kMaxTreeDepth, std::min(step_max_n - 1, ctx_rem));
                fuse_suffix_into_muse_tree(df_plan, suffix_idx_, lookup_model_,
                                           step_max_n, max_d, fused_plan, trace);
                plan_ptr = &fused_plan;
            }

            int active_n = step_max_n;
            if (tree_dynamic_ && step_max_n >= 32) {
                active_n = pick_muse_tree_width(*plan_ptr, step_max_n,
                                                tree_cost16_ms_, tree_cost32_ms_, tree_cost48_ms_);
            } else if (step_max_n >= 48) {
                active_n = 48;
            } else if (step_max_n >= 32) {
                active_n = 32;
            } else {
                active_n = 16;
            }
            const int eval_n = std::min(plan_ptr->n_nodes, active_n);

            // ONE target tree forward verifies all active_n nodes and captures aux hidden states!
            forward_target_tree(*plan_ptr, active_n, cur_pos, greedy, eff_abl);

            // Lossless tree verification (100% Bit-Exact greedy / Exact Reordered-CDF stochastic!)
            TreeVerifyResult vr{};
            if (greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)eval_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                vr = verify_tree_greedy(*plan_ptr, eval_n, h_argmax_pin_);
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto fetch_probs = [&](int node_idx, std::vector<float>& probs) {
                    CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(),
                                               d_logits_.as<float>() + (size_t)node_idx * kVocab,
                                               (size_t)kVocab * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    compute_probs(h_logits_.data(), params.temperature, params.top_p, params.top_k, probs);
                };
                vr = verify_tree_stochastic(*plan_ptr, eval_n, kVocab, fetch_probs,
                                            [&]() { return rand_u01(rng); }, h_probs_);
            }

            // Update Empirical-Bayes Suffix Automaton model online
            if (tree_use_suffix_ && trace.active) {
                int chain_acc = 0;
                while (chain_acc < vr.n_accept && chain_acc < trace.chain_len &&
                       vr.accept_toks[chain_acc] == trace.chain[chain_acc]) {
                    ++chain_acc;
                }
                if (chain_acc == vr.n_accept && chain_acc < trace.chain_len &&
                    vr.bonus_tok == trace.chain[chain_acc]) {
                    ++chain_acc;
                }
                lookup_model_.observe(trace.match_len, trace.agree, trace.chain_len, chain_acc);
            }

            // Compact non-contiguous accepted tree branch into exact contiguous KV & aux slots (0.008 ms!)
            const int n_commit = vr.n_accept + 1; // anchor + vr.n_accept accepted drafts
            bool need_compact = false;
            for (int d = 0; d < n_commit; ++d) {
                if (vr.accept_nodes[d] != d) { need_compact = true; break; }
            }
            if (need_compact) {
                std::memcpy(h_accept_idx_pin_, vr.accept_nodes, (size_t)n_commit * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpyAsync(d_accept_idx_.ptr, h_accept_idx_pin_, (size_t)n_commit * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                compact_tree_kv_and_aux(swa_k_.as<__nv_bfloat16>(), swa_v_.as<__nv_bfloat16>(),
                                        full_k_.as<__nv_bfloat16>(), full_v_.as<__nv_bfloat16>(),
                                        aux_concat_.as<__nv_bfloat16>(), d_accept_idx_.as<int32_t>(),
                                        cur_pos, n_commit, max_ctx_, stream_);
            }
            df_ingest_ctx(n_commit, cur_pos);
            cached_ids_.push_back(cur_tok);
            for (int i = 0; i < vr.n_accept; ++i) cached_ids_.push_back(vr.accept_toks[i]);
            cur_pos += n_commit;
            ++stats.spec_steps;
            stats.spec_accepted += n_commit;

            bool stopped = false;
            for (int i = 0; i < vr.n_accept; ++i) {
                if (stats.completion_tokens >= params.max_tokens) { stopped = true; stats.finish_reason = "length"; break; }
                int32_t tok = vr.accept_toks[i];
                out.push_back(tok);
                ++stats.completion_tokens;
                if (on_token && !on_token(tok)) { stopped = true; stats.finish_reason = "cancelled"; break; }
                if (is_stop(tok)) { stopped = true; stats.finish_reason = "stop"; break; }
            }
            if (stopped) break;

            if (stats.completion_tokens >= params.max_tokens) { stats.finish_reason = "length"; break; }
            out.push_back(vr.bonus_tok);
            ++stats.completion_tokens;
            if (on_token && !on_token(vr.bonus_tok)) { stats.finish_reason = "cancelled"; break; }
            if (is_stop(vr.bonus_tok)) { stats.finish_reason = "stop"; break; }

            if (tree_use_suffix_) {
                if (vr.n_accept > 0) suffix_idx_.append(vr.accept_toks, vr.n_accept);
                suffix_idx_.append(&vr.bonus_tok, 1);
            }
            cur_tok = vr.bonus_tok;
        }
    } else {
        // Linear DFlash-2 Speculative Decode Loop (100% lossless!)
        int32_t drafts[kDfDrafts];
        int32_t cand_ids[kDfDrafts * kDfSelTopK];
        float   q_rows[kDfDrafts * kDfSelTopK];
        float   uniforms[kDfDrafts];
        int32_t verify_blk[kDfBlock];
        join_async_df();

        while (stats.completion_tokens < params.max_tokens && cur_pos + kDfBlock < max_ctx_) {
            for (int e = 0; e < kDfDrafts; ++e) uniforms[e] = rand_u01(rng);
            df_propose(cur_tok, cur_pos, greedy, params.temperature, uniforms, drafts, cand_ids, q_rows);

            verify_blk[0] = cur_tok;
            for (int e = 0; e < kDfDrafts; ++e) verify_blk[e + 1] = drafts[e];

            // ONE target forward verifies all 16 positions and captures aux hidden states!
            forward_target(verify_blk, kDfBlock, cur_pos, /*capture_aux=*/true, kDfBlock, 0, false, nullptr, eff_abl);

            // Lossless verification
            int n_acc = 0;
            int32_t bonus_tok = 0;
            if (greedy) {
                int32_t argm[kDfBlock];
                if (!use_graphs_) argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), kDfBlock, kVocab, stream_);
                CUDA_CHECK(cudaMemcpyAsync(argm, d_argmax_ids_.ptr, sizeof(argm), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int e = 0; e < kDfDrafts; ++e) {
                    if (argm[e] == drafts[e]) {
                        ++n_acc;
                    } else {
                        bonus_tok = argm[e];
                        goto verify_done;
                    }
                }
                bonus_tok = argm[kDfDrafts];
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr,
                                           (size_t)kDfBlock * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int e = 0; e < kDfDrafts; ++e) {
                    const float* row = h_logits_.data() + (size_t)e * kVocab;
                    compute_probs(row, params.temperature, params.top_p, params.top_k, h_probs_);
                    int32_t dtok = drafts[e];
                    float pv = h_probs_[static_cast<size_t>(dtok)];
                    float qv = 0.0f;
                    for (int c = 0; c < kDfSelTopK; ++c) {
                        if (cand_ids[e * kDfSelTopK + c] == dtok) { qv = q_rows[e * kDfSelTopK + c]; break; }
                    }
                    float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rng) < acc_p) {
                        ++n_acc;
                    } else {
                        // Sample from residual max(0, p - q)
                        for (int c = 0; c < kDfSelTopK; ++c) {
                            int32_t cid = cand_ids[e * kDfSelTopK + c];
                            if (cid >= 0 && cid < kVocab) {
                                h_probs_[static_cast<size_t>(cid)] = std::max(0.0f, h_probs_[static_cast<size_t>(cid)] - q_rows[e * kDfSelTopK + c]);
                            }
                        }
                        double rsum = 0.0;
                        for (int32_t v = 0; v < kVocab; ++v) rsum += h_probs_[v];
                        if (rsum > 1e-12) {
                            double u = rand_u01(rng) * rsum, cdf = 0.0;
                            int32_t pick = 0;
                            for (int32_t v = 0; v < kVocab; ++v) {
                                if (h_probs_[v] > 0.0f) { pick = v; cdf += h_probs_[v]; if (u < cdf) break; }
                            }
                            bonus_tok = pick;
                        } else {
                            bonus_tok = sample_one(row, params.temperature, params.top_p, params.top_k, rng);
                        }
                        goto verify_done;
                    }
                }
                bonus_tok = sample_one(h_logits_.data() + (size_t)kDfDrafts * kVocab,
                                       params.temperature, params.top_p, params.top_k, rng);
            }

        verify_done:
            const int n_commit = n_acc + 1; // anchor + n_acc accepted drafts are now committed in target KV!
            df_ingest_ctx(n_commit, cur_pos);
            for (int i = 0; i < n_commit; ++i) cached_ids_.push_back(verify_blk[i]);
            cur_pos += n_commit;
            ++stats.spec_steps;
            stats.spec_accepted += n_commit;

            // Emit accepted drafts + bonus token
            bool stopped = false;
            for (int i = 0; i < n_acc; ++i) {
                if (stats.completion_tokens >= params.max_tokens) { stopped = true; stats.finish_reason = "length"; break; }
                int32_t tok = drafts[i];
                out.push_back(tok);
                ++stats.completion_tokens;
                if (on_token && !on_token(tok)) { stopped = true; stats.finish_reason = "cancelled"; break; }
                if (is_stop(tok)) { stopped = true; stats.finish_reason = "stop"; break; }
            }
            if (stopped) break;

            if (stats.completion_tokens >= params.max_tokens) { stats.finish_reason = "length"; break; }
            out.push_back(bonus_tok);
            ++stats.completion_tokens;
            if (on_token && !on_token(bonus_tok)) { stats.finish_reason = "cancelled"; break; }
            if (is_stop(bonus_tok)) { stats.finish_reason = "stop"; break; }
            cur_tok = bonus_tok;
        }
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    if (stats.completion_tokens >= params.max_tokens && stats.finish_reason == "stop" && !is_stop(out.back())) {
        stats.finish_reason = "length";
    }
    return out;
}

void MuseEngine::profile_breakdown() {
    lt_set_tuning_phase(true);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto time_ms = [&](auto fn, int iters = 5) -> float {
        fn();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaEventRecord(e0, stream_));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1, stream_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / iters;
    };

    const auto& lw = weights_.layers[0];
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    printf("=== Full Per-Op X-Ray & Numerical Audit on Thor .124 ===\n");
    // 0) Numerical accuracy audit of k_target_gqa16_prefill_tc vs FP32 reference!
    {
        std::vector<int32_t> tmp_ids(512);
        for (int i = 0; i < 512; ++i) tmp_ids[i] = 100 + (i * 37) % 10000;
        CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, tmp_ids.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res_.as<__nv_bfloat16>(), 512, true, stream_);
        rmsnorm_bf16(x_res_.as<__nv_bfloat16>(), lw.input_ln, x_nrm, 512, kHidden, kRmsEps, stream_);
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, 512, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        for (int test_full : {0, 1}) {
            __nv_bfloat16* kc = test_full ? full_k_.as<__nv_bfloat16>() : swa_k_.as<__nv_bfloat16>();
            __nv_bfloat16* vc = test_full ? full_v_.as<__nv_bfloat16>() : swa_v_.as<__nv_bfloat16>();
            int cap = test_full ? max_ctx_ : kSwaRingCap;
            target_qk_norm_rope_store_fused(qkvg, q_buf_.as<__nv_bfloat16>(), kc, vc, 512, 0, cap, test_full != 0, stream_);
            target_gqa_attention(q_buf_.as<__nv_bfloat16>(), kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                 512, 0, cap, test_full != 0, stream_);
            target_gqa_attention_ref(q_buf_.as<__nv_bfloat16>(), kc, vc, m_tmp, 512, 0, cap, test_full != 0, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::vector<uint16_t> h_tc(512 * kQDim), h_ref(512 * kQDim);
            CUDA_CHECK(cudaMemcpy(h_tc.data(), a_out, h_tc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ref.data(), m_tmp, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < h_tc.size(); ++i) {
                uint32_t ua = (uint32_t)h_tc[i] << 16, ub = (uint32_t)h_ref[i] << 16;
                float fa, fb;
                std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                double d = (double)fa - (double)fb;
                sq_err += d * d; sq_ref += (double)fb * (double)fb;
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            printf("[AUDIT prefill_tc is_full=%d T=512] max_abs=%.6f rel_l2=%.6f\n",
                   test_full, max_abs, std::sqrt(sq_err / std::max(sq_ref, 1e-12)));
        }
        // Audit tc_split<7> (T=16 vs FP32 ref AND T=1 == T=16 bit-exactness!)
        for (int test_full : {0, 1}) {
            __nv_bfloat16* kc = test_full ? full_k_.as<__nv_bfloat16>() : swa_k_.as<__nv_bfloat16>();
            __nv_bfloat16* vc = test_full ? full_v_.as<__nv_bfloat16>() : swa_v_.as<__nv_bfloat16>();
            int cap = test_full ? max_ctx_ : kSwaRingCap;
            target_gqa_attention(q_buf_.as<__nv_bfloat16>(), kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                 16, 480, cap, test_full != 0, stream_);
            target_gqa_attention_ref(q_buf_.as<__nv_bfloat16>(), kc, vc, m_tmp, 16, 480, cap, test_full != 0, stream_);
            target_gqa_attention(q_buf_.as<__nv_bfloat16>() + (size_t)7 * kQDim, kc, vc, m_mid,
                                 split_o_.as<float>(), split_ml_.as<float>(), 1, 487, cap, test_full != 0, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::vector<uint16_t> h_tc(16 * kQDim), h_ref(16 * kQDim), h_m1(kQDim);
            CUDA_CHECK(cudaMemcpy(h_tc.data(), a_out, h_tc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ref.data(), m_tmp, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_m1.data(), m_mid, h_m1.size() * 2, cudaMemcpyDeviceToHost));
            double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < h_tc.size(); ++i) {
                uint32_t ua = (uint32_t)h_tc[i] << 16, ub = (uint32_t)h_ref[i] << 16;
                float fa, fb; std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                double d = (double)fa - (double)fb;
                sq_err += d * d; sq_ref += (double)fb * (double)fb;
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            int bit_diffs = 0;
            for (int i = 0; i < kQDim; ++i) if (h_tc[7 * kQDim + i] != h_m1[i]) ++bit_diffs;
            printf("[AUDIT tc_split7 is_full=%d T=16] max_abs=%.6f rel_l2=%.6f m1_vs_m16_diffs=%d\n",
                   test_full, max_abs, std::sqrt(sq_err / std::max(sq_ref, 1e-12)), bit_diffs);
        }
    }

    // 1) Target M=1, M=16, M=32, M=512, M=2048, M=4096 complete op breakdown
    for (int M : {1, 16, 32, 512, 2048, 4096}) {
        float t_qkvg = time_ms([&]{ nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_qkr  = time_ms([&]{ target_qk_norm_rope_store_fused(qkvg, q_buf_.as<__nv_bfloat16>(), swa_k_.as<__nv_bfloat16>(), swa_v_.as<__nv_bfloat16>(), M, 2048, kSwaRingCap, false, stream_); }, 5);
        const uint64_t* dummy_mask = (M == 32) ? d_tree_args_.as<TreeArgs>()->anc_mask : nullptr;
        const int32_t*  dummy_dep  = (M == 32) ? d_tree_args_.as<TreeArgs>()->depth    : nullptr;
        if (M == 32) {
            h_tree_args_->pos = 2048;
            for (int i = 0; i < 32; ++i) { h_tree_args_->depth[i] = i % 16; h_tree_args_->anc_mask[i] = (1ULL << (i + 1)) - 1ULL; }
            CUDA_CHECK(cudaMemcpy(d_tree_args_.ptr, h_tree_args_, sizeof(TreeArgs), cudaMemcpyHostToDevice));
        }
        float t_aswa = time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), swa_k_.as<__nv_bfloat16>(), swa_v_.as<__nv_bfloat16>(), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 2048, kSwaRingCap, false, stream_, nullptr, dummy_dep, dummy_mask); }, 5);
        float t_af4k = time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), full_k_.as<__nv_bfloat16>(), full_v_.as<__nv_bfloat16>(), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 4096, max_ctx_, true, stream_, nullptr, dummy_dep, dummy_mask); }, 5);
        float t_af16 = time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), full_k_.as<__nv_bfloat16>(), full_v_.as<__nv_bfloat16>(), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 16384, max_ctx_, true, stream_, nullptr, dummy_dep, dummy_mask); }, 5);
        float t_sg   = time_ms([&]{ sigmoid_gate_mul_fused_inplace(a_out, qkvg, M, stream_); }, 5);
        float t_o    = time_ms([&]{ nvfp4_linear(lw.o_proj, a_out, x_nrm, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_mlp_f = time_ms([&]{
            target_fused_attn_to_mlp_to_next(x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
                lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, weights_.layers[1].input_ln,
                x_res_.as<__nv_bfloat16>(), x_nrm, m_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);
        }, 5);
        float t_lm   = (M <= 48) ? time_ms([&]{ nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(), M, gemm_scratch_.ptr, true, stream_); }, 5) : 0.0f;
        float t_argm = (M <= 48) ? time_ms([&]{ argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), M, kVocab, stream_); }, 5) : 0.0f;
        float gemm52 = 52.0f * (t_qkvg + t_o + t_mlp_f);
        float misc52 = 52.0f * (t_qkr + t_sg) + 39.0f * t_aswa + 13.0f * t_af4k;
        printf("[Target M=%3d] qkvg=%.3f qkr=%.3f swa=%.3f f4k=%.3f f16k=%.3f sg=%.3f o=%.3f fused_mlp=%.3f | 52L_core=%.2f 52L_attn@4k=%.2f lm=%.2f argm=%.2f => sum=%.2fms\n",
               M, t_qkvg, t_qkr, t_aswa, t_af4k, t_af16, t_sg, t_o, t_mlp_f,
               gemm52, misc52, t_lm, t_argm, gemm52 + misc52 + t_lm + t_argm);
        if (M == 512) {
            for (int m_sub : {256, 384, 512}) {
                profile_mlp_subkernels(lw, weights_.layers[1].input_ln, x_nrm, x_res_.as<__nv_bfloat16>(), m_tmp, m_sub, gemm_scratch_.ptr, stream_);
            }
        }
    }
    lt_set_tuning_phase(false);
    // 2) Wall-clock full forward_target(1), linear(16), tree(16), tree(32), tree(48)
    {
        std::vector<int32_t> h16(16, 100);
        MuseTreePlan tp;
        tp.n_nodes = 48;
        for (int i = 0; i < 48; ++i) {
            tp.tok[i] = 100 + i;
            tp.parent[i] = (i == 0) ? -1 : ((i <= 15) ? (i - 1) : ((i - 16) / 2));
            tp.depth[i]  = (i == 0) ? 0  : (tp.depth[tp.parent[i]] + 1);
            tp.anc_mask[i] = (i == 0) ? 1ULL : (tp.anc_mask[tp.parent[i]] | (1ULL << i));
        }
        float tw1   = time_ms([&]{ forward_target(h16.data(), 1,  128, false, 1,  0, true); }, 5);
        float tw16  = time_ms([&]{ forward_target(h16.data(), 16, 128, true,  16, 0, true); }, 5);
        float twt16 = time_ms([&]{ forward_target_tree(tp, 16, 128, true); }, 5);
        float twt32 = time_ms([&]{ forward_target_tree(tp, 32, 128, true); }, 5);
        float twt48 = time_ms([&]{ forward_target_tree(tp, 48, 128, true); }, 5);
        printf("[Target E2E wall] M=1=%.2fms (%.2f tok/s), lin16=%.2fms, tree16=%.2fms, tree32=%.2fms, tree48=%.2fms\n",
               tw1, 1000.0f / tw1, tw16, twt16, twt32, twt48);
    }
    // 3) Full DFlash-2 per-op X-Ray!
    if (weights_.df.loaded) {
        const auto& dl = weights_.df.layers[0];
        auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
        auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
        auto* q_b   = q_buf_.as<__nv_bfloat16>();
        auto* k_b   = k_buf_.as<__nv_bfloat16>();
        auto* v_b   = v_buf_.as<__nv_bfloat16>();
        float t_kp   = time_ms([&]{ bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_); }, 5);
        float t_cv   = time_ms([&]{ df_grouped_conv(x_nrm, c_cof, dl.attn_conv.base_kernel, c_tmp, 0, kDfBlock, stream_); }, 5);
        float t_qkv  = time_ms([&]{ nvfp4_linear(dl.qkv_proj, c_tmp, qkvg, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_qkr  = time_ms([&]{ df_qkv_qk_norm_rope_fused(qkvg, q_b, k_b, v_b, dl.q_norm, dl.k_norm, 2048, stream_); }, 5);
        // Audit df_bidir_attn_tc vs scalar ref
        df_bidir_sliding_attn(q_b, k_b, v_b, df_k_.as<__nv_bfloat16>(), df_v_.as<__nv_bfloat16>(), a_out, split_o_.as<float>(), split_ml_.as<float>(), 512, kDfBlock, stream_);
        df_bidir_sliding_attn_ref(q_b, k_b, v_b, df_k_.as<__nv_bfloat16>(), df_v_.as<__nv_bfloat16>(), m_tmp, 512, kDfBlock, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        {
            std::vector<uint16_t> ha(kDfBlock * kDfQDim), hr(kDfBlock * kDfQDim);
            CUDA_CHECK(cudaMemcpy(ha.data(), a_out, ha.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hr.data(), m_tmp, hr.size() * 2, cudaMemcpyDeviceToHost));
            double se = 0, sr = 0, ma = 0;
            for (size_t i = 0; i < ha.size(); ++i) {
                uint32_t ua = (uint32_t)ha[i] << 16, ub = (uint32_t)hr[i] << 16;
                float fa, fb; std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                double d = (double)fa - (double)fb; se += d*d; sr += (double)fb*fb;
                if (std::fabs(d) > ma) ma = std::fabs(d);
            }
            printf("[AUDIT df_bidir_tc pos=512] max_abs=%.6f rel_l2=%.6f\n", ma, std::sqrt(se / std::max(sr, 1e-12)));
        }
        float t_a128 = time_ms([&]{ df_bidir_sliding_attn(q_b, k_b, v_b, df_k_.as<__nv_bfloat16>(), df_v_.as<__nv_bfloat16>(), a_out, split_o_.as<float>(), split_ml_.as<float>(), 128, kDfBlock, stream_); }, 5);
        float t_a2k  = time_ms([&]{ df_bidir_sliding_attn(q_b, k_b, v_b, df_k_.as<__nv_bfloat16>(), df_v_.as<__nv_bfloat16>(), a_out, split_o_.as<float>(), split_ml_.as<float>(), 2048, kDfBlock, stream_); }, 5);
        float t_o    = time_ms([&]{ nvfp4_linear(dl.o_proj, a_out, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_can  = time_ms([&]{ df_grouped_conv_add_norm(c_tmp, c_cof, dl.attn_conv.base_kernel, x_res_.as<__nv_bfloat16>(), dl.post_attn_ln, x_nrm, kDfBlock, stream_); }, 5);
        float t_mgu  = time_ms([&]{ nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, nullptr, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_mdn  = time_ms([&]{ nvfp4_linear(dl.mlp_down, m_mid, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_lm15 = time_ms([&]{ nvfp4_lm_head_f32(weights_.lm_head, x_nrm + kHidden, d_logits_.as<float>(), kDfDrafts, gemm_scratch_.ptr, df_unary_transform_, stream_); }, 5);
        float t_tk   = time_ms([&]{ topk16_rows_f32(d_logits_.as<float>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(), d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), kDfDrafts, kVocab, stream_); }, 5);
        float t_sh   = time_ms([&]{ bf16_linear(weights_.df.sel_hidden_proj, x_nrm + kHidden, df_sel_h_.as<__nv_bfloat16>(), kDfDrafts, kDfSelRank, kHidden, stream_); }, 5);
        float t_sw   = time_ms([&]{ df_selector_walk(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb, df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(), 100, true, 0.0f, d_uniforms_.as<float>(), d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(), stream_); }, 5);
        float t_pw   = time_ms([&]{ df_selector_pairwise_probs(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb, df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(), 100, true, 0.0f, d_p0_.as<float>(), d_ptrans_.as<float>(), stream_); }, 5);
        printf("[DFlash-2 1L] kproj=%.3f conv=%.3f qkv=%.3f qkr=%.3f a128=%.3f a2k=%.3f o=%.3f can=%.3f mgu=%.3f mdn=%.3f\n",
               t_kp, t_cv, t_qkv, t_qkr, t_a128, t_a2k, t_o, t_can, t_mgu, t_mdn);
        printf("[DFlash-2 head] lm15=%.3f topk16=%.3f sel_proj=%.3f sel_walk=%.3f sel_pairwise=%.3f\n", t_lm15, t_tk, t_sh, t_sw, t_pw);
        int32_t d[kDfDrafts], c[kDfDrafts * kDfSelTopK];
        float q[kDfDrafts * kDfSelTopK], u[kDfDrafts] = {};
        float t_df128 = time_ms([&]{ df_propose(100, 128,  true, 0.0f, u, d, c, q); }, 5);
        float t_df2k  = time_ms([&]{ df_propose(100, 2048, true, 0.0f, u, d, c, q); }, 5);
        float t_pw2k  = time_ms([&]{ df_propose_pairwise(100, 2048, true, 0.0f); }, 5);
        float t_in    = time_ms([&]{ df_ingest_ctx(5, 128); }, 5);
        printf("[DFlash-2 E2E] propose(@128)=%.2fms propose(@2048)=%.2fms pairwise(@2048)=%.2fms ingest(5)=%.2fms\n", t_df128, t_df2k, t_pw2k, t_in);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    lt_set_tuning_phase(false);
}

void MuseEngine::warmup() {
    lt_set_tuning_phase(true);
    {
        // Fast Layer-0 exact-128 cuBLASLt pre-autotuning (~2s total, covers ALL 52 Target + 5 DFlash-2 layers with 0 fallback!):
        const auto& lw0 = weights_.layers[0];
        auto* x_nrm = x_norm_.as<__nv_bfloat16>();
        auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
        auto* a_out = attn_out_.as<__nv_bfloat16>();
        auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();
        const int max_tune = std::min(kMaxChunk, std::max(128, max_ctx_ - 64));
        for (int m = 128; m <= max_tune; m += 128) {
            nvfp4_linear(lw0.qkvg_proj, x_nrm, qkvg, m, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
            nvfp4_linear(lw0.o_proj,    a_out, x_nrm, m, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
        }
        if (w4a4_mlp_) {
            for (int m : {128, 256, 384, 512, 1024, 2048, 4096}) {
                if (m <= max_tune) {
                    target_fused_attn_to_mlp_to_next(
                        x_nrm, lw0.post_attn_ln, lw0.pre_ffn_ln,
                        lw0.mlp_gu, lw0.mlp_down, lw0.post_ffn_ln, weights_.layers[1].input_ln,
                        x_res_.as<__nv_bfloat16>(), x_nrm, m_tmp, m,
                        gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);
                }
            }
        }
        if (weights_.df.loaded) {
            const int max_df = std::min(kDfWindow, max_tune);
            for (int m = 128; m <= max_df; m += 128) {
                nvfp4_linear(weights_.df.fc, aux_concat_.as<__nv_bfloat16>(), df_ctx_proj_.as<__nv_bfloat16>(), m,
                             gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
                nvfp4_linear(weights_.df.layers[0].kv_proj, df_ctx_proj_.as<__nv_bfloat16>(), qkvg, m,
                             gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    lt_set_tuning_phase(false);

    std::vector<int32_t> wchunk(512, 100);
    if (512 <= max_ctx_ - 64) {
        forward_target(wchunk.data(), 512, 0, weights_.df.loaded, 1, 0, true);
        if (weights_.df.loaded) df_ingest_ctx(512, 0);
    }
    forward_target(wchunk.data(), 1, 512, false, 1, 0, true);
    forward_target(wchunk.data(), 1, 512, false, 1, 0, false);

    if (weights_.df.loaded) {
        int32_t d[kDfDrafts], c[kDfDrafts * kDfSelTopK];
        float q[kDfDrafts * kDfSelTopK], u[kDfDrafts] = {};
        df_propose(100, 512, true, 0.0f, u, d, c, q);
        forward_target(wchunk.data(), 16, 512, true, 16, 0, true);

        df_propose_pairwise(100, 512, true, 0.0f);
        MuseTreePlan tp;
        tp.n_nodes = 48;
        for (int i = 0; i < 48; ++i) {
            tp.tok[i] = 100 + i;
            tp.parent[i] = (i == 0) ? -1 : ((i <= 15) ? (i - 1) : ((i - 16) / 2));
            tp.depth[i]  = (i == 0) ? 0  : (tp.depth[tp.parent[i]] + 1);
            tp.anc_mask[i] = (i == 0) ? 1ULL : (tp.anc_mask[tp.parent[i]] | (1ULL << i));
        }
        forward_target_tree(tp, 16, 512, true);
        forward_target_tree(tp, 32, 512, true);
        forward_target_tree(tp, 48, 512, true);
        forward_target_tree(tp, 16, 512, false);
        forward_target_tree(tp, 32, 512, false);
        forward_target_tree(tp, 48, 512, false);
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (!tree_cost_custom_) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            auto ms_of = [&](auto&& fn) -> float {
                fn();
                CUDA_CHECK(cudaEventRecord(e0, stream_));
                for (int it = 0; it < 3; ++it) fn();
                CUDA_CHECK(cudaEventRecord(e1, stream_));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                return ms / 3.0f;
            };
            float t_df  = ms_of([&]{ df_propose_pairwise(100, 512, true, 0.0f); });
            float t_t16 = ms_of([&]{ forward_target_tree(tp, 16, 512, true); });
            float t_t32 = ms_of([&]{ forward_target_tree(tp, 32, 128, true); });
            float t_t48 = ms_of([&]{ forward_target_tree(tp, 48, 128, true); });
            float t_in  = ms_of([&]{ df_ingest_ctx(4, 512); });
            tree_cost16_ms_ = t_df + t_t16 + t_in;
            tree_cost32_ms_ = t_df + t_t32 + t_in;
            tree_cost48_ms_ = t_df + t_t48 + t_in;
            fprintf(stderr, "[MuseEngine] Auto-calibrated DDTree round costs: B16=%.2fms (tree=%.2fms), B32=%.2fms (tree=%.2fms), B48=%.2fms (tree=%.2fms), df_pw=%.2fms\n",
                    tree_cost16_ms_, t_t16, tree_cost32_ms_, t_t32, tree_cost48_ms_, t_t48, t_df);
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    reset_prefix_cache();
}

} // namespace muse
