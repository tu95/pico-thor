#pragma once

#include "abliterate.hpp"
#include "common.cuh"
#include "muse_tree.hpp"
#include "vision.cuh"
#include "vision_prep.hpp"
#include "weights.cuh"

#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

namespace muse {

struct VisPatchSlice {
    const __nv_bfloat16* d_emb = nullptr;
    int dst_tok_off = 0;
    int count       = 0;
};

struct GenParams {
    int   max_tokens   = 256;
    float temperature  = 1.0f;
    float top_p        = 0.95f;
    int   top_k        = 64;
    uint64_t seed      = 42;
    bool  use_dflash   = true;
    float ablate_alpha = -1.0f; // < 0: engine default; == 0: force OFF; > 0: custom projection strength
    std::vector<int32_t> stop_tokens = {kTokEos, kTokEot};
    std::vector<MuseProcessedImage> images;
};

struct GenStats {
    int    prompt_tokens    = 0;
    int    cached_tokens    = 0;
    int    completion_tokens = 0;
    double prefill_ms       = 0.0;
    double decode_ms        = 0.0;
    int    spec_steps       = 0;
    int    spec_accepted    = 0; // total committed tokens across spec_steps
    std::string finish_reason = "stop";
};

class MuseEngine {
public:
    MuseEngine() = default;
    ~MuseEngine();
    MuseEngine(const MuseEngine&) = delete;
    MuseEngine& operator=(const MuseEngine&) = delete;

    bool init(const std::string& model_dir,
              const std::string& draft_dir,
              int max_context,
              std::string& err);

    // Run generation on prompt_ids; calls on_token(id) for each generated token (return false to cancel).
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  const GenParams& params,
                                  GenStats& stats,
                                  std::function<bool(int32_t)> on_token = nullptr);

    // Diagnostics / DFlash-2 ablation tuning knobs
    void set_dflash_options(int tap_shift, bool embed_norm, bool unary_transform) {
        df_tap_shift_       = tap_shift;
        df_embed_norm_      = embed_norm;
        df_unary_transform_ = unary_transform;
        invalidate_graphs();
    }
    void set_w4a4_mlp(bool en) { w4a4_mlp_ = en; invalidate_graphs(); }
    void set_tree_options(bool use_ddtree, int max_n, bool use_suffix, bool dynamic_width) {
        use_ddtree_      = use_ddtree;
        tree_max_n_      = std::max(16, std::min(max_n, kMaxTreeNodes));
        tree_use_suffix_ = use_suffix;
        tree_dynamic_    = dynamic_width;
    }
    bool has_vision() const { return weights_.vis.loaded && vision_enc_.is_ready(); }
    void reset_prefix_cache() {
        cached_ids_.clear();
        cached_images_.clear();
        df_cached_valid_ = false;
        suffix_idx_.reset();
    }
    void warmup();
    void profile_breakdown();

    // LoRA-free Zero-Weight-Edit Orthogonal Subspace / OpenUncensored Pre-PostNorm Projector
    bool  load_subspace_file(const std::string& path, float alpha_override, std::string& err);
    void  set_subspace_basis(const HostSubspaceBasis& basis, float alpha_override = -1.0f);
    void  set_openuncensored_edit(const HostOpenUncensoredEdit& edit, float alpha_override = -1.0f);
    void  set_subspace_alpha(float alpha) { ablate_alpha_ = alpha; reset_prefix_cache(); }
    bool  has_subspace()   const {
        return (ablate_is_ou_ && d_ablate_ou_v_.ptr != nullptr) ||
               (!ablate_is_ou_ && ablate_rank_ > 0 && d_ablate_u_.ptr != nullptr);
    }
    float subspace_alpha() const { return has_subspace() ? ablate_alpha_ : 0.0f; }
    int   subspace_rank()  const { return ablate_is_ou_ ? 1 : ablate_rank_; }
    const std::string& subspace_recipe() const { return ablate_recipe_; }
    void  collect_last_token_residuals(const std::vector<int32_t>& prompt_ids,
                                       std::vector<float>& out_layers_f32);

    int  max_context() const { return max_ctx_; }
    bool has_dflash()  const { return weights_.df.loaded; }
    bool has_ddtree()  const { return weights_.df.loaded && use_ddtree_; }
    bool has_suffix()  const { return weights_.df.loaded && use_ddtree_ && tree_use_suffix_; }
    int  tree_max_n()  const { return tree_max_n_; }
    bool tree_dynamic() const { return tree_dynamic_; }
    size_t weight_vram_bytes() const { return weights_.total_vram_bytes(); }
    size_t kv_vram_bytes() const { return kv_bytes_; }

private:
    struct StepArgs {
        int32_t pos;
        int32_t anchor;
        int32_t greedy;
        float   temp;
        float   abl_alpha;
        float   pad_f[3];
    };

    struct TreeArgs {
        int32_t  pos;
        float    abl_alpha;
        int32_t  depth[kMaxTreeNodes];
        uint64_t anc_mask[kMaxTreeNodes];
    };

    void invalidate_graphs();
    void forward_target_body(int T, int pos_start, const int* d_pos,
                             bool capture_aux, int logits_tail, bool run_argmax,
                             const int32_t* d_tree_depths = nullptr,
                             const uint64_t* d_tree_masks = nullptr,
                             int aux_row_off = 0,
                             bool need_logits = true,
                             cudaEvent_t ev_after_tap = nullptr,
                             float eff_abl_alpha = 0.0f,
                             const float* d_abl_alpha = nullptr,
                             const VisPatchSlice* vis_slices = nullptr,
                             int n_vis_slices = 0);
    void forward_target(const int32_t* host_ids, int T, int pos_start,
                        bool capture_aux, int logits_tail, int aux_row_off = 0,
                        bool greedy_only = false,
                        cudaEvent_t ev_after_tap = nullptr,
                        float eff_abl_alpha = -1.0f,
                        const VisPatchSlice* vis_slices = nullptr,
                        int n_vis_slices = 0);
    void forward_target_tree(const MuseTreePlan& plan, int active_n, int pos_start,
                             bool greedy_only = false,
                             float eff_abl_alpha = -1.0f);
    void df_propose_body(int32_t anchor_token, int pos_anchor,
                         bool greedy, float temperature,
                         const StepArgs* d_args,
                         bool pairwise_tree = false);
    void df_ingest_ctx(int n_tok, int pos_start, cudaStream_t st = nullptr);
    void df_propose(int32_t anchor_token, int pos_anchor,
                    bool greedy, float temperature,
                    const float uniforms[kDfDrafts],
                    int32_t out_drafts[kDfDrafts],
                    int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                    float out_q_rows[kDfDrafts * kDfSelTopK]);
    void df_propose_pairwise(int32_t anchor_token, int pos_anchor,
                             bool greedy, float temperature);

    // Host-side exact sampling / rejection verify over FP32 logits[kVocab]
    int32_t sample_one(const float* logits, float temp, float top_p, int top_k, uint64_t& rng_state);
    void    compute_probs(const float* logits, float temp, float top_p, int top_k,
                          std::vector<float>& probs);

    MuseWeights weights_;
    int max_ctx_ = 65536;
    size_t kv_bytes_ = 0;
    cudaStream_t stream_    = nullptr;
    cudaStream_t df_stream_ = nullptr;
    cudaEvent_t  ev_aux_ready_ = nullptr;
    cudaEvent_t  ev_df_ready_  = nullptr;

    // KV caches
    GpuBuf swa_k_, swa_v_;   // [kSwaLayers, kSwaRingCap, kKVHeads, kHeadDim] BF16
    GpuBuf full_k_, full_v_; // [kFullLayers, max_ctx_, kKVHeads, kHeadDim] BF16
    GpuBuf df_k_, df_v_;     // [kDfLayers, kDfRingCap, kDfKVHeads, kDfHeadDim] BF16

    // Workspace (kMaxChunk=4096 cuts 15.8 GiB weight streaming 8x vs 512 during prefill!)
    static constexpr int kMaxChunk = 4096;
    int prefill_chunk_ = kMaxChunk;
    GpuBuf d_ids_;           // [kMaxChunk] I32
    GpuBuf x_res_, x_norm_;  // [kMaxChunk, kHidden] BF16
    GpuBuf q_buf_, qkvg_buf_, attn_out_; // q_buf/attn_out: [kMaxChunk, kQDim], qkvg_buf: [kMaxChunk, kQkvgDim]
    GpuBuf k_buf_, v_buf_;   // [kMaxChunk, kDfKVDim] BF16
    GpuBuf mlp_mid_;         // [kMaxChunk, kInter] BF16
    GpuBuf mlp_gu_tmp_;      // [2 * kMaxChunk, kInter] BF16
    GpuBuf gemm_scratch_;    // 64 MiB
    GpuBuf split_o_, split_ml_;
    GpuBuf d_logits_;        // [kDfBlock, kVocab] FP32
    GpuBuf aux_concat_;      // [kDfWindow, kDfNumTaps * kHidden] BF16
    GpuBuf df_ctx_proj_;     // [kDfWindow, kHidden] BF16
    GpuBuf df_kv_tmp_;       // [kDfWindow, 2 * kDfKVDim] BF16 (isolated for async df_stream_!)
    GpuBuf d_ablate_u_;      // [2 * kHidden] FP32 unit orthonormal basis (< 54 KiB, L1/L2 resident!)
    GpuBuf d_ablate_ou_v_;   // [kLayers * 2 * kHidden] FP32 OpenUncensored o_proj/down_proj pre-postnorm V (2.64 MiB!)
    GpuBuf df_conv_coeff_;   // [kDfBlock, 2 * 2 * kDfConvNGroups] BF16
    GpuBuf df_conv_tmp_;     // [kDfBlock, kHidden] BF16
    GpuBuf df_sel_h_;        // [kDfDrafts, kDfSelRank] BF16
    GpuBuf d_cand_ids_, d_unary_vals_, d_topk_tmp_v_, d_topk_tmp_i_;
    GpuBuf d_draft_out_, d_q_rows_, d_uniforms_, d_argmax_ids_;
    GpuBuf d_p0_, d_ptrans_, d_tree_args_, d_accept_idx_;
    GpuBuf d_step_args_;     // 16B device StepArgs for zero-recapture CUDA Graphs!
    StepArgs* h_step_args_      = nullptr; // pinned host staging
    TreeArgs* h_tree_args_      = nullptr;
    int32_t*  h_ids_pin_        = nullptr; // pinned host [kMaxTreeNodes]
    int32_t*  h_cand_ids_pin_   = nullptr; // pinned host [15 * 16]
    float*    h_p0_pin_         = nullptr; // pinned host [16]
    float*    h_ptrans_pin_     = nullptr; // pinned host [14 * 16 * 16]
    int32_t*  h_accept_idx_pin_ = nullptr; // pinned host [kMaxTreeNodes]
    int32_t*  h_argmax_pin_     = nullptr; // pinned host [kMaxTreeNodes]

    // Persistent CUDA Graphs (Target M=1, Linear M=16, Tree B=16/32/48, DFlash-2 linear & pairwise)
    cudaGraphExec_t graph_m1_            = nullptr;
    cudaGraphExec_t graph_m1_greedy_     = nullptr;
    cudaGraphExec_t graph_m16_           = nullptr;
    cudaGraphExec_t graph_m16_greedy_    = nullptr;
    cudaGraphExec_t graph_tree16_        = nullptr;
    cudaGraphExec_t graph_tree16_greedy_ = nullptr;
    cudaGraphExec_t graph_tree32_        = nullptr;
    cudaGraphExec_t graph_tree32_greedy_ = nullptr;
    cudaGraphExec_t graph_tree48_        = nullptr;
    cudaGraphExec_t graph_tree48_greedy_ = nullptr;
    cudaGraphExec_t graph_df_            = nullptr;
    cudaGraphExec_t graph_df_tree_       = nullptr;
    bool use_graphs_ = true;

    // Host scratch & Suffix Automaton
    std::vector<float> h_logits_;
    std::vector<float> h_probs_;
    MuseVisionEncoder vision_enc_;
    std::vector<int32_t> cached_ids_;
    std::vector<std::tuple<int32_t, int32_t, uint64_t>> cached_images_;
    bool  df_cached_valid_     = false;
    float cached_ablate_alpha_ = 0.0f;
    SuffixLookupIndex     suffix_idx_;
    LookupAcceptanceModel lookup_model_;

    // LoRA-free Orthogonal Subspace / OpenUncensored Pre-PostNorm Projector state
    bool  ablate_is_ou_     = false;
    std::string ablate_recipe_ = "none";
    std::vector<float> h_ablate_ou_s_; // [kLayers * 2]
    int   ablate_rank_      = 0;
    int   ablate_layer_beg_ = 10;
    int   ablate_layer_end_ = 47;
    float ablate_alpha_     = 0.0f;

    // Runtime options
    bool  w4a4_mlp_           = true;
    int   df_tap_shift_       = 0;     // 0 = after layer {1,13,25,37,49} (SGLang default)
    bool  df_embed_norm_      = false; // false = raw target embed_tokens (SGLang default)
    bool  df_unary_transform_ = false; // false = raw lm_head logits (assistant config has no mult/softcap)
    bool  use_ddtree_         = true;  // Pairwise-DDTree + Suffix Automaton (100% zero-loss!)
    int   tree_max_n_         = 48;    // max verify tree nodes (16, 32, or 48 via MUSE_TREE_MAX_N)
    bool  tree_use_suffix_    = true;  // online Splash-SAM frequency-counted fusion
    bool  tree_dynamic_       = true;  // dynamic B in {16, 32, 48} expected-gain selector
    bool  tree_cost_custom_   = false;
    float tree_cost16_ms_     = 78.0f; // calibrated Thor .124 round cost at B=16
    float tree_cost32_ms_     = 86.0f; // calibrated Thor .124 round cost at B=32
    float tree_cost48_ms_     = 91.3f; // calibrated Thor .124 round cost at B=48
};

} // namespace muse
