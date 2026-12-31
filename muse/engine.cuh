#pragma once

#include "abliterate.hpp"
#include "common.cuh"
#include "disk_kv.hpp"
#include "muse_tree.hpp"
#include "vision.cuh"
#include "weights.cuh"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace muse {

struct GenParams {
    int   max_tokens   = 256;
    float temperature  = 1.0f;
    float top_p        = 0.95f;
    int   top_k        = 64;
    uint64_t seed      = 42;
    bool  use_dflash   = true;
    float ablate_alpha = -1.0f; // < 0: engine default; == 0: force OFF; > 0: custom projection strength
    std::vector<int32_t> stop_tokens = {kTokEos, kTokEot};
    std::string api;
    std::string path;
};

struct GenStats {
    int    prompt_tokens     = 0;
    int    cached_tokens     = 0;
    int    completion_tokens = 0;
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;
    double vision_ms         = 0.0;
    int    spec_steps        = 0;
    int    spec_accepted     = 0; // total committed tokens across spec_steps
    int    slot_id           = 0;
    bool   l3_hit            = false;
    std::string finish_reason = "stop";
    std::string error_msg;
};

struct MuseSlotSnapshot {
    int32_t id = 0;
    bool is_processing = false;
    std::string state = "idle"; // "idle" | "prefill" | "decode"
    std::string api;
    std::string path;
    int32_t prompt_tokens = 0;
    int32_t reused = 0;
    int32_t prefill_done = 0;
    int32_t generated = 0;
    int32_t max_tokens = 0;
    int32_t ctx_used = 0;
    int32_t n_ctx = 262144;
    double started = 0.0;
    double ttft_s = -1.0;
    double prompt_ms = -1.0;
    double tok_s = 0.0;
    double draft_len = 0.0;
    int64_t drafts_offered = 0;
    int64_t drafts_accepted = 0;
    int32_t verify_steps = 0;
};

struct MuseQueuedSnapshot {
    std::string api;
    std::string path;
    int32_t prompt_tokens = 0;
    double waited_s = 0.0;
};

struct MuseTelemetry {
    std::vector<MuseSlotSnapshot> slots;
    std::vector<MuseQueuedSnapshot> queue;
    std::string live_state = "idle"; // "idle" | "reading" | "generating"
    double live_tok_s = 0.0;
    double live_prefill_tok_s = 0.0;
    double gpu_util_pct = 0.0;
    uint64_t gpu_mem_used = 0;
    uint64_t gpu_mem_total = 0;
    uint64_t gpu_vram_kv = 0;
    uint64_t gpu_vram_weights = 0;
};

class MuseEngine {
public:
    static constexpr int kMaxSlots        = 8;
    static constexpr int kMaxBatchLogits  = 64;
    static constexpr int kMaxSampK        = 256;
    static constexpr int kMaxBatchSlots   = 4;

    MuseEngine() = default;
    ~MuseEngine();
    MuseEngine(const MuseEngine&) = delete;
    MuseEngine& operator=(const MuseEngine&) = delete;

    bool init(const std::string& model_dir,
              const std::string& draft_dir,
              int max_context,
              std::string& err,
              int max_slots = 1,
              bool enable_vision = true,
              const std::string& kv_disk_dir = "",
              double kv_disk_gb = 0.0);

    // Thread-safe concurrent generation across up to max_slots() active requests!
    // Calls on_token(id) on the caller thread for each generated token (return false to cancel).
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  const GenParams& params,
                                  GenStats& stats,
                                  std::function<bool(int32_t)> on_token = nullptr,
                                  const std::vector<PreprocessedImage>* images = nullptr);

    // Diagnostics / DFlash-2 ablation tuning knobs
    void set_dflash_options(int tap_shift, bool embed_norm, bool unary_transform) {
        run_exclusive([&] {
            df_tap_shift_       = tap_shift;
            df_embed_norm_      = embed_norm;
            df_unary_transform_ = unary_transform;
            invalidate_graphs();
        });
    }
    void set_w4a4_mlp(bool en) {
        run_exclusive([&] { w4a4_mlp_ = en; invalidate_graphs(); });
    }
    void set_tree_options(bool use_ddtree, int max_n, bool use_suffix, bool dynamic_width) {
        run_exclusive([&] {
            use_ddtree_      = use_ddtree;
            tree_max_n_      = std::max(16, std::min(max_n, kMaxTreeNodes));
            tree_use_suffix_ = use_suffix;
            tree_dynamic_    = dynamic_width;
        });
    }
    void reset_prefix_cache();
    void cancel_all();
    void warmup();
    void profile_breakdown();

    // LoRA-free Zero-Weight-Edit Orthogonal Subspace / OpenUncensored Pre-PostNorm Projector
    bool  load_subspace_file(const std::string& path, float alpha_override, std::string& err);
    void  set_subspace_basis(const HostSubspaceBasis& basis, float alpha_override = -1.0f);
    void  set_openuncensored_edit(const HostOpenUncensoredEdit& edit, float alpha_override = -1.0f);
    void  set_subspace_alpha(float alpha) {
        run_exclusive([&] { ablate_alpha_ = alpha; reset_prefix_cache_locked(); });
    }
    bool  has_subspace()   const {
        return (ablate_is_ou_ && d_ablate_ou_v_.ptr != nullptr) ||
               (!ablate_is_ou_ && ablate_rank_ > 0 && d_ablate_u_.ptr != nullptr);
    }
    float subspace_alpha() const { return has_subspace() ? ablate_alpha_ : 0.0f; }
    int   subspace_rank()  const { return ablate_is_ou_ ? 1 : ablate_rank_; }
    const std::string& subspace_recipe() const { return ablate_recipe_; }
    void  collect_last_token_residuals(const std::vector<int32_t>& prompt_ids,
                                       std::vector<float>& out_layers_f32);

    MuseTelemetry telemetry() const;

    int    max_context()       const { return max_ctx_; }
    int    max_slots()         const { return max_slots_; }
    int    active_requests()   const { return active_req_count_.load(std::memory_order_relaxed); }
    bool   has_dflash()        const { return weights_.df.loaded; }
    bool   has_vision()        const { return vision_.loaded(); }
    bool   has_ddtree()        const { return weights_.df.loaded && use_ddtree_; }
    bool   has_suffix()        const { return weights_.df.loaded && use_ddtree_ && tree_use_suffix_; }
    int    tree_max_n()        const { return tree_max_n_; }
    bool   tree_dynamic()      const { return tree_dynamic_; }
    size_t weight_vram_bytes() const { return weights_.total_vram_bytes() + vision_.vram_bytes(); }
    size_t vision_vram_bytes() const { return vision_.vram_bytes(); }
    size_t kv_vram_bytes()     const { return kv_bytes_; }
    bool   has_l3_disk()       const { return disk_kv_.enabled(); }
    size_t l3_budget_bytes()   const { return disk_kv_.budget_bytes(); }
    size_t l3_used_bytes()     const { return disk_kv_.used_bytes(); }
    int    l3_entries()        const { return disk_kv_.num_entries(); }
    MuseVisionEncoder& vision()      { return vision_; }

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

    struct SlotGraphs {
        cudaGraphExec_t m1            = nullptr;
        cudaGraphExec_t m1_greedy     = nullptr;
        cudaGraphExec_t m16           = nullptr;
        cudaGraphExec_t m16_greedy    = nullptr;
        cudaGraphExec_t tree16        = nullptr;
        cudaGraphExec_t tree16_greedy = nullptr;
        cudaGraphExec_t tree32        = nullptr;
        cudaGraphExec_t tree32_greedy = nullptr;
        cudaGraphExec_t tree48        = nullptr;
        cudaGraphExec_t tree48_greedy = nullptr;
        cudaGraphExec_t df            = nullptr;
        cudaGraphExec_t df_tree       = nullptr;
    };

    struct ActiveReq {
        std::vector<int32_t> prompt_ids;
        std::vector<PreprocessedImage> images;
        uint64_t vision_hash = 0;
        GenParams params;
        GenStats  stats;
        std::vector<int32_t> out_tokens;

        // Caller <-> worker synchronization
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int32_t> pending_toks;
        bool done = false;
        std::atomic<bool> cancelled{false};

        // Worker-owned execution state
        enum class Stage { Queued, Prefill, Decode, Done } stage = Stage::Queued;
        int      slot          = -1;
        int      prefill_off   = 0;
        int      cur_pos       = 0;
        int32_t  cur_tok       = 0;
        uint64_t rng           = 0;
        float    eff_abl       = 0.0f;
        bool     use_df        = false;
        bool     greedy        = false;
        bool     suffix_inited = false;
        bool     df_async_pend = false;

        // Vision per-request GPU embeddings (freed immediately when prefill finishes!)
        GpuBuf   vis_buf;
        int      vis_total_tokens = 0;
        std::vector<int32_t> prompt_vis_row; // [plen]: -1 for text token, >=0 index into vis_buf

        std::chrono::steady_clock::time_point t_submit, t_pf0, t_dec0;

        // Lock-free live telemetry atomics read by 1 Hz Web UI sampler
        std::atomic<int>     live_stage{0}; // 0=Queued, 1=Prefill, 2=Decode, 3=Done
        std::atomic<int>     live_cached{0};
        std::atomic<int>     live_pf_done{0};
        std::atomic<int>     live_gen{0};
        std::atomic<int>     live_steps{0};
        std::atomic<int>     live_acc{0};
        std::atomic<int>     live_ctx{0};
        std::atomic<double>  live_started_epoch{0.0};
        std::atomic<int64_t> live_ttft_us{-1};
        std::atomic<int64_t> live_pf_us{-1};
        std::atomic<int64_t> live_dec_us{0};

        bool is_stop(int32_t id) const {
            for (int32_t s : params.stop_tokens) if (id == s) return true;
            return false;
        }
        void push_token(int32_t id) {
            out_tokens.push_back(id);
            {
                std::lock_guard<std::mutex> lk(mu);
                pending_toks.push_back(id);
            }
            cv.notify_one();
        }
        void mark_done(const std::string& reason) {
            stats.finish_reason = reason;
            stage = Stage::Done;
            live_stage.store(3, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
            }
            cv.notify_one();
        }
    };

    struct SlotState {
        std::vector<int32_t> cached_ids;
        std::atomic<int>     cached_len{0};
        uint64_t cached_vision_hash  = 0;
        bool     df_cached_valid     = false;
        float    cached_ablate_alpha = 0.0f;
        uint64_t last_used_tick      = 0;
        SuffixLookupIndex     suffix_idx;
        LookupAcceptanceModel lookup_model;
        std::shared_ptr<ActiveReq> req;
    };

    __nv_bfloat16* slot_swa_k(int s)  { return swa_k_.as<__nv_bfloat16>()  + (size_t)s * swa_slot_elems_; }
    __nv_bfloat16* slot_swa_v(int s)  { return swa_v_.as<__nv_bfloat16>()  + (size_t)s * swa_slot_elems_; }
    __nv_bfloat16* slot_full_k(int s) { return full_k_.as<__nv_bfloat16>() + (size_t)s * full_slot_elems_; }
    __nv_bfloat16* slot_full_v(int s) { return full_v_.as<__nv_bfloat16>() + (size_t)s * full_slot_elems_; }
    __nv_bfloat16* slot_df_k(int s)   { return df_k_.as<__nv_bfloat16>()   + (size_t)s * df_slot_elems_; }
    __nv_bfloat16* slot_df_v(int s)   { return df_v_.as<__nv_bfloat16>()   + (size_t)s * df_slot_elems_; }

    void run_exclusive(std::function<void()> fn);
    void wait_all_df_async();
    void worker_loop();
    void reset_prefix_cache_locked();
    void invalidate_graphs();
    void admit_queued_requests();
    void release_slot(int s, const std::string& reason);
    void step_prefill(int s, bool decode_waiting);
    void step_decode_solo(int s);
    void step_decode_batched(const std::vector<int>& decode_slots);

    void forward_target_body(int slot, int T, int pos_start, const int* d_pos,
                             bool capture_aux, int logits_tail, bool run_argmax,
                             const int32_t* d_tree_depths = nullptr,
                             const uint64_t* d_tree_masks = nullptr,
                             int aux_row_off = 0,
                             bool need_logits = true,
                             cudaEvent_t ev_after_tap = nullptr,
                             float eff_abl_alpha = 0.0f,
                             const float* d_abl_alpha = nullptr,
                             const __nv_bfloat16* d_vis_embeds = nullptr,
                             const int32_t* d_vis_map = nullptr);
    void forward_target(int slot, const int32_t* host_ids, int T, int pos_start,
                        bool capture_aux, int logits_tail, int aux_row_off = 0,
                        bool greedy_only = false,
                        cudaEvent_t ev_after_tap = nullptr,
                        float eff_abl_alpha = -1.0f,
                        const __nv_bfloat16* d_vis_embeds = nullptr,
                        const int32_t* h_vis_map = nullptr);
    void forward_target_tree(int slot, const MuseTreePlan& plan, int active_n, int pos_start,
                             bool greedy_only = false,
                             float eff_abl_alpha = -1.0f);
    void forward_target_batched(const int* slots, const int32_t* host_ids, const int* pos_starts,
                                int B, int K, bool capture_aux, bool greedy_only, float eff_abl_alpha,
                                const TreeArgs* d_batch_trees = nullptr);
    void df_propose_body(int slot, int32_t anchor_token, int pos_anchor,
                         bool greedy, float temperature,
                         const StepArgs* d_args,
                         bool pairwise_tree = false);
    void df_ingest_ctx(int slot, int n_tok, int pos_start, cudaStream_t st = nullptr, int aux_src_row = 0);
    void df_ingest_ctx_batched(const int* slots, const int* n_commits, const int* pos_starts,
                               const int* aux_src_rows, int B);
    void df_propose(int slot, int32_t anchor_token, int pos_anchor,
                    bool greedy, float temperature,
                    const float uniforms[kDfDrafts],
                    int32_t out_drafts[kDfDrafts],
                    int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                    float out_q_rows[kDfDrafts * kDfSelTopK]);
    void df_propose_pairwise(int slot, int32_t anchor_token, int pos_anchor,
                             bool greedy, float temperature);
    void df_propose_pairwise_batched(const int* slots, const int32_t* anchors, const int* pos_anchors,
                                     const bool* greedys, const float* temps, int B);
    void df_propose_batched(const int* slots, const int32_t* anchors, const int* pos_anchors,
                            const bool* greedys, const float* temps, const float* uniforms_flat,
                            int B, int32_t* out_drafts_flat, int32_t* out_cand_ids_flat, float* out_q_rows_flat);

    // GPU Top-K (K <= 256) zero-stall exact sampling & fallback host-side FP32 sampling
    static int  eff_top_k(int top_k) { return (top_k > 0 && top_k < kVocab) ? top_k : kMaxSampK; }
    static bool can_gpu_topk(int top_k) { return eff_top_k(top_k) <= kMaxSampK; }
    static void compute_sparse_probs_from_topk(const int32_t* ids, const float* vals, int k,
                                               float temp, float top_p, SparseProbDist& out);
    static int32_t sample_one_from_topk(const int32_t* ids, const float* vals, int k,
                                        float temp, float top_p, uint64_t& rng_state);
    int32_t sample_one(const float* logits, float temp, float top_p, int top_k, uint64_t& rng_state);
    void    compute_probs(const float* logits, float temp, float top_p, int top_k,
                          std::vector<float>& probs);

    MuseWeights       weights_;
    MuseVisionEncoder vision_;
    MuseDiskKvCache   disk_kv_;

    int    max_ctx_         = 65536;
    int    max_slots_       = 1;
    size_t kv_bytes_        = 0;
    size_t swa_slot_elems_  = 0;
    size_t full_slot_elems_ = 0;
    size_t df_slot_elems_   = 0;

    cudaStream_t stream_       = nullptr;
    cudaStream_t df_stream_    = nullptr;
    cudaEvent_t  ev_aux_ready_ = nullptr;
    cudaEvent_t  ev_df_ready_  = nullptr;

    // Multi-slot KV caches [max_slots_, ...]
    GpuBuf swa_k_, swa_v_;
    GpuBuf full_k_, full_v_;
    GpuBuf df_k_, df_v_;

    // Shared Workspace (kMaxChunk=4608 coalesces 4K+chat_template in 1 single pass!)
    static constexpr int kMaxChunk = 4608;
    int prefill_chunk_ = 4096;
    GpuBuf d_ids_;           // [kMaxChunk] I32
    GpuBuf d_vis_map_;       // [kMaxChunk] I32 (-1 for text, >=0 row in vis_buf)
    GpuBuf x_res_, x_norm_;  // [kMaxChunk, kHidden] BF16
    GpuBuf q_buf_, qkvg_buf_, attn_out_;
    GpuBuf k_buf_, v_buf_;
    GpuBuf mlp_mid_;         // [kMaxBatchLogits, kInter] BF16 (2.44 MiB)
    GpuBuf mlp_gu_tmp_;      // [2 * 2048, kInter] BF16 (163.6 MiB, also reused as Vision ws1)
    GpuBuf gemm_scratch_;    // 128 MiB (also reused for 262K L2 KV window & Vision ws2)
    GpuBuf df_gemm_scratch_; // 8 MiB dedicated alt-stream scratch (prevents overlap_df M<=64 gemm_scratch_ race)
    GpuBuf split_o_, split_ml_; // 8 splits for T<=48
    GpuBuf d_logits_;        // [kMaxBatchLogits=64, kVocab] FP32
    GpuBuf d_samp_ids_, d_samp_vals_, d_samp_tmp_v_, d_samp_tmp_i_;
    GpuBuf aux_concat_;      // [kDfWindow, kDfNumTaps * kHidden] BF16
    GpuBuf df_ctx_proj_;     // [kDfWindow, kHidden] BF16
    GpuBuf df_kv_tmp_;       // [kDfWindow, 2 * kDfKVDim] BF16
    GpuBuf d_ablate_u_;
    GpuBuf d_ablate_ou_v_;
    GpuBuf df_conv_coeff_;   // [kMaxBatchLogits, 2 * 2 * kDfConvNGroups] BF16
    GpuBuf df_conv_tmp_;     // [kMaxBatchLogits, kHidden] BF16
    GpuBuf df_sel_h_;        // [kMaxBatchLogits, kDfSelRank] BF16
    GpuBuf d_cand_ids_, d_unary_vals_, d_topk_tmp_v_, d_topk_tmp_i_;
    GpuBuf d_draft_out_, d_q_rows_, d_uniforms_, d_argmax_ids_;
    GpuBuf d_p0_, d_ptrans_, d_tree_args_, d_accept_idx_;
    GpuBuf d_step_args_;
    StepArgs* h_step_args_      = nullptr;
    TreeArgs* h_tree_args_      = nullptr; // [kMaxBatchSlots]
    int32_t*  h_ids_pin_        = nullptr;
    int32_t*  h_cand_ids_pin_   = nullptr;
    float*    h_p0_pin_         = nullptr;
    float*    h_ptrans_pin_     = nullptr;
    int32_t*  h_accept_idx_pin_ = nullptr; // [kMaxBatchSlots * kMaxTreeNodes]
    int32_t*  h_argmax_pin_     = nullptr;
    int32_t*  h_samp_ids_pin_   = nullptr; // [kMaxBatchLogits * kMaxSampK]
    float*    h_samp_vals_pin_  = nullptr; // [kMaxBatchLogits * kMaxSampK]

    SlotGraphs graphs_[kMaxSlots]{};
    SlotState  slots_[kMaxSlots]{};
    uint64_t   lru_tick_ = 0;
    bool       use_graphs_ = true;

    // Dedicated GPU scheduler thread
    std::thread             worker_thread_;
    mutable std::mutex      sched_mu_;
    std::condition_variable worker_cv_;
    bool                    stop_worker_ = false;
    std::deque<std::shared_ptr<ActiveReq>> pending_queue_;
    std::deque<std::function<void()>>      exclusive_ops_;
    std::atomic<int>        active_req_count_{0};

    // Host scratch (fallback only when top_k > 256)
    std::vector<float> h_logits_;
    std::vector<float> h_probs_;

    // LoRA-free Orthogonal Subspace / OpenUncensored Pre-PostNorm Projector state
    bool  ablate_is_ou_     = false;
    std::string ablate_recipe_ = "none";
    std::vector<float> h_ablate_ou_s_;
    int   ablate_rank_      = 0;
    int   ablate_layer_beg_ = 10;
    int   ablate_layer_end_ = 47;
    float ablate_alpha_     = 0.0f;

    // Runtime options
    bool  w4a4_mlp_           = true;
    int   df_tap_shift_       = 0;
    bool  df_embed_norm_      = false;
    bool  df_unary_transform_ = false;
    float df_pw_scale_        = 0.60f;
    bool  use_ddtree_         = true;
    int   tree_max_n_         = 48;
    bool  tree_use_suffix_    = true;
    bool  tree_dynamic_       = true;
    bool  tree_cost_custom_   = false;
    float tree_cost16_ms_     = 78.0f;
    float tree_cost32_ms_     = 86.0f;
    float tree_cost48_ms_     = 91.3f;
};

} // namespace muse
