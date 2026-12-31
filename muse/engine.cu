#include "engine.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <numeric>

namespace muse {

namespace {

inline double now_epoch_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

// Copy [rows, kHidden] from x_res[row_off..] into aux_concat[0..rows-1, tap_idx, :]
__global__ void k_scatter_aux_tap(const __nv_bfloat16* __restrict__ x_res,
                                  __nv_bfloat16* __restrict__ aux_concat,
                                  int rows, int tap_idx, int row_off) {
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int H_u4 = kHidden >> 3;
    if (c >= H_u4) return;
    const uint4* src = reinterpret_cast<const uint4*>(x_res + (size_t)(row_off + r) * kHidden);
    uint4* dst = reinterpret_cast<uint4*>(
        aux_concat + ((size_t)r * kDfNumTaps + tap_idx) * kHidden);
    dst[c] = src[c];
}

// Gather total_n <= 64 committed aux_concat rows [kDfNumTaps * kHidden] across B concurrent slots into dst
__global__ void k_gather_aux_rows(const __nv_bfloat16* __restrict__ src_aux,
                                  __nv_bfloat16* __restrict__ dst_aux,
                                  int4 src_offs,
                                  int4 dst_ends,
                                  int total_n) {
    const int r = blockIdx.x;
    if (r >= total_n) return;
    int src_row = 0;
    if (r < dst_ends.x)      src_row = src_offs.x + r;
    else if (r < dst_ends.y) src_row = src_offs.y + (r - dst_ends.x);
    else if (r < dst_ends.z) src_row = src_offs.z + (r - dst_ends.y);
    else                     src_row = src_offs.w + (r - dst_ends.z);

    constexpr int kRowU4 = (kDfNumTaps * kHidden) >> 3;
    const uint4* sp = reinterpret_cast<const uint4*>(src_aux + (size_t)src_row * kDfNumTaps * kHidden);
    uint4*       dp = reinterpret_cast<uint4*>(dst_aux + (size_t)r       * kDfNumTaps * kHidden);
    for (int i = threadIdx.x; i < kRowU4; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

// Scatter encoded BF16 vision embeddings into x_res[t] wherever vis_map[t] >= 0
__global__ void k_scatter_vision_embeds(__nv_bfloat16* __restrict__ x_res,
                                        const __nv_bfloat16* __restrict__ vis_embeds,
                                        const int32_t* __restrict__ vis_map,
                                        int T, int H) {
    const int t = blockIdx.y;
    if (t >= T) return;
    const int vrow = vis_map[t];
    if (vrow < 0) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int H_u4 = H >> 3;
    if (c >= H_u4) return;
    const uint4* src = reinterpret_cast<const uint4*>(vis_embeds + (size_t)vrow * H);
    uint4*       dst = reinterpret_cast<uint4*>(x_res + (size_t)t * H);
    dst[c] = src[c];
}

inline uint64_t xorshift64(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

inline float rand_u01(uint64_t& s) {
    return (float)((xorshift64(s) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

void destroy_graph(cudaGraphExec_t& g) {
    if (g) { cudaGraphExecDestroy(g); g = nullptr; }
}

} // namespace

void MuseEngine::invalidate_graphs() {
    for (int s = 0; s < kMaxSlots; ++s) {
        auto& g = graphs_[s];
        destroy_graph(g.m1);
        destroy_graph(g.m1_greedy);
        destroy_graph(g.m16);
        destroy_graph(g.m16_greedy);
        destroy_graph(g.tree16);
        destroy_graph(g.tree16_greedy);
        destroy_graph(g.tree32);
        destroy_graph(g.tree32_greedy);
        destroy_graph(g.tree48);
        destroy_graph(g.tree48_greedy);
        destroy_graph(g.df);
        destroy_graph(g.df_tree);
    }
}

MuseEngine::~MuseEngine() {
    if (worker_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            stop_worker_ = true;
        }
        worker_cv_.notify_all();
        worker_thread_.join();
    }
    invalidate_graphs();
    if (h_step_args_)      cudaFreeHost(h_step_args_);
    if (h_tree_args_)      cudaFreeHost(h_tree_args_);
    if (h_ids_pin_)        cudaFreeHost(h_ids_pin_);
    if (h_cand_ids_pin_)   cudaFreeHost(h_cand_ids_pin_);
    if (h_p0_pin_)         cudaFreeHost(h_p0_pin_);
    if (h_ptrans_pin_)     cudaFreeHost(h_ptrans_pin_);
    if (h_accept_idx_pin_) cudaFreeHost(h_accept_idx_pin_);
    if (h_argmax_pin_)     cudaFreeHost(h_argmax_pin_);
    if (h_samp_ids_pin_)   cudaFreeHost(h_samp_ids_pin_);
    if (h_samp_vals_pin_)  cudaFreeHost(h_samp_vals_pin_);
    if (ev_aux_ready_)     cudaEventDestroy(ev_aux_ready_);
    if (ev_df_ready_)      cudaEventDestroy(ev_df_ready_);
    if (df_stream_)        cudaStreamDestroy(df_stream_);
    if (stream_)           cudaStreamDestroy(stream_);
}

void MuseEngine::run_exclusive(std::function<void()> fn) {
    if (!worker_thread_.joinable()) {
        fn();
        return;
    }
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool finished = false;
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        exclusive_ops_.push_back([&]() {
            fn();
            {
                std::lock_guard<std::mutex> dlk(done_mu);
                finished = true;
            }
            done_cv.notify_one();
        });
    }
    worker_cv_.notify_one();
    std::unique_lock<std::mutex> dlk(done_mu);
    done_cv.wait(dlk, [&] { return finished; });
}

void MuseEngine::reset_prefix_cache_locked() {
    for (int s = 0; s < max_slots_; ++s) {
        slots_[s].cached_ids.clear();
        slots_[s].cached_len.store(0, std::memory_order_relaxed);
        slots_[s].cached_vision_hash = 0;
        slots_[s].df_cached_valid = false;
        slots_[s].suffix_idx.reset();
    }
    disk_kv_.clear();
}

void MuseEngine::reset_prefix_cache() {
    run_exclusive([this] { reset_prefix_cache_locked(); });
}

void MuseEngine::cancel_all() {
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        for (int s = 0; s < max_slots_; ++s) {
            if (slots_[s].req) slots_[s].req->cancelled.store(true, std::memory_order_release);
        }
        for (auto& qr : pending_queue_) {
            if (qr) qr->cancelled.store(true, std::memory_order_release);
        }
    }
    worker_cv_.notify_all();
}

void MuseEngine::wait_all_df_async() {
    bool need_wait = false;
    for (int s = 0; s < max_slots_; ++s) {
        if (slots_[s].req && slots_[s].req->df_async_pend) {
            slots_[s].req->df_async_pend = false;
            need_wait = true;
        }
    }
    if (need_wait) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_df_ready_, 0));
    }
}

bool MuseEngine::init(const std::string& model_dir,
                      const std::string& draft_dir,
                      int max_context,
                      std::string& err,
                      int max_slots,
                      bool enable_vision,
                      const std::string& kv_disk_dir,
                      double kv_disk_gb) {
    max_ctx_   = std::max(4096, max_context);
    max_slots_ = std::max(1, std::min(max_slots, kMaxSlots));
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
    if (enable_vision) {
        if (!vision_.load(model_dir, err)) return false;
    }

    // Allocate Multi-Slot BF16 KV caches (100% zero-loss!)
    swa_slot_elems_  = (size_t)kSwaLayers  * kSwaRingCap * kKVHeads * kHeadDim;
    full_slot_elems_ = (size_t)kFullLayers * max_ctx_    * kKVHeads * kHeadDim;
    const size_t swa_bytes  = (size_t)max_slots_ * swa_slot_elems_  * 2;
    const size_t full_bytes = (size_t)max_slots_ * full_slot_elems_ * 2;
    swa_k_.alloc(swa_bytes);
    swa_v_.alloc(swa_bytes);
    full_k_.alloc(full_bytes);
    full_v_.alloc(full_bytes);
    kv_bytes_ = 2 * (swa_bytes + full_bytes);

    if (weights_.df.loaded) {
        df_slot_elems_ = (size_t)kDfLayers * kDfRingCap * kDfKVHeads * kDfHeadDim;
        const size_t df_kv_bytes = (size_t)max_slots_ * df_slot_elems_ * 2;
        df_k_.alloc(df_kv_bytes);
        df_v_.alloc(df_kv_bytes);
        kv_bytes_ += 2 * df_kv_bytes;
    }

    // Optional Zero-Loss L3 NVMe BF16 KV Prefix Cache
    if (!kv_disk_dir.empty() && kv_disk_gb > 0.0) {
        size_t disk_bytes = static_cast<size_t>(kv_disk_gb * 1024.0 * 1024.0 * 1024.0);
        disk_kv_.init(kv_disk_dir, disk_bytes, 1024);
    }

    // Allocate shared workspace (zero-initialized so M_pad128 tail rows never contain NaN/Inf!)
    constexpr int kMlpSubAlloc = kMaxChunk;
    d_ids_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_vis_map_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    x_res_.alloc((size_t)kMaxChunk * kHidden * 2);     x_res_.zero(stream_);
    x_norm_.alloc((size_t)kMaxChunk * kHidden * 2);    x_norm_.zero(stream_);
    q_buf_.alloc((size_t)kMaxChunk * kQDim * 2);       q_buf_.zero(stream_);
    qkvg_buf_.alloc((size_t)kMaxChunk * kQkvgDim * 2); qkvg_buf_.zero(stream_);
    attn_out_.alloc((size_t)kMaxChunk * kQDim * 2);    attn_out_.zero(stream_);
    k_buf_.alloc((size_t)kMaxBatchLogits * kDfKVDim * 2);
    v_buf_.alloc((size_t)kMaxBatchLogits * kDfKVDim * 2);
    mlp_mid_.alloc((size_t)kMaxBatchLogits * kInter * 2);    // 2.44 MiB (vs 156 MiB!)
    mlp_gu_tmp_.alloc((size_t)2 * kMlpSubAlloc * kInter * 2); // 163.6 MiB (matches kMlpSubChunk=2048 + Vision ws1!)
    gemm_scratch_.alloc(128ull << 20);
    split_o_.alloc((size_t)kMaxBatchLogits * kQHeads * 8 * kHeadDim * sizeof(float));
    split_ml_.alloc((size_t)kMaxBatchLogits * kQHeads * 8 * 2 * sizeof(float));
    d_logits_.alloc((size_t)kMaxBatchLogits * kVocab * sizeof(float));

    // GPU Top-K (K <= 256) zero-stall exact stochastic sampling buffers
    d_samp_ids_.alloc((size_t)kMaxBatchLogits * kMaxSampK * sizeof(int32_t));
    d_samp_vals_.alloc((size_t)kMaxBatchLogits * kMaxSampK * sizeof(float));
    d_samp_tmp_v_.alloc((size_t)kMaxBatchLogits * 64 * kMaxSampK * sizeof(float));
    d_samp_tmp_i_.alloc((size_t)kMaxBatchLogits * 64 * kMaxSampK * sizeof(int32_t));

    if (weights_.df.loaded) {
        df_gemm_scratch_.alloc(8ull << 20);
        aux_concat_.alloc((size_t)kDfWindow * kDfNumTaps * kHidden * 2); aux_concat_.zero(stream_);
        df_ctx_proj_.alloc((size_t)kDfWindow * kHidden * 2);             df_ctx_proj_.zero(stream_);
        df_kv_tmp_.alloc((size_t)kDfWindow * 2 * kDfKVDim * 2);          df_kv_tmp_.zero(stream_);
        df_conv_coeff_.alloc((size_t)kMaxBatchLogits * 2 * 2 * kDfConvNGroups * 2);
        df_conv_tmp_.alloc((size_t)kMaxBatchLogits * kHidden * 2);
        df_sel_h_.alloc((size_t)kMaxBatchLogits * kDfSelRank * 2);
        d_cand_ids_.alloc((size_t)kMaxBatchSlots * kDfDrafts * kDfSelTopK * sizeof(int32_t));
        d_unary_vals_.alloc((size_t)kMaxBatchSlots * kDfDrafts * kDfSelTopK * sizeof(float));
        d_topk_tmp_v_.alloc((size_t)kMaxBatchSlots * kDfDrafts * 64 * kDfSelTopK * sizeof(float));
        d_topk_tmp_i_.alloc((size_t)kMaxBatchSlots * kDfDrafts * 64 * kDfSelTopK * sizeof(int32_t));
        d_draft_out_.alloc((size_t)kDfDrafts * sizeof(int32_t));
        d_q_rows_.alloc((size_t)kDfDrafts * kDfSelTopK * sizeof(float));
        d_uniforms_.alloc((size_t)kDfDrafts * sizeof(float));
        d_p0_.alloc((size_t)kMaxBatchSlots * kDfSelTopK * sizeof(float));
        d_ptrans_.alloc((size_t)kMaxBatchSlots * (kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float));
    }
    d_argmax_ids_.alloc((size_t)kMaxBatchLogits * sizeof(int32_t));
    d_step_args_.alloc(sizeof(StepArgs));
    d_tree_args_.alloc((size_t)kMaxBatchSlots * sizeof(TreeArgs));
    d_accept_idx_.alloc((size_t)kMaxBatchSlots * kMaxTreeNodes * sizeof(int32_t));
    CUDA_CHECK(cudaHostAlloc(&h_step_args_,      sizeof(StepArgs), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tree_args_,      (size_t)kMaxBatchSlots * sizeof(TreeArgs), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ids_pin_,        (size_t)kMaxBatchLogits * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_cand_ids_pin_,   (size_t)kMaxBatchSlots * kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_p0_pin_,         (size_t)kMaxBatchSlots * kDfSelTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ptrans_pin_,     (size_t)kMaxBatchSlots * (kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_accept_idx_pin_, (size_t)kMaxBatchSlots * kMaxTreeNodes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_,     (size_t)kMaxBatchLogits * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_samp_ids_pin_,   (size_t)kMaxBatchLogits * kMaxSampK * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_samp_vals_pin_,  (size_t)kMaxBatchLogits * kMaxSampK * sizeof(float), cudaHostAllocDefault));

    if (const char* e = std::getenv("MUSE_W4A4_MLP")) w4a4_mlp_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_CUDA_GRAPH")) use_graphs_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_DF_TAP_SHIFT")) df_tap_shift_ = std::atoi(e);
    if (const char* e = std::getenv("MUSE_DF_EMBED_NORM")) df_embed_norm_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_DF_UNARY_XFORM")) df_unary_transform_ = (std::atoi(e) != 0);
    df_pw_scale_ = df_unary_transform_ ? 1.0f : 0.60f;
    if (const char* e = std::getenv("MUSE_DF_PW_SCALE")) df_pw_scale_ = std::atof(e);
    if (const char* e = std::getenv("MUSE_TREE_MODE")) use_ddtree_ = (std::strcmp(e, "linear") != 0 && std::strcmp(e, "0") != 0);
    if (const char* e = std::getenv("MUSE_TREE_MAX_N")) tree_max_n_ = std::max(16, std::min(std::atoi(e), kMaxTreeNodes));
    if (const char* e = std::getenv("MUSE_TREE_SUFFIX")) tree_use_suffix_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_DYNAMIC")) tree_dynamic_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_COST16")) { tree_cost16_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST32")) { tree_cost32_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST48")) { tree_cost48_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_PREFILL_CHUNK")) prefill_chunk_ = std::max(128, std::min(std::atoi(e), kMaxChunk));

    // Zero-loss memoized BF16 prefill weight cache (only if >= 2 GiB VRAM headroom remains)
    bool precache_w4a16 = true;
    if (const char* e = std::getenv("MUSE_PRECACHE_W4A16")) precache_w4a16 = (std::atoi(e) != 0);
    if (precache_w4a16) {
        size_t fb0 = 0, tb0 = 0;
        cudaMemGetInfo(&fb0, &tb0);
        auto needs_cache = [](const Nvfp4Mat& W) {
            return W.fmt != WeightFormat::BF16 && W.bf16_cache == nullptr && W.N > 0 && W.K > 0;
        };
        size_t need_bytes = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (needs_cache(weights_.layers[l].qkvg_proj)) need_bytes += (size_t)weights_.layers[l].qkvg_proj.N * weights_.layers[l].qkvg_proj.K * 2;
            if (needs_cache(weights_.layers[l].o_proj))    need_bytes += (size_t)weights_.layers[l].o_proj.N    * weights_.layers[l].o_proj.K    * 2;
        }
        if (weights_.df.loaded) {
            if (needs_cache(weights_.df.fc)) need_bytes += (size_t)weights_.df.fc.N * weights_.df.fc.K * 2;
            for (int l = 0; l < kDfLayers; ++l) {
                if (needs_cache(weights_.df.layers[l].kv_proj)) need_bytes += (size_t)weights_.df.layers[l].kv_proj.N * weights_.df.layers[l].kv_proj.K * 2;
            }
        }
        if (need_bytes > 0 && fb0 >= need_bytes + (2ull << 30)) {
            auto cache_one = [&](Nvfp4Mat& W) {
                if (!needs_cache(W)) return;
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
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[MuseEngine] Ready! slots=%d x max_ctx=%d, weights=%.2f GiB (vision=%.2f GiB), KV=%.2f GiB, L3=%.2f GiB, GPU free=%.2f / %.2f GiB, dflash=%s, vision=%s, ddtree=%s(maxN=%d,suffix=%d,dyn=%d)\n",
            max_slots_, max_ctx_,
            (double)weight_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
            (double)vision_.vram_bytes() / (1024.0 * 1024.0 * 1024.0),
            (double)kv_bytes_ / (1024.0 * 1024.0 * 1024.0),
            (double)disk_kv_.budget_bytes() / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0),
            (double)total_b / (1024.0 * 1024.0 * 1024.0),
            weights_.df.loaded ? "ON" : "OFF",
            vision_.loaded() ? "ON" : "OFF",
            (weights_.df.loaded && use_ddtree_) ? "ON" : "OFF",
            tree_max_n_, tree_use_suffix_ ? 1 : 0, tree_dynamic_ ? 1 : 0);

    // Start dedicated GPU scheduler worker thread
    stop_worker_ = false;
    worker_thread_ = std::thread(&MuseEngine::worker_loop, this);
    return true;
}

void MuseEngine::set_subspace_basis(const HostSubspaceBasis& basis, float alpha_override) {
    if (!basis.valid()) return;
    run_exclusive([&] {
        if (!d_ablate_u_.ptr) {
            d_ablate_u_.alloc((size_t)2 * kHidden * sizeof(float));
            d_ablate_u_.zero(stream_);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ablate_u_.ptr, basis.u.data(),
                                   basis.u.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        ablate_is_ou_     = false;
        ablate_recipe_    = "res_subspace";
        ablate_rank_      = basis.hdr.rank;
        ablate_layer_beg_ = std::max(0, basis.hdr.layer_beg);
        ablate_layer_end_ = std::min(kLayers - 1, basis.hdr.layer_end);
        ablate_alpha_     = (alpha_override >= 0.0f) ? alpha_override : basis.hdr.def_alpha;
        invalidate_graphs();
        reset_prefix_cache_locked();
    });
}

void MuseEngine::set_openuncensored_edit(const HostOpenUncensoredEdit& edit, float alpha_override) {
    if (!edit.valid()) return;
    run_exclusive([&] {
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
        reset_prefix_cache_locked();
    });
}

bool MuseEngine::load_subspace_file(const std::string& path, float alpha_override, std::string& err) {
    const bool is_st = (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors");
    if (is_st) {
        HostOpenUncensoredEdit ou;
        if (!ou.load_safetensors(path, err)) return false;
        set_openuncensored_edit(ou, alpha_override);
        fprintf(stderr, "[MuseEngine] Loaded OpenUncensored HF abliteration safetensors: %s (recipe=%s, alpha=%.2f, %.2f MiB VRAM)\n",
                path.c_str(), ablate_recipe_.c_str(), ablate_alpha_,
                (double)(ou.v_interleaved.size() * sizeof(float)) / (1024.0 * 1024.0));
        return true;
    }
    HostSubspaceBasis b;
    if (!b.load(path, err)) {
        std::string st_err;
        HostOpenUncensoredEdit ou;
        if (ou.load_safetensors(path, st_err)) {
            err.clear();
            set_openuncensored_edit(ou, alpha_override);
            return true;
        }
        return false;
    }
    set_subspace_basis(b, alpha_override);
    return true;
}

void MuseEngine::collect_last_token_residuals(const std::vector<int32_t>& prompt_ids,
                                              std::vector<float>& out_layers_f32) {
    run_exclusive([&] {
        const int T = static_cast<int>(prompt_ids.size());
        if (T <= 0 || T > kMaxChunk) return;
        out_layers_f32.resize((size_t)kLayers * kHidden);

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
                ? (slot_full_k(0) + (size_t)full_layer_idx(l) * full_layer_stride)
                : (slot_swa_k(0)  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
            __nv_bfloat16* vc = is_full
                ? (slot_full_v(0) + (size_t)full_layer_idx(l) * full_layer_stride)
                : (slot_swa_v(0)  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
            const int cap = is_full ? max_ctx_ : kSwaRingCap;

            target_qk_norm_rope_store_fused(qkvg, q_buf, kc, vc, T, 0, cap, is_full, stream_);
            target_gqa_attention(q_buf, kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                 T, 0, cap, is_full, stream_, nullptr, nullptr, nullptr, qkvg,
                                 (T > 16) ? gemm_scratch_.ptr : nullptr, gemm_scratch_.bytes);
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
        reset_prefix_cache_locked();
    });
}

void MuseEngine::forward_target_body(int slot, int T, int pos_start, const int* d_pos,
                                     bool capture_aux, int logits_tail, bool run_argmax,
                                     const int32_t* d_tree_depths,
                                     const uint64_t* d_tree_masks,
                                     int aux_row_off,
                                     bool need_logits,
                                     cudaEvent_t ev_after_tap,
                                     float eff_abl_alpha,
                                     const float* d_abl_alpha,
                                     const __nv_bfloat16* d_vis_embeds,
                                     const int32_t* d_vis_map) {
    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    if (d_vis_embeds && d_vis_map) {
        nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, /*apply_rms_norm=*/true, stream_, nullptr, nullptr);
        const dim3 vgr(((kHidden >> 3) + 255) / 256, T);
        k_scatter_vision_embeds<<<vgr, 256, 0, stream_>>>(x_res, d_vis_embeds, d_vis_map, T, kHidden);
        rmsnorm_bf16(x_res, weights_.layers[0].input_ln, x_nrm, T, kHidden, kRmsEps, stream_);
    } else {
        nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, /*apply_rms_norm=*/true, stream_,
                           weights_.layers[0].input_ln, x_nrm);
    }

    const size_t swa_layer_stride  = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    const size_t full_layer_stride = (size_t)max_ctx_    * kKVHeads * kHeadDim;
    __nv_bfloat16* s_full_k = slot_full_k(slot);
    __nv_bfloat16* s_full_v = slot_full_v(slot);
    __nv_bfloat16* s_swa_k  = slot_swa_k(slot);
    __nv_bfloat16* s_swa_v  = slot_swa_v(slot);
    const int aux_rows = std::max(0, T - aux_row_off);
    const dim3 aux_gr(((kHidden >> 3) + 255) / 256, std::max(1, aux_rows));
    void* l2_win_ws = (T > 48 && !d_tree_masks) ? gemm_scratch_.ptr : nullptr;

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
            ? (s_full_k + (size_t)full_layer_idx(l) * full_layer_stride)
            : (s_swa_k  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
        __nv_bfloat16* vc = is_full
            ? (s_full_v + (size_t)full_layer_idx(l) * full_layer_stride)
            : (s_swa_v  + (size_t)swa_layer_idx(l)  * swa_layer_stride);
        const int cap = is_full ? max_ctx_ : kSwaRingCap;

        if (!is_full && (pos_start + T > cap) && (T > (cap - kSwaWindow)) && !d_pos && !d_tree_depths && !d_tree_masks) {
            const int swa_step = cap - kSwaWindow; // 2048: preserves [pos - 2047, pos] in 4096-slot SWA ring!
            for (int t0 = 0; t0 < T; t0 += swa_step) {
                const int sub_t = std::min(swa_step, T - t0);
                const __nv_bfloat16* sub_qkvg = qkvg  + (size_t)t0 * kQkvgDim;
                __nv_bfloat16*       sub_q    = q_buf + (size_t)t0 * kQDim;
                __nv_bfloat16*       sub_out  = a_out + (size_t)t0 * kQDim;
                target_qk_norm_rope_store_fused(sub_qkvg, sub_q, kc, vc, sub_t, pos_start + t0, cap, false, stream_, nullptr, nullptr);
                target_gqa_attention(sub_q, kc, vc, sub_out, split_o_.as<float>(), split_ml_.as<float>(),
                                     sub_t, pos_start + t0, cap, false, stream_, nullptr, nullptr, nullptr, sub_qkvg,
                                     l2_win_ws, gemm_scratch_.bytes);
            }
        } else {
            target_qk_norm_rope_store_fused(qkvg, q_buf, kc, vc, T, pos_start, cap, is_full, stream_, d_pos, d_tree_depths);
            target_gqa_attention(q_buf, kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                 T, pos_start, cap, is_full, stream_, d_pos, d_tree_depths, d_tree_masks, qkvg,
                                 l2_win_ws, gemm_scratch_.bytes);
        }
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
                v_attn_l, s_attn_l, v_mlp_l, s_mlp_l);
        } else {
            post_norm_add_pre_norm(x_nrm, lw.post_attn_ln, x_res, lw.pre_ffn_ln, x_nrm,
                                   T, kHidden, kPostNormEps, kRmsEps, stream_);
            for (int t0 = 0; t0 < T; t0 += kMaxBatchLogits) {
                const int sub = std::min(kMaxBatchLogits, T - t0);
                nvfp4_silu_gate_up_fused(lw.mlp_gu, x_nrm + (size_t)t0 * kHidden, m_mid, m_tmp, sub,
                                         gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
                nvfp4_linear(lw.mlp_down, m_mid, x_nrm + (size_t)t0 * kHidden, sub,
                             gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            }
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
        if (ev_after_tap && l == kDfTapLayers[kDfNumTaps - 1]) {
            CUDA_CHECK(cudaEventRecord(ev_after_tap, stream_));
        }
    }

    if (logits_tail > 0) {
        const int off = T - logits_tail;
        rmsnorm_bf16(x_res + (size_t)off * kHidden, weights_.final_norm, x_nrm,
                     logits_tail, kHidden, kRmsEps, stream_);
        if (run_argmax && !need_logits && logits_tail <= kMaxBatchLogits) {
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

void MuseEngine::forward_target(int slot, const int32_t* host_ids, int T, int pos_start,
                                bool capture_aux, int logits_tail, int aux_row_off,
                                bool greedy_only, cudaEvent_t ev_after_tap,
                                float eff_abl_alpha,
                                const __nv_bfloat16* d_vis_embeds,
                                const int32_t* h_vis_map) {
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();
    const bool is_m1  = (T == 1  && !capture_aux && logits_tail == 1  && !ev_after_tap && !d_vis_embeds);
    const bool is_m16 = (T == 16 &&  capture_aux && logits_tail == 16 && !ev_after_tap && !d_vis_embeds);
    if (use_graphs_ && (is_m1 || is_m16)) {
        auto& sg = graphs_[slot];
        cudaGraphExec_t& exec = is_m1
            ? (greedy_only ? sg.m1_greedy  : sg.m1)
            : (greedy_only ? sg.m16_greedy : sg.m16);
        std::memcpy(h_ids_pin_, host_ids, (size_t)T * sizeof(int32_t));
        h_step_args_->pos       = pos_start;
        h_step_args_->abl_alpha = abl_a;
        CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        if (!exec) {
            const int*   d_pos = &d_step_args_.as<StepArgs>()->pos;
            const float* d_abl = &d_step_args_.as<StepArgs>()->abl_alpha;
            forward_target_body(slot, T, pos_start, d_pos, capture_aux, logits_tail,
                                /*run_argmax=*/true, nullptr, nullptr, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_target_body(slot, T, 0, d_pos, capture_aux, logits_tail,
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
    const int32_t* d_vmap = nullptr;
    if (d_vis_embeds && h_vis_map) {
        CUDA_CHECK(cudaMemcpyAsync(d_vis_map_.ptr, h_vis_map, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        d_vmap = d_vis_map_.as<int32_t>();
    }
    forward_target_body(slot, T, pos_start, nullptr, capture_aux, logits_tail,
                        /*run_argmax=*/greedy_only, nullptr, nullptr, aux_row_off, /*need_logits=*/!greedy_only,
                        ev_after_tap, abl_a, nullptr, d_vis_embeds, d_vmap);
}

void MuseEngine::forward_target_tree(int slot, const MuseTreePlan& plan, int active_n, int pos_start,
                                     bool greedy_only, float eff_abl_alpha) {
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();
    active_n = std::max(1, std::min(active_n, kMaxTreeNodes));
    const int valid_n = std::min(plan.n_nodes, active_n);
    h_tree_args_[0].pos       = pos_start;
    h_tree_args_[0].abl_alpha = abl_a;
    for (int i = 0; i < valid_n; ++i) {
        h_ids_pin_[i]                = plan.tok[i];
        h_tree_args_[0].depth[i]     = plan.depth[i];
        h_tree_args_[0].anc_mask[i]  = plan.anc_mask[i];
    }
    for (int i = valid_n; i < active_n; ++i) {
        h_ids_pin_[i]                = plan.tok[0];
        h_tree_args_[0].depth[i]     = 0;
        h_tree_args_[0].anc_mask[i]  = 1ULL;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)active_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tree_args_.ptr, &h_tree_args_[0], sizeof(TreeArgs), cudaMemcpyHostToDevice, stream_));

    auto* d_ta = d_tree_args_.as<TreeArgs>();
    const int*      d_pos    = &d_ta->pos;
    const float*    d_abl    = &d_ta->abl_alpha;
    const int32_t*  d_depths = d_ta->depth;
    const uint64_t* d_masks  = d_ta->anc_mask;

    if (use_graphs_ && (active_n == 16 || active_n == 32 || active_n == 48)) {
        auto& sg = graphs_[slot];
        cudaGraphExec_t& exec = (active_n == 16) ? (greedy_only ? sg.tree16_greedy : sg.tree16)
                              : (active_n == 32) ? (greedy_only ? sg.tree32_greedy : sg.tree32)
                                                 : (greedy_only ? sg.tree48_greedy : sg.tree48);
        if (!exec) {
            forward_target_body(slot, active_n, pos_start, d_pos, /*capture_aux=*/true, active_n,
                                /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_target_body(slot, active_n, 0, d_pos, /*capture_aux=*/true, active_n,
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
    forward_target_body(slot, active_n, pos_start, d_pos, /*capture_aux=*/true, active_n,
                        /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                        nullptr, abl_a, d_abl);
}

// True Continuous-Batching Target Forward across B concurrent slots
// (K=1 bare, K=16 linear verify, or K=16/32 Pairwise-DDTree + SAM verify, M=B*K <= 64).
// Reads all 21.21 GiB target weights ONCE for all B users simultaneously (100% zero-loss bit-exact per-slot KV!).
void MuseEngine::forward_target_batched(const int* slots, const int32_t* host_ids, const int* pos_starts,
                                        int B, int K, bool capture_aux, bool greedy_only, float eff_abl_alpha,
                                        const TreeArgs* d_batch_trees) {
    const int M = B * K;
    if (M <= 0 || M > kMaxBatchLogits) return;
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    if (host_ids != h_ids_pin_) {
        std::memcpy(h_ids_pin_, host_ids, (size_t)M * sizeof(int32_t));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, M, /*apply_rms_norm=*/true, stream_,
                       weights_.layers[0].input_ln, x_nrm);

    const size_t swa_layer_stride  = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    const size_t full_layer_stride = (size_t)max_ctx_    * kKVHeads * kHeadDim;
    const dim3 aux_gr(((kHidden >> 3) + 255) / 256, M);

    for (int l = 0; l < kLayers; ++l) {
        if (capture_aux && df_tap_shift_ == -1) {
            for (int ti = 0; ti < kDfNumTaps; ++ti) {
                if (l == kDfTapLayers[ti]) {
                    k_scatter_aux_tap<<<aux_gr, 256, 0, stream_>>>(x_res, aux_concat_.as<__nv_bfloat16>(), M, ti, 0);
                }
            }
        }
        const auto& lw = weights_.layers[l];
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        const bool is_full = is_full_layer(l);
        const int  cap     = is_full ? max_ctx_ : kSwaRingCap;
        const size_t l_off = is_full ? ((size_t)full_layer_idx(l) * full_layer_stride)
                                     : ((size_t)swa_layer_idx(l)  * swa_layer_stride);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            __nv_bfloat16* kc = (is_full ? slot_full_k(s) : slot_swa_k(s)) + l_off;
            __nv_bfloat16* vc = (is_full ? slot_full_v(s) : slot_swa_v(s)) + l_off;
            const __nv_bfloat16* qkvg_b = qkvg  + (size_t)(b * K) * kQkvgDim;
            __nv_bfloat16*       q_b    = q_buf + (size_t)(b * K) * kQDim;
            __nv_bfloat16*       a_b    = a_out + (size_t)(b * K) * kQDim;
            const int32_t*  d_depths_b  = d_batch_trees ? d_batch_trees[b].depth    : nullptr;
            const uint64_t* d_masks_b   = d_batch_trees ? d_batch_trees[b].anc_mask : nullptr;
            target_qk_norm_rope_store_fused(qkvg_b, q_b, kc, vc, K, pos_starts[b], cap, is_full, stream_, nullptr, d_depths_b);
            target_gqa_attention(q_b, kc, vc, a_b, split_o_.as<float>(), split_ml_.as<float>(),
                                 K, pos_starts[b], cap, is_full, stream_, nullptr, d_depths_b, d_masks_b, qkvg_b);
        }

        nvfp4_linear(lw.o_proj, a_out, x_nrm, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        if (w4a4_mlp_) {
            const __nv_bfloat16* next_in = (l + 1 < kLayers) ? weights_.layers[l + 1].input_ln : nullptr;
            __nv_bfloat16* next_out      = (l + 1 < kLayers) ? x_nrm : nullptr;
            int tap_idx = -1;
            if (capture_aux && df_tap_shift_ == 0) {
                for (int ti = 0; ti < kDfNumTaps; ++ti) {
                    if (l == kDfTapLayers[ti]) { tap_idx = ti; break; }
                }
            }
            const bool abl_active = has_subspace() && abl_a != 0.0f;
            const bool ou_active  = abl_active && ablate_is_ou_;
            const bool res_active = abl_active && !ablate_is_ou_ && l >= ablate_layer_beg_ && l <= ablate_layer_end_;
            const float* v_attn_l = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 0) * kHidden) : nullptr;
            const float  s_attn_l = ou_active ? h_ablate_ou_s_[l * 2 + 0] : 0.0f;
            const float* v_mlp_l  = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 1) * kHidden) : nullptr;
            const float  s_mlp_l  = ou_active ? h_ablate_ou_s_[l * 2 + 1] : 0.0f;
            target_fused_attn_to_mlp_to_next(
                x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
                lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, next_in,
                x_res, next_out, m_tmp, M,
                gemm_scratch_.ptr, gemm_scratch_.bytes, stream_,
                (tap_idx >= 0) ? aux_concat_.as<__nv_bfloat16>() : nullptr,
                tap_idx, 0,
                res_active ? d_ablate_u_.as<float>() : nullptr,
                res_active ? ablate_rank_ : 0,
                abl_a, nullptr,
                v_attn_l, s_attn_l, v_mlp_l, s_mlp_l);
        } else {
            post_norm_add_pre_norm(x_nrm, lw.post_attn_ln, x_res, lw.pre_ffn_ln, x_nrm, M, kHidden, kPostNormEps, kRmsEps, stream_);
            nvfp4_silu_gate_up_fused(lw.mlp_gu, x_nrm, m_mid, m_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            nvfp4_linear(lw.mlp_down, m_mid, x_nrm, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            if (l + 1 < kLayers) {
                post_norm_add_pre_norm(x_nrm, lw.post_ffn_ln, x_res, weights_.layers[l + 1].input_ln, x_nrm, M, kHidden, kPostNormEps, kRmsEps, stream_);
            } else {
                post_norm_residual_add(x_nrm, lw.post_ffn_ln, x_res, M, kHidden, kPostNormEps, stream_);
            }
            if (capture_aux && df_tap_shift_ == 0) {
                for (int ti = 0; ti < kDfNumTaps; ++ti) {
                    if (l == kDfTapLayers[ti]) {
                        k_scatter_aux_tap<<<aux_gr, 256, 0, stream_>>>(x_res, aux_concat_.as<__nv_bfloat16>(), M, ti, 0);
                    }
                }
            }
        }
    }

    rmsnorm_bf16(x_res, weights_.final_norm, x_nrm, M, kHidden, kRmsEps, stream_);
    if (greedy_only) {
        nvfp4_lm_head_greedy_argmax(weights_.lm_head, x_nrm, d_argmax_ids_.as<int32_t>(), M, gemm_scratch_.ptr, stream_);
    } else {
        nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(), M, gemm_scratch_.ptr, /*apply_transform=*/true, stream_);
        argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), M, kVocab, stream_);
    }
}

void MuseEngine::df_ingest_ctx(int slot, int n_tok, int pos_start, cudaStream_t st, int aux_src_row) {
    if (!weights_.df.loaded || n_tok <= 0) return;
    if (!st) st = stream_;
    const bool alt_ws = (st != stream_);
    void*  sc_ptr   = alt_ws ? df_gemm_scratch_.ptr   : gemm_scratch_.ptr;
    size_t sc_bytes = alt_ws ? df_gemm_scratch_.bytes : gemm_scratch_.bytes;
    auto* ctx_p = df_ctx_proj_.as<__nv_bfloat16>();
    const __nv_bfloat16* aux_in = aux_concat_.as<__nv_bfloat16>() + (size_t)aux_src_row * kDfNumTaps * kHidden;

    nvfp4_linear(weights_.df.fc, aux_in, ctx_p, n_tok,
                 sc_ptr, sc_bytes, false, st, /*allow_pad128=*/true, alt_ws);
    rmsnorm_bf16(ctx_p, weights_.df.hidden_norm, ctx_p, n_tok, kHidden, kDfRmsEps, st);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    __nv_bfloat16* s_df_k = slot_df_k(slot);
    __nv_bfloat16* s_df_v = slot_df_v(slot);
    auto* kv_fused = df_kv_tmp_.as<__nv_bfloat16>();
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];
        nvfp4_linear(dl.kv_proj, ctx_p, kv_fused, n_tok, sc_ptr, sc_bytes, false, st, /*allow_pad128=*/true, alt_ws);
        df_ctx_kv_store_fused(kv_fused, dl.k_norm,
                              s_df_k + (size_t)l * layer_stride,
                              s_df_v + (size_t)l * layer_stride,
                              n_tok, pos_start, st);
    }
}

// Batched DFlash-2 Context Ingestion across B <= 4 concurrent slots:
// Reads weights_.df.fc (443 MB) + 5L kv_proj (136 MB) ONCE instead of 4x (-1.74 GB/step saved!).
void MuseEngine::df_ingest_ctx_batched(const int* slots, const int* n_commits, const int* pos_starts,
                                       const int* aux_src_rows, int B) {
    if (!weights_.df.loaded || B <= 0) return;
    if (B == 1) {
        df_ingest_ctx(slots[0], n_commits[0], pos_starts[0], stream_, aux_src_rows[0]);
        return;
    }
    int row_offs[4] = {0, 0, 0, 0};
    int dst_ends_arr[4] = {0, 0, 0, 0};
    int src_offs_arr[4] = {0, 0, 0, 0};
    int total_n = 0;
    for (int b = 0; b < B && b < 4; ++b) {
        row_offs[b]     = total_n;
        src_offs_arr[b] = aux_src_rows[b];
        total_n        += std::max(0, n_commits[b]);
        dst_ends_arr[b] = total_n;
    }
    for (int b = B; b < 4; ++b) dst_ends_arr[b] = total_n;
    if (total_n <= 0) return;

    // Gather committed rows from aux_concat_ into x_res_ (52 MiB scratch >= 4.26 MiB needed, 0 aliasing)
    auto* gathered_aux = x_res_.as<__nv_bfloat16>();
    k_gather_aux_rows<<<total_n, 256, 0, stream_>>>(
        aux_concat_.as<__nv_bfloat16>(), gathered_aux,
        make_int4(src_offs_arr[0], src_offs_arr[1], src_offs_arr[2], src_offs_arr[3]),
        make_int4(dst_ends_arr[0], dst_ends_arr[1], dst_ends_arr[2], dst_ends_arr[3]),
        total_n);

    auto* ctx_p = df_ctx_proj_.as<__nv_bfloat16>();
    nvfp4_linear(weights_.df.fc, gathered_aux, ctx_p, total_n,
                 gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
    rmsnorm_bf16(ctx_p, weights_.df.hidden_norm, ctx_p, total_n, kHidden, kDfRmsEps, stream_);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    auto* kv_fused = df_kv_tmp_.as<__nv_bfloat16>();
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];
        nvfp4_linear(dl.kv_proj, ctx_p, kv_fused, total_n,
                     gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
        for (int b = 0; b < B; ++b) {
            if (n_commits[b] <= 0) continue;
            const int s = slots[b];
            df_ctx_kv_store_fused(kv_fused + (size_t)row_offs[b] * (2 * kDfKVDim),
                                  dl.k_norm,
                                  slot_df_k(s) + (size_t)l * layer_stride,
                                  slot_df_v(s) + (size_t)l * layer_stride,
                                  n_commits[b], pos_starts[b], stream_);
        }
    }
}

void MuseEngine::df_propose_body(int slot, int32_t anchor_token, int pos_anchor,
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
    __nv_bfloat16* s_df_k = slot_df_k(slot);
    __nv_bfloat16* s_df_v = slot_df_v(slot);
    auto* qkv_fused = qkvg_buf_.as<__nv_bfloat16>();
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];

        bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.attn_conv.base_kernel, c_tmp, 0, kDfBlock, stream_);

        nvfp4_linear(dl.qkv_proj, c_tmp, qkv_fused, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_qkv_qk_norm_rope_fused(qkv_fused, q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm, pos_anchor, stream_, d_pos);
        df_bidir_sliding_attn(q_buf, k_buf, v_buf,
                              s_df_k + (size_t)l * layer_stride,
                              s_df_v + (size_t)l * layer_stride,
                              a_out, split_o_.as<float>(), split_ml_.as<float>(),
                              pos_anchor, kDfBlock, stream_, d_pos);

        nvfp4_linear(dl.o_proj, a_out, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.attn_conv.base_kernel, x_res, dl.post_attn_ln, x_nrm, kDfBlock, stream_);

        bf16_linear(dl.mlp_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.mlp_conv.base_kernel, c_tmp, 0, kDfBlock, stream_);

        if (dl.mlp_gu.N > 0) {
            nvfp4_silu_gate_up_fused(dl.mlp_gu, c_tmp, m_mid, mlp_gu_tmp_.as<__nv_bfloat16>(), kDfBlock,
                                     gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        } else {
            nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, mlp_gu_tmp_.as<__nv_bfloat16>(), kDfBlock,
                               gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        }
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
                                   d_anchor, d_greedy, d_temp, df_pw_scale_);
    } else {
        df_selector_walk(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                         df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                         anchor_token, greedy, temperature, d_uniforms_.as<float>(),
                         d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(), stream_,
                         d_anchor, d_greedy, d_temp, df_pw_scale_);
    }
}

void MuseEngine::df_propose_pairwise(int slot, int32_t anchor_token, int pos_anchor,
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
        auto& exec = graphs_[slot].df_tree;
        if (!exec) {
            df_propose_body(slot, anchor_token, pos_anchor, greedy, temperature, d_args, /*pairwise_tree=*/true);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_body(slot, 0, 0, true, 0.0f, d_args, /*pairwise_tree=*/true);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        }
    } else {
        df_propose_body(slot, anchor_token, pos_anchor, greedy, temperature, nullptr, /*pairwise_tree=*/true);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_cand_ids_pin_, d_cand_ids_.ptr, (size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_p0_pin_,       d_p0_.ptr,       (size_t)kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_ptrans_pin_,   d_ptrans_.ptr,   (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// Batched Pairwise-DDTree DFlash-2 Propose across B <= 4 concurrent slots (M = B * 16 <= 64):
// Reads all 5.16 GiB BF16 DFlash-2 weights + 2.50 GiB BF16 lm_head ONCE, emitting per-slot pairwise tree probs!
void MuseEngine::df_propose_pairwise_batched(const int* slots, const int32_t* anchors, const int* pos_anchors,
                                             const bool* greedys, const float* temps, int B) {
    const int M = B * kDfBlock;
    for (int b = 0; b < B; ++b) {
        h_ids_pin_[b * kDfBlock + 0] = anchors[b];
        for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[b * kDfBlock + j] = kDfMaskToken;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
    auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* k_buf = k_buf_.as<__nv_bfloat16>();
    auto* v_buf = v_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* qkv_fused = qkvg_buf_.as<__nv_bfloat16>();

    constexpr int kDfQkvDim    = kDfQDim + 2 * kDfKVDim;
    constexpr int kConvCofDim  = 2 * 2 * kDfConvNGroups;
    const size_t  layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;

    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, M, df_embed_norm_, stream_);
    rmsnorm_bf16(x_res, weights_.df.layers[0].input_ln, x_nrm, M, kHidden, kDfRmsEps, stream_);

    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];

        bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, M, kConvCofDim, kHidden, stream_);
        for (int b = 0; b < B; ++b) {
            df_grouped_conv(x_nrm + (size_t)(b * kDfBlock) * kHidden,
                            c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                            dl.attn_conv.base_kernel,
                            c_tmp + (size_t)(b * kDfBlock) * kHidden, 0, kDfBlock, stream_);
        }

        nvfp4_linear(dl.qkv_proj, c_tmp, qkv_fused, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            __nv_bfloat16* qb = q_buf + (size_t)(b * kDfBlock) * kDfQDim;
            __nv_bfloat16* kb = k_buf + (size_t)(b * kDfBlock) * kDfKVDim;
            __nv_bfloat16* vb = v_buf + (size_t)(b * kDfBlock) * kDfKVDim;
            df_qkv_qk_norm_rope_fused(qkv_fused + (size_t)(b * kDfBlock) * kDfQkvDim,
                                      qb, kb, vb, dl.q_norm, dl.k_norm, pos_anchors[b], stream_);
            df_bidir_sliding_attn(qb, kb, vb,
                                  slot_df_k(s) + (size_t)l * layer_stride,
                                  slot_df_v(s) + (size_t)l * layer_stride,
                                  a_out + (size_t)(b * kDfBlock) * kDfQDim,
                                  split_o_.as<float>(), split_ml_.as<float>(),
                                  pos_anchors[b], kDfBlock, stream_);
        }

        nvfp4_linear(dl.o_proj, a_out, c_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        for (int b = 0; b < B; ++b) {
            df_grouped_conv_add_norm(c_tmp + (size_t)(b * kDfBlock) * kHidden,
                                     c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                                     dl.attn_conv.base_kernel,
                                     x_res + (size_t)(b * kDfBlock) * kHidden,
                                     dl.post_attn_ln,
                                     x_nrm + (size_t)(b * kDfBlock) * kHidden, kDfBlock, stream_);
        }

        bf16_linear(dl.mlp_conv.kernel_proj, x_nrm, c_cof, M, kConvCofDim, kHidden, stream_);
        for (int b = 0; b < B; ++b) {
            df_grouped_conv(x_nrm + (size_t)(b * kDfBlock) * kHidden,
                            c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                            dl.mlp_conv.base_kernel,
                            c_tmp + (size_t)(b * kDfBlock) * kHidden, 0, kDfBlock, stream_);
        }

        if (dl.mlp_gu.N > 0) {
            nvfp4_silu_gate_up_fused(dl.mlp_gu, c_tmp, m_mid, mlp_gu_tmp_.as<__nv_bfloat16>(), M,
                                     gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        } else {
            nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, mlp_gu_tmp_.as<__nv_bfloat16>(), M,
                               gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        }
        nvfp4_linear(dl.mlp_down, m_mid, c_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);

        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? weights_.df.layers[l + 1].input_ln : weights_.df.norm;
        for (int b = 0; b < B; ++b) {
            df_grouped_conv_add_norm(c_tmp + (size_t)(b * kDfBlock) * kHidden,
                                     c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                                     dl.mlp_conv.base_kernel,
                                     x_res + (size_t)(b * kDfBlock) * kHidden,
                                     next_nw,
                                     x_nrm + (size_t)(b * kDfBlock) * kHidden, kDfBlock, stream_);
        }
    }

    CUDA_CHECK(cudaMemcpy2DAsync(c_tmp, (size_t)kDfDrafts * kHidden * 2,
                                 x_nrm + kHidden, (size_t)kDfBlock * kHidden * 2,
                                 (size_t)kDfDrafts * kHidden * 2, (size_t)B,
                                 cudaMemcpyDeviceToDevice, stream_));

    const int n_draft_rows = B * kDfDrafts;
    nvfp4_lm_head_f32(weights_.lm_head, c_tmp, d_logits_.as<float>(), n_draft_rows,
                      gemm_scratch_.ptr, df_unary_transform_, stream_);
    topk16_rows_f32(d_logits_.as<float>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                    d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), n_draft_rows, kVocab, stream_);
    bf16_linear(weights_.df.sel_hidden_proj, c_tmp, df_sel_h_.as<__nv_bfloat16>(),
                n_draft_rows, kDfSelRank, kHidden, stream_);

    constexpr size_t kCandPerSlot   = (size_t)kDfDrafts * kDfSelTopK;
    constexpr size_t kPtransPerSlot = (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK;
    for (int b = 0; b < B; ++b) {
        df_selector_pairwise_probs(
            weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
            df_sel_h_.as<__nv_bfloat16>() + (size_t)(b * kDfDrafts) * kDfSelRank,
            d_cand_ids_.as<int32_t>()     + b * kCandPerSlot,
            d_unary_vals_.as<float>()     + b * kCandPerSlot,
            anchors[b], greedys[b], temps[b],
            d_p0_.as<float>()     + (size_t)b * kDfSelTopK,
            d_ptrans_.as<float>() + b * kPtransPerSlot,
            stream_, nullptr, nullptr, nullptr, df_pw_scale_);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_cand_ids_pin_, d_cand_ids_.ptr, (size_t)B * kCandPerSlot * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_p0_pin_,       d_p0_.ptr,       (size_t)B * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_ptrans_pin_,   d_ptrans_.ptr,   (size_t)B * kPtransPerSlot * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseEngine::df_propose(int slot, int32_t anchor_token, int pos_anchor,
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
        auto& exec = graphs_[slot].df;
        if (!exec) {
            df_propose_body(slot, anchor_token, pos_anchor, greedy, temperature, d_args);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_body(slot, 0, 0, true, 0.0f, d_args);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        }
    } else {
        df_propose_body(slot, anchor_token, pos_anchor, greedy, temperature, nullptr);
    }

    CUDA_CHECK(cudaMemcpyAsync(out_drafts, d_draft_out_.ptr, kDfDrafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (!greedy) {
        CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_cand_ids_.ptr, kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out_q_rows,   d_q_rows_.ptr,   kDfDrafts * kDfSelTopK * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// Batched Linear DFlash-2 Propose across B concurrent slots (M = B * 16 <= 64)
void MuseEngine::df_propose_batched(const int* slots, const int32_t* anchors, const int* pos_anchors,
                                    const bool* greedys, const float* temps, const float* uniforms_flat,
                                    int B, int32_t* out_drafts_flat, int32_t* out_cand_ids_flat, float* out_q_rows_flat) {
    const int M = B * kDfBlock;
    for (int b = 0; b < B; ++b) {
        h_ids_pin_[b * kDfBlock + 0] = anchors[b];
        for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[b * kDfBlock + j] = kDfMaskToken;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
    auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* k_buf = k_buf_.as<__nv_bfloat16>();
    auto* v_buf = v_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* qkv_fused = qkvg_buf_.as<__nv_bfloat16>();

    constexpr int kDfQkvDim    = kDfQDim + 2 * kDfKVDim; // 6144
    constexpr int kConvCofDim  = 2 * 2 * kDfConvNGroups;
    const size_t  layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;

    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, M, df_embed_norm_, stream_);
    rmsnorm_bf16(x_res, weights_.df.layers[0].input_ln, x_nrm, M, kHidden, kDfRmsEps, stream_);

    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];

        bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, M, kConvCofDim, kHidden, stream_);
        for (int b = 0; b < B; ++b) {
            df_grouped_conv(x_nrm + (size_t)(b * kDfBlock) * kHidden,
                            c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                            dl.attn_conv.base_kernel,
                            c_tmp + (size_t)(b * kDfBlock) * kHidden, 0, kDfBlock, stream_);
        }

        nvfp4_linear(dl.qkv_proj, c_tmp, qkv_fused, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            __nv_bfloat16* qb = q_buf + (size_t)(b * kDfBlock) * kDfQDim;
            __nv_bfloat16* kb = k_buf + (size_t)(b * kDfBlock) * kDfKVDim;
            __nv_bfloat16* vb = v_buf + (size_t)(b * kDfBlock) * kDfKVDim;
            df_qkv_qk_norm_rope_fused(qkv_fused + (size_t)(b * kDfBlock) * kDfQkvDim,
                                      qb, kb, vb, dl.q_norm, dl.k_norm, pos_anchors[b], stream_);
            df_bidir_sliding_attn(qb, kb, vb,
                                  slot_df_k(s) + (size_t)l * layer_stride,
                                  slot_df_v(s) + (size_t)l * layer_stride,
                                  a_out + (size_t)(b * kDfBlock) * kDfQDim,
                                  split_o_.as<float>(), split_ml_.as<float>(),
                                  pos_anchors[b], kDfBlock, stream_);
        }

        nvfp4_linear(dl.o_proj, a_out, c_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        for (int b = 0; b < B; ++b) {
            df_grouped_conv_add_norm(c_tmp + (size_t)(b * kDfBlock) * kHidden,
                                     c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                                     dl.attn_conv.base_kernel,
                                     x_res + (size_t)(b * kDfBlock) * kHidden,
                                     dl.post_attn_ln,
                                     x_nrm + (size_t)(b * kDfBlock) * kHidden, kDfBlock, stream_);
        }

        bf16_linear(dl.mlp_conv.kernel_proj, x_nrm, c_cof, M, kConvCofDim, kHidden, stream_);
        for (int b = 0; b < B; ++b) {
            df_grouped_conv(x_nrm + (size_t)(b * kDfBlock) * kHidden,
                            c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                            dl.mlp_conv.base_kernel,
                            c_tmp + (size_t)(b * kDfBlock) * kHidden, 0, kDfBlock, stream_);
        }

        if (dl.mlp_gu.N > 0) {
            nvfp4_silu_gate_up_fused(dl.mlp_gu, c_tmp, m_mid, mlp_gu_tmp_.as<__nv_bfloat16>(), M,
                                     gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        } else {
            nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, mlp_gu_tmp_.as<__nv_bfloat16>(), M,
                               gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        }
        nvfp4_linear(dl.mlp_down, m_mid, c_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);

        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? weights_.df.layers[l + 1].input_ln : weights_.df.norm;
        for (int b = 0; b < B; ++b) {
            df_grouped_conv_add_norm(c_tmp + (size_t)(b * kDfBlock) * kHidden,
                                     c_cof + (size_t)(b * kDfBlock) * kConvCofDim,
                                     dl.mlp_conv.base_kernel,
                                     x_res + (size_t)(b * kDfBlock) * kHidden,
                                     next_nw,
                                     x_nrm + (size_t)(b * kDfBlock) * kHidden, kDfBlock, stream_);
        }
    }

    CUDA_CHECK(cudaMemcpy2DAsync(c_tmp, (size_t)kDfDrafts * kHidden * 2,
                                 x_nrm + kHidden, (size_t)kDfBlock * kHidden * 2,
                                 (size_t)kDfDrafts * kHidden * 2, (size_t)B,
                                 cudaMemcpyDeviceToDevice, stream_));

    nvfp4_lm_head_f32(weights_.lm_head, c_tmp, d_logits_.as<float>(), B * kDfDrafts,
                      gemm_scratch_.ptr, df_unary_transform_, stream_);
    bf16_linear(weights_.df.sel_hidden_proj, c_tmp, df_sel_h_.as<__nv_bfloat16>(),
                B * kDfDrafts, kDfSelRank, kHidden, stream_);

    for (int b = 0; b < B; ++b) {
        const float* logits_b = d_logits_.as<float>() + (size_t)(b * kDfDrafts) * kVocab;
        const __nv_bfloat16* sel_b = df_sel_h_.as<__nv_bfloat16>() + (size_t)(b * kDfDrafts) * kDfSelRank;
        topk16_rows_f32(logits_b, d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                        d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), kDfDrafts, kVocab, stream_);
        if (!greedys[b]) {
            CUDA_CHECK(cudaMemcpyAsync(d_uniforms_.ptr, uniforms_flat + b * kDfDrafts,
                                       kDfDrafts * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }
        df_selector_walk(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                         sel_b, d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                         anchors[b], greedys[b], temps[b], d_uniforms_.as<float>(),
                         d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(), stream_,
                         nullptr, nullptr, nullptr, df_pw_scale_);
        CUDA_CHECK(cudaMemcpyAsync(out_drafts_flat + b * kDfDrafts, d_draft_out_.ptr,
                                   kDfDrafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        if (!greedys[b]) {
            CUDA_CHECK(cudaMemcpyAsync(out_cand_ids_flat + b * kDfDrafts * kDfSelTopK, d_cand_ids_.ptr,
                                       kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(out_q_rows_flat + b * kDfDrafts * kDfSelTopK, d_q_rows_.ptr,
                                       kDfDrafts * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// ============================================================================
// Exact Zero-Stall GPU Top-K (K <= 256) Stochastic Distribution & Sampling
// ============================================================================

void MuseEngine::compute_sparse_probs_from_topk(const int32_t* ids, const float* vals, int k,
                                                float temp, float top_p, SparseProbDist& out) {
    out.n = 0;
    if (k <= 0) return;
    k = std::min(k, SparseProbDist::kMaxK);
    if (temp <= 0.0f) {
        out.n = 1;
        out.id[0] = ids[0];
        out.p[0]  = 1.0f;
        return;
    }
    const double inv_t = 1.0 / static_cast<double>(temp);
    const double mx    = static_cast<double>(vals[0]);
    double ws[SparseProbDist::kMaxK];
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        double w = std::exp((static_cast<double>(vals[i]) - mx) * inv_t);
        ws[i] = w;
        sum  += w;
    }
    if (sum <= 0.0) {
        out.n = 1;
        out.id[0] = ids[0];
        out.p[0]  = 1.0f;
        return;
    }
    for (int i = 0; i < k; ++i) ws[i] /= sum;

    int keep = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += ws[i];
            if (cum >= static_cast<double>(top_p)) { keep = i + 1; break; }
        }
    }
    double norm = 0.0;
    for (int i = 0; i < keep; ++i) norm += ws[i];
    if (norm <= 0.0) {
        out.n = 1;
        out.id[0] = ids[0];
        out.p[0]  = 1.0f;
        return;
    }

    std::pair<int32_t, float> tmp[SparseProbDist::kMaxK];
    for (int i = 0; i < keep; ++i) {
        tmp[i] = {ids[i], static_cast<float>(ws[i] / norm)};
    }
    // Sort by ascending token ID so inverse-CDF walk matches full-vocab [0..kVocab) 0-bit identically!
    std::sort(tmp, tmp + keep, [](const auto& a, const auto& b) { return a.first < b.first; });
    out.n = keep;
    for (int i = 0; i < keep; ++i) {
        out.id[i] = tmp[i].first;
        out.p[i]  = tmp[i].second;
    }
}

int32_t MuseEngine::sample_one_from_topk(const int32_t* ids, const float* vals, int k,
                                         float temp, float top_p, uint64_t& rng) {
    if (k <= 0) return 0;
    if (temp <= 0.0f) return ids[0];
    SparseProbDist dist;
    compute_sparse_probs_from_topk(ids, vals, k, temp, top_p, dist);
    const float u = rand_u01(rng);
    float acc = 0.0f;
    int32_t last_nz = dist.id[0];
    for (int i = 0; i < dist.n; ++i) {
        const float p = dist.p[i];
        if (p > 0.0f) {
            last_nz = dist.id[i];
            acc += p;
            if (u < acc) return dist.id[i];
        }
    }
    return last_nz;
}

void MuseEngine::compute_probs(const float* logits, float temp, float top_p, int top_k,
                               std::vector<float>& probs) {
    if (h_probs_.size() < kVocab) h_probs_.resize(kVocab);
    probs.assign(kVocab, 0.0f);
    if (temp <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < kVocab; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        probs[best] = 1.0f;
        return;
    }
    const float inv_t = 1.0f / temp;
    float mx = -1e30f;
    for (int i = 0; i < kVocab; ++i) if (logits[i] > mx) mx = logits[i];

    int k = (top_k > 0 && top_k < kVocab) ? top_k : 256;
    static thread_local std::vector<std::pair<float, int>> cand;
    cand.resize(kVocab);
    for (int i = 0; i < kVocab; ++i) cand[i] = {logits[i], i};
    if (k < kVocab) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    double sum = 0.0;
    std::vector<double> ws(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        double w = std::exp((double)(cand[i].first - mx) * inv_t);
        ws[i] = w;
        sum += w;
    }
    if (sum <= 0.0) { probs[cand[0].second] = 1.0f; return; }
    for (double& w : ws) w /= sum;

    double cum = 0.0;
    size_t keep = cand.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += ws[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
    }
    double norm = 0.0;
    for (size_t i = 0; i < keep; ++i) norm += ws[i];
    for (size_t i = 0; i < keep; ++i) probs[cand[i].second] = (float)(ws[i] / norm);
}

int32_t MuseEngine::sample_one(const float* logits, float temp, float top_p, int top_k, uint64_t& rng) {
    if (temp <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < kVocab; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    compute_probs(logits, temp, top_p, top_k, h_probs_);
    float u = rand_u01(rng);
    float acc = 0.0f;
    int32_t last_nz = 0;
    for (int i = 0; i < kVocab; ++i) {
        float p = h_probs_[i];
        if (p > 0.0f) {
            last_nz = i;
            acc += p;
            if (u < acc) return i;
        }
    }
    return last_nz;
}

// ============================================================================
// Live Lock-Light Web UI Telemetry Snapshot
// ============================================================================

MuseTelemetry MuseEngine::telemetry() const {
    MuseTelemetry tel;
    tel.slots.resize(static_cast<size_t>(max_slots_));
    tel.gpu_vram_kv      = static_cast<uint64_t>(kv_bytes_);
    tel.gpu_vram_weights = static_cast<uint64_t>(weight_vram_bytes());

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        tel.gpu_mem_total = static_cast<uint64_t>(total_b);
        tel.gpu_mem_used  = static_cast<uint64_t>(total_b > free_b ? (total_b - free_b) : 0);
    }

    std::shared_ptr<ActiveReq> snap_reqs[kMaxSlots];
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        for (int s = 0; s < max_slots_; ++s) {
            snap_reqs[s] = slots_[s].req;
        }
        tel.queue.reserve(pending_queue_.size());
        for (const auto& qr : pending_queue_) {
            MuseQueuedSnapshot q;
            q.api           = qr->params.api;
            q.path          = qr->params.path;
            q.prompt_tokens = static_cast<int32_t>(qr->prompt_ids.size());
            q.waited_s      = std::max(0.0, std::chrono::duration<double>(now - qr->t_submit).count());
            tel.queue.push_back(std::move(q));
        }
    }

    bool any_prefill = false;
    bool any_decode  = false;
    double sum_dec_tps = 0.0;
    double best_pf_tps = 0.0;

    for (int s = 0; s < max_slots_; ++s) {
        MuseSlotSnapshot ss;
        ss.id    = s;
        ss.n_ctx = max_ctx_;
        const auto& r = snap_reqs[s];
        if (!r) {
            ss.is_processing = false;
            ss.state         = "idle";
            ss.ctx_used      = slots_[s].cached_len.load(std::memory_order_relaxed);
            tel.slots[static_cast<size_t>(s)] = std::move(ss);
            continue;
        }
        const int stg = r->live_stage.load(std::memory_order_acquire);
        ss.is_processing = (stg == 1 || stg == 2);
        ss.state         = (stg == 1) ? "prefill" : ((stg == 2) ? "decode" : "idle");
        ss.api           = r->params.api;
        ss.path          = r->params.path;
        ss.prompt_tokens = static_cast<int32_t>(r->prompt_ids.size());
        ss.reused        = r->live_cached.load(std::memory_order_relaxed);
        ss.prefill_done  = r->live_pf_done.load(std::memory_order_relaxed);
        ss.generated     = r->live_gen.load(std::memory_order_relaxed);
        ss.max_tokens    = r->params.max_tokens;
        ss.ctx_used      = r->live_ctx.load(std::memory_order_relaxed);
        ss.started       = r->live_started_epoch.load(std::memory_order_relaxed);

        const int64_t ttft_us = r->live_ttft_us.load(std::memory_order_relaxed);
        const int64_t pf_us   = r->live_pf_us.load(std::memory_order_relaxed);
        const int64_t dec_us  = r->live_dec_us.load(std::memory_order_relaxed);
        if (ttft_us >= 0) ss.ttft_s = static_cast<double>(ttft_us) * 1e-6;
        if (pf_us >= 0)   ss.prompt_ms = static_cast<double>(pf_us) * 1e-3;

        if (stg == 1) {
            any_prefill = true;
            const int32_t comp_pf = std::max(0, ss.prefill_done - ss.reused);
            const double el_s = std::max(1e-3, std::chrono::duration<double>(now - r->t_pf0).count());
            if (comp_pf > 0) best_pf_tps = std::max(best_pf_tps, static_cast<double>(comp_pf) / el_s);
        } else if (stg == 2) {
            any_decode = true;
            const double dec_s = (dec_us > 0)
                ? (static_cast<double>(dec_us) * 1e-6)
                : std::max(1e-3, std::chrono::duration<double>(now - r->t_dec0).count());
            if (ss.generated > 1 && dec_s > 1e-4) {
                ss.tok_s = static_cast<double>(ss.generated - 1) / dec_s;
            }
            sum_dec_tps += ss.tok_s;
        }
        const int steps = r->live_steps.load(std::memory_order_relaxed);
        const int acc   = r->live_acc.load(std::memory_order_relaxed);
        ss.verify_steps = steps;
        if (steps > 0 && acc > 0) {
            ss.draft_len       = static_cast<double>(acc) / static_cast<double>(steps);
            ss.drafts_offered  = static_cast<int64_t>(steps) * kDfDrafts;
            ss.drafts_accepted = std::max<int64_t>(0, static_cast<int64_t>(acc) - steps);
        }
        tel.slots[static_cast<size_t>(s)] = std::move(ss);
    }

    if (any_decode) {
        tel.live_state = "generating";
        tel.live_tok_s = sum_dec_tps;
        tel.gpu_util_pct = 98.0;
    } else if (any_prefill) {
        tel.live_state = "reading";
        tel.live_prefill_tok_s = best_pf_tps;
        tel.gpu_util_pct = 99.0;
    } else {
        tel.live_state = "idle";
        tel.gpu_util_pct = 0.0;
    }
    if (any_prefill && best_pf_tps > 0.0) {
        tel.live_prefill_tok_s = best_pf_tps;
    }
    return tel;
}

// ============================================================================
// Multi-Slot Concurrent Scheduler & Public Thread-Safe generate()
// ============================================================================

std::vector<int32_t> MuseEngine::generate(const std::vector<int32_t>& prompt_ids,
                                          const GenParams& params,
                                          GenStats& stats,
                                          std::function<bool(int32_t)> on_token,
                                          const std::vector<PreprocessedImage>* images) {
    stats = GenStats{};
    stats.prompt_tokens = static_cast<int>(prompt_ids.size());
    if (prompt_ids.empty() || params.max_tokens <= 0) return {};
    if ((int)prompt_ids.size() + params.max_tokens + kDfBlock > max_ctx_) {
        stats.finish_reason = "length";
        return {};
    }

    auto req = std::make_shared<ActiveReq>();
    req->prompt_ids = prompt_ids;
    req->params     = params;
    req->t_submit   = std::chrono::steady_clock::now();
    req->stats.prompt_tokens = (int)prompt_ids.size();
    if (images && !images->empty()) {
        req->images = *images;
        uint64_t h = 14695981039346656037ULL;
        for (const auto& img : req->images) {
            h ^= img.hash;
            h *= 1099511628211ULL;
        }
        req->vision_hash = h;
    }

    active_req_count_.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        pending_queue_.push_back(req);
    }
    worker_cv_.notify_one();

    // Stream tokens on caller thread as soon as GPU worker emits them!
    while (true) {
        std::deque<int32_t> batch;
        bool is_done = false;
        {
            std::unique_lock<std::mutex> lk(req->mu);
            req->cv.wait(lk, [&] { return !req->pending_toks.empty() || req->done; });
            batch.swap(req->pending_toks);
            is_done = req->done;
        }
        for (int32_t tok : batch) {
            if (on_token && !on_token(tok)) {
                req->cancelled.store(true, std::memory_order_relaxed);
                worker_cv_.notify_one();
                std::unique_lock<std::mutex> lk(req->mu);
                req->cv.wait(lk, [&] { return req->done; });
                is_done = true;
                break;
            }
        }
        if (is_done) break;
    }

    active_req_count_.fetch_sub(1, std::memory_order_relaxed);
    stats = req->stats;
    return req->out_tokens;
}

void MuseEngine::release_slot(int s, const std::string& reason) {
    auto& sl = slots_[s];
    if (!sl.req) return;
    auto r = sl.req;
    wait_all_df_async();
    r->vis_buf.free();
    if (r->stage == ActiveReq::Stage::Prefill) {
        sl.cached_ids.clear();
        sl.cached_len.store(0, std::memory_order_relaxed);
        sl.cached_vision_hash = 0;
        sl.df_cached_valid = false;
    } else if (r->stage == ActiveReq::Stage::Decode) {
        auto t_dec1 = std::chrono::steady_clock::now();
        r->stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - r->t_dec0).count();
    }
    sl.cached_len.store(static_cast<int>(sl.cached_ids.size()), std::memory_order_relaxed);
    sl.last_used_tick = ++lru_tick_;
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        sl.req.reset();
    }
    r->mark_done(reason);
}

void MuseEngine::admit_queued_requests() {
    const int max_rollback = std::min(kSwaRingCap - kSwaWindow, kDfRingCap - kDfWindow);

    while (true) {
        int idle_cnt = 0;
        for (int s = 0; s < max_slots_; ++s) if (!slots_[s].req) ++idle_cnt;
        if (idle_cnt == 0) break;

        std::shared_ptr<ActiveReq> r;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (pending_queue_.empty()) break;
            r = pending_queue_.front();
            pending_queue_.pop_front();
        }
        if (r->cancelled.load(std::memory_order_relaxed)) {
            r->mark_done("cancelled");
            continue;
        }

        const int plen    = (int)r->prompt_ids.size();
        const bool use_df = r->params.use_dflash && weights_.df.loaded;
        const bool greedy = (r->params.temperature <= 0.0f);
        const float eff_abl = has_subspace()
            ? ((r->params.ablate_alpha >= 0.0f) ? r->params.ablate_alpha : ablate_alpha_)
            : 0.0f;

        // 1) Pick best idle GPU slot: highest valid prefix match first, else LRU idle slot!
        int chosen_slot = -1;
        int best_hit    = 0;
        uint64_t oldest_tick = UINT64_MAX;
        int lru_slot = -1;

        for (int s = 0; s < max_slots_; ++s) {
            if (slots_[s].req) continue;
            auto& sl = slots_[s];
            if (sl.last_used_tick < oldest_tick) {
                oldest_tick = sl.last_used_tick;
                lru_slot = s;
            }
            if (sl.cached_ids.empty()) continue;
            if (std::fabs(sl.cached_ablate_alpha - eff_abl) > 1e-6f) continue;
            if (use_df && !sl.df_cached_valid) continue;

            const int clen = (int)sl.cached_ids.size();
            const int lim  = std::min(clen, plen - 1);
            int p = 0;
            while (p < lim && sl.cached_ids[p] == r->prompt_ids[p]) ++p;
            if (sl.cached_vision_hash != r->vision_hash) {
                for (int k = 0; k < p; ++k) {
                    if (sl.cached_ids[k] == kTokPatch) { p = k; break; }
                }
            }
            if (p > best_hit && (clen - p) <= max_rollback) {
                best_hit = p;
                chosen_slot = s;
            }
        }
        if (chosen_slot < 0) chosen_slot = lru_slot;
        auto& sl = slots_[chosen_slot];

        int prefix_hit = best_hit;
        // 2) If GPU slot didn't hit prefix: archive evicted LRU slot to L3 NVMe, then probe L3 NVMe!
        if (prefix_hit == 0 && disk_kv_.enabled()) {
            if (sl.cached_ids.size() >= 1024) {
                disk_kv_.save_slot(sl.cached_ids, sl.cached_vision_hash, sl.cached_ablate_alpha,
                                   sl.df_cached_valid, max_ctx_,
                                   slot_full_k(chosen_slot), slot_full_v(chosen_slot),
                                   slot_swa_k(chosen_slot),  slot_swa_v(chosen_slot),
                                   weights_.df.loaded ? slot_df_k(chosen_slot) : nullptr,
                                   weights_.df.loaded ? slot_df_v(chosen_slot) : nullptr,
                                   stream_, ++lru_tick_);
            }
            int l3_hit_len = 0;
            int l3_idx = disk_kv_.find_best_match(r->prompt_ids, r->vision_hash, eff_abl, use_df, &l3_hit_len);
            if (l3_idx >= 0 && l3_hit_len > 0) {
                if (disk_kv_.load_entry(l3_idx, max_ctx_,
                                        slot_full_k(chosen_slot), slot_full_v(chosen_slot),
                                        slot_swa_k(chosen_slot),  slot_swa_v(chosen_slot),
                                        weights_.df.loaded ? slot_df_k(chosen_slot) : nullptr,
                                        weights_.df.loaded ? slot_df_v(chosen_slot) : nullptr,
                                        sl.cached_ids, sl.cached_vision_hash, sl.cached_ablate_alpha,
                                        sl.df_cached_valid, stream_, ++lru_tick_)) {
                    prefix_hit = l3_hit_len;
                    r->stats.l3_hit = true;
                    sl.cached_len.store(static_cast<int>(sl.cached_ids.size()), std::memory_order_relaxed);
                }
            }
        }

        // 3) Encode images on GPU BEFORE mutating slot cache metadata so vision failure leaves slot clean!
        if (!r->images.empty()) {
            bool need_vis = false;
            for (int i = prefix_hit; i < plen; ++i) {
                if (r->prompt_ids[i] == kTokPatch) { need_vis = true; break; }
            }
            if (need_vis) {
                wait_all_df_async();
                auto tv0 = std::chrono::steady_clock::now();
                std::string verr;
                if (!vision_.encode(r->images, r->vis_buf, r->vis_total_tokens, stream_, verr,
                                    mlp_gu_tmp_.ptr, mlp_gu_tmp_.bytes,
                                    gemm_scratch_.ptr, gemm_scratch_.bytes)) {
                    fprintf(stderr, "[MuseEngine] Vision encode error: %s\n", verr.c_str());
                    r->vis_buf.free();
                    r->slot = -1;
                    r->stats.error_msg = verr;
                    r->mark_done("error");
                    continue;
                }
                r->stats.vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                r->prompt_vis_row.assign(plen, -1);
                int vcur = 0;
                for (int i = 0; i < plen; ++i) {
                    if (r->prompt_ids[i] == kTokPatch && vcur < r->vis_total_tokens) {
                        r->prompt_vis_row[i] = vcur++;
                    }
                }
            }
        }

        if (prefix_hit == 0) {
            sl.df_cached_valid = use_df;
            sl.cached_ablate_alpha = eff_abl;
        } else if (!use_df) {
            sl.df_cached_valid = false;
        }

        r->slot        = chosen_slot;
        r->prefill_off = prefix_hit;
        r->cur_pos     = plen;
        r->rng         = r->params.seed ? r->params.seed : 0x9E3779B97F4A7C15ULL;
        r->eff_abl     = eff_abl;
        r->use_df      = use_df;
        r->greedy      = greedy;
        r->stats.slot_id       = chosen_slot;
        r->stats.cached_tokens = prefix_hit;
        r->t_pf0       = std::chrono::steady_clock::now();

        r->live_started_epoch.store(now_epoch_sec(), std::memory_order_relaxed);
        r->live_cached.store(prefix_hit, std::memory_order_relaxed);
        r->live_pf_done.store(prefix_hit, std::memory_order_relaxed);
        r->live_ctx.store(prefix_hit, std::memory_order_relaxed);
        r->live_stage.store(1, std::memory_order_release);

        r->stage = ActiveReq::Stage::Prefill;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            sl.req = r;
        }
    }
}

void MuseEngine::step_prefill(int s, bool decode_waiting) {
    auto& sl = slots_[s];
    auto  r  = sl.req;
    if (!r || r->stage != ActiveReq::Stage::Prefill) return;
    if (r->cancelled.load(std::memory_order_relaxed)) {
        release_slot(s, "cancelled");
        return;
    }

    // Wait for any in-flight async DFlash-2 ingestion on df_stream_ before overwriting shared aux_concat_/df_ctx_proj_
    wait_all_df_async();

    const int plen  = (int)r->prompt_ids.size();
    const int off   = r->prefill_off;
    const int rem   = plen - off;
    const int chunk = decode_waiting ? std::min(prefill_chunk_, 2048) : ((rem <= kMaxChunk) ? rem : prefill_chunk_);
    const int n     = std::min(chunk, rem);
    const bool is_last = (off + n == plen);
    const int df_keep_from = std::max(0, plen - kDfWindow);
    const bool need_df = r->use_df && (off + n > df_keep_from);
    const int aux_off  = need_df ? std::max(0, df_keep_from - off) : n;
    bool df_weights_async_safe = (weights_.df.fc.fmt == WeightFormat::BF16 || weights_.df.fc.bf16_cache != nullptr);
    for (int l = 0; l < kDfLayers && df_weights_async_safe; ++l) {
        df_weights_async_safe = (weights_.df.layers[l].kv_proj.fmt == WeightFormat::BF16 ||
                                 weights_.df.layers[l].kv_proj.bf16_cache != nullptr);
    }
    const bool can_async_df = r->use_df && df_stream_ && !decode_waiting &&
                              df_weights_async_safe && (df_gemm_scratch_.ptr != nullptr);
    const bool overlap_df = is_last && need_df && can_async_df && (n <= 64);

    const __nv_bfloat16* d_vis = nullptr;
    const int32_t*       h_vmap = nullptr;
    if (r->vis_buf.ptr && !r->prompt_vis_row.empty()) {
        for (int i = 0; i < n; ++i) {
            if (r->prompt_vis_row[off + i] >= 0) {
                d_vis  = r->vis_buf.as<__nv_bfloat16>();
                h_vmap = r->prompt_vis_row.data() + off;
                break;
            }
        }
    }

    forward_target(s, r->prompt_ids.data() + off, n, off, need_df, is_last ? 1 : 0, aux_off,
                   is_last && r->greedy, overlap_df ? ev_aux_ready_ : nullptr, r->eff_abl,
                   d_vis, h_vmap);

    if (need_df) {
        if (overlap_df) {
            CUDA_CHECK(cudaStreamWaitEvent(df_stream_, ev_aux_ready_, 0));
            df_ingest_ctx(s, n - aux_off, off + aux_off, df_stream_);
            CUDA_CHECK(cudaEventRecord(ev_df_ready_, df_stream_));
            r->df_async_pend = true;
        } else {
            df_ingest_ctx(s, n - aux_off, off + aux_off, stream_);
        }
    }

    r->prefill_off = off + n;
    r->live_pf_done.store(r->prefill_off, std::memory_order_relaxed);
    r->live_ctx.store(r->prefill_off, std::memory_order_relaxed);
    if (!is_last) return;

    // Sample first generated token from prefill tail (GPU Top-K when K <= 256 -> 0 800KB D2H!)
    int32_t cur_tok = 0;
    if (r->greedy) {
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = h_argmax_pin_[0];
    } else if (can_gpu_topk(r->params.top_k)) {
        const int k = eff_top_k(r->params.top_k);
        topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                          d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), 1, kVocab, k, stream_);
        CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,  (size_t)k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr, (size_t)k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = sample_one_from_topk(h_samp_ids_pin_, h_samp_vals_pin_, k, r->params.temperature, r->params.top_p, r->rng);
    } else {
        if (h_logits_.size() < kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = sample_one(h_logits_.data(), r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    r->stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - r->t_pf0).count();
    r->live_pf_us.store(static_cast<int64_t>(r->stats.prefill_ms * 1000.0), std::memory_order_relaxed);
    r->live_ttft_us.store(std::chrono::duration_cast<std::chrono::microseconds>(t_pf1 - r->t_submit).count(),
                          std::memory_order_relaxed);

    sl.cached_ids.assign(r->prompt_ids.begin(), r->prompt_ids.end());
    sl.cached_len.store(plen, std::memory_order_relaxed);
    sl.cached_vision_hash  = r->vision_hash;
    sl.cached_ablate_alpha = r->eff_abl;
    r->vis_buf.free();

    r->cur_tok = cur_tok;
    r->cur_pos = plen;
    r->stats.completion_tokens = 1;
    r->live_gen.store(1, std::memory_order_relaxed);
    r->push_token(cur_tok);

    if (r->is_stop(cur_tok) || r->params.max_tokens == 1) {
        release_slot(s, r->is_stop(cur_tok) ? "stop" : "length");
        return;
    }
    r->stage  = ActiveReq::Stage::Decode;
    r->t_dec0 = std::chrono::steady_clock::now();
    r->live_stage.store(2, std::memory_order_release);
    if (r->use_df && use_ddtree_ && tree_use_suffix_) {
        sl.suffix_idx.init_from_prompt(r->prompt_ids.data(), plen);
        sl.suffix_idx.append(&cur_tok, 1);
        sl.lookup_model.reset();
        r->suffix_inited = true;
    }
}

void MuseEngine::step_decode_solo(int s) {
    auto& sl = slots_[s];
    auto  r  = sl.req;
    if (!r || r->stage != ActiveReq::Stage::Decode) return;
    if (r->cancelled.load(std::memory_order_relaxed)) { release_slot(s, "cancelled"); return; }
    wait_all_df_async();

    if (r->stats.completion_tokens >= r->params.max_tokens || r->cur_pos + 1 >= max_ctx_) {
        release_slot(s, "length");
        return;
    }

    auto update_live_dec = [&]() {
        sl.cached_len.store(static_cast<int>(sl.cached_ids.size()), std::memory_order_relaxed);
        r->live_ctx.store(r->cur_pos, std::memory_order_relaxed);
        r->live_gen.store(r->stats.completion_tokens, std::memory_order_relaxed);
        r->live_steps.store(r->stats.spec_steps, std::memory_order_relaxed);
        r->live_acc.store(r->stats.spec_accepted, std::memory_order_relaxed);
        r->live_dec_us.store(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - r->t_dec0).count(), std::memory_order_relaxed);
    };

    if (!r->use_df || r->cur_pos + kDfBlock >= max_ctx_) {
        forward_target(s, &r->cur_tok, 1, r->cur_pos, false, 1, 0, r->greedy, nullptr, r->eff_abl);
        sl.cached_ids.push_back(r->cur_tok);
        ++r->cur_pos;
        int32_t next_tok = 0;
        if (r->greedy) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            next_tok = h_argmax_pin_[0];
        } else if (can_gpu_topk(r->params.top_k)) {
            const int k = eff_top_k(r->params.top_k);
            topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                              d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), 1, kVocab, k, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,  (size_t)k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr, (size_t)k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            next_tok = sample_one_from_topk(h_samp_ids_pin_, h_samp_vals_pin_, k, r->params.temperature, r->params.top_p, r->rng);
        } else {
            if (h_logits_.size() < kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
            CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            next_tok = sample_one(h_logits_.data(), r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
        }
        r->cur_tok = next_tok;
        ++r->stats.completion_tokens;
        update_live_dec();
        r->push_token(next_tok);
        if (r->is_stop(next_tok)) { release_slot(s, "stop"); return; }
        if (r->stats.completion_tokens >= r->params.max_tokens) { release_slot(s, "length"); return; }
        return;
    }

    if (use_ddtree_) {
        df_propose_pairwise(s, r->cur_tok, r->cur_pos, r->greedy, r->params.temperature);
        const int ctx_rem = max_ctx_ - r->cur_pos - 2;
        const int step_max_n = std::min(tree_max_n_, std::min(kMaxTreeNodes, ctx_rem));
        if (step_max_n < 16) { release_slot(s, "length"); return; }

        MuseTreePlan df_plan, fused_plan;
        LookupTraceMeta trace;
        build_pairwise_ddtree(r->cur_tok, h_cand_ids_pin_, h_p0_pin_, h_ptrans_pin_,
                              step_max_n, std::min(kTreeDfDrafts, ctx_rem), df_plan);
        const MuseTreePlan* plan_ptr = &df_plan;
        if (tree_use_suffix_ && r->suffix_inited) {
            const int max_d = std::min(kMaxTreeDepth, std::min(step_max_n - 1, ctx_rem));
            fuse_suffix_into_muse_tree(df_plan, sl.suffix_idx, sl.lookup_model,
                                       step_max_n, max_d, fused_plan, trace);
            plan_ptr = &fused_plan;
        }
        int active_n = step_max_n;
        if (tree_dynamic_ && step_max_n >= 32) {
            // 262K-context-aware dynamic tree width: adds exact 3-stage 2Q Full-Attn KV scan cost!
            const float ctx_frac = static_cast<float>(r->cur_pos) / 262144.0f;
            active_n = pick_muse_tree_width(*plan_ptr, step_max_n,
                                            tree_cost16_ms_ + 6.40f * ctx_frac,
                                            tree_cost32_ms_ + 9.50f * ctx_frac,
                                            tree_cost48_ms_ + 12.80f * ctx_frac);
        } else if (step_max_n >= 48) active_n = 48;
        else if (step_max_n >= 32)   active_n = 32;
        else                         active_n = 16;
        const int eval_n = std::min(plan_ptr->n_nodes, active_n);

        forward_target_tree(s, *plan_ptr, active_n, r->cur_pos, r->greedy, r->eff_abl);

        TreeVerifyResult vr{};
        if (r->greedy) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)eval_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            vr = verify_tree_greedy(*plan_ptr, eval_n, h_argmax_pin_);
        } else if (can_gpu_topk(r->params.top_k)) {
            const int k = eff_top_k(r->params.top_k);
            topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                              d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), eval_n, kVocab, k, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,  (size_t)eval_n * k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr, (size_t)eval_n * k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto fetch_sparse = [&](int node_idx, SparseProbDist& dist) {
                compute_sparse_probs_from_topk(h_samp_ids_pin_  + (size_t)node_idx * k,
                                               h_samp_vals_pin_ + (size_t)node_idx * k,
                                               k, r->params.temperature, r->params.top_p, dist);
            };
            vr = verify_tree_stochastic_sparse(*plan_ptr, eval_n, fetch_sparse,
                                               [&]() { return rand_u01(r->rng); });
        } else {
            if (h_logits_.size() < kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto fetch_probs = [&](int node_idx, std::vector<float>& probs) {
                CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(),
                                           d_logits_.as<float>() + (size_t)node_idx * kVocab,
                                           (size_t)kVocab * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                compute_probs(h_logits_.data(), r->params.temperature, r->params.top_p, r->params.top_k, probs);
            };
            vr = verify_tree_stochastic(*plan_ptr, eval_n, kVocab, fetch_probs,
                                        [&]() { return rand_u01(r->rng); }, h_probs_);
        }

        if (tree_use_suffix_ && r->suffix_inited && trace.active) {
            int chain_acc = 0;
            while (chain_acc < vr.n_accept && chain_acc < trace.chain_len &&
                   vr.accept_toks[chain_acc] == trace.chain[chain_acc]) ++chain_acc;
            if (chain_acc == vr.n_accept && chain_acc < trace.chain_len &&
                vr.bonus_tok == trace.chain[chain_acc]) ++chain_acc;
            sl.lookup_model.observe(trace.match_len, trace.agree, trace.chain_len, chain_acc);
        }

        const int n_commit = vr.n_accept + 1;
        bool need_compact = false;
        for (int d = 0; d < n_commit; ++d) if (vr.accept_nodes[d] != d) { need_compact = true; break; }
        if (need_compact) {
            std::memcpy(h_accept_idx_pin_, vr.accept_nodes, (size_t)n_commit * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(d_accept_idx_.ptr, h_accept_idx_pin_, (size_t)n_commit * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            compact_tree_kv_and_aux(slot_swa_k(s), slot_swa_v(s), slot_full_k(s), slot_full_v(s),
                                    aux_concat_.as<__nv_bfloat16>(), d_accept_idx_.as<int32_t>(),
                                    r->cur_pos, n_commit, max_ctx_, stream_);
        }
        df_ingest_ctx(s, n_commit, r->cur_pos);
        sl.cached_ids.push_back(r->cur_tok);
        for (int i = 0; i < vr.n_accept; ++i) sl.cached_ids.push_back(vr.accept_toks[i]);
        r->cur_pos += n_commit;
        ++r->stats.spec_steps;
        r->stats.spec_accepted += n_commit;

        for (int i = 0; i < vr.n_accept; ++i) {
            if (r->stats.completion_tokens >= r->params.max_tokens) { update_live_dec(); release_slot(s, "length"); return; }
            int32_t tok = vr.accept_toks[i];
            ++r->stats.completion_tokens;
            r->push_token(tok);
            if (r->is_stop(tok)) { update_live_dec(); release_slot(s, "stop"); return; }
        }
        if (r->stats.completion_tokens >= r->params.max_tokens) { update_live_dec(); release_slot(s, "length"); return; }
        ++r->stats.completion_tokens;
        update_live_dec();
        r->push_token(vr.bonus_tok);
        if (r->is_stop(vr.bonus_tok)) { release_slot(s, "stop"); return; }
        if (r->stats.completion_tokens >= r->params.max_tokens) { release_slot(s, "length"); return; }

        if (tree_use_suffix_ && r->suffix_inited) {
            if (vr.n_accept > 0) sl.suffix_idx.append(vr.accept_toks, vr.n_accept);
            sl.suffix_idx.append(&vr.bonus_tok, 1);
        }
        r->cur_tok = vr.bonus_tok;
    } else {
        // Linear DFlash-2 solo step
        int32_t drafts[kDfDrafts], cand_ids[kDfDrafts * kDfSelTopK], verify_blk[kDfBlock];
        float   q_rows[kDfDrafts * kDfSelTopK], uniforms[kDfDrafts];
        for (int e = 0; e < kDfDrafts; ++e) uniforms[e] = rand_u01(r->rng);
        df_propose(s, r->cur_tok, r->cur_pos, r->greedy, r->params.temperature, uniforms, drafts, cand_ids, q_rows);
        verify_blk[0] = r->cur_tok;
        for (int e = 0; e < kDfDrafts; ++e) verify_blk[e + 1] = drafts[e];

        forward_target(s, verify_blk, kDfBlock, r->cur_pos, true, kDfBlock, 0, r->greedy, nullptr, r->eff_abl);

        int n_acc = 0;
        int32_t bonus_tok = 0;
        if (r->greedy) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, kDfBlock * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int e = 0; e < kDfDrafts; ++e) {
                if (h_argmax_pin_[e] == drafts[e]) ++n_acc;
                else { bonus_tok = h_argmax_pin_[e]; goto solo_lin_done; }
            }
            bonus_tok = h_argmax_pin_[kDfDrafts];
        } else if (can_gpu_topk(r->params.top_k)) {
            const int k = eff_top_k(r->params.top_k);
            topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                              d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), kDfBlock, kVocab, k, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,  (size_t)kDfBlock * k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr, (size_t)kDfBlock * k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            SparseProbDist dist;
            for (int e = 0; e < kDfDrafts; ++e) {
                compute_sparse_probs_from_topk(h_samp_ids_pin_  + (size_t)e * k,
                                               h_samp_vals_pin_ + (size_t)e * k,
                                               k, r->params.temperature, r->params.top_p, dist);
                int32_t dtok = drafts[e];
                float pv = dist.lookup(dtok);
                float qv = 0.0f;
                for (int c = 0; c < kDfSelTopK; ++c) if (cand_ids[e * kDfSelTopK + c] == dtok) { qv = q_rows[e * kDfSelTopK + c]; break; }
                float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(r->rng) < acc_p) ++n_acc;
                else {
                    for (int i = 0; i < dist.n; ++i) {
                        for (int c = 0; c < kDfSelTopK; ++c) {
                            if (cand_ids[e * kDfSelTopK + c] == dist.id[i]) {
                                dist.p[i] = std::max(0.0f, dist.p[i] - q_rows[e * kDfSelTopK + c]);
                                break;
                            }
                        }
                    }
                    double rsum = 0.0;
                    for (int i = 0; i < dist.n; ++i) rsum += dist.p[i];
                    if (rsum > 1e-12) {
                        double u = rand_u01(r->rng) * rsum, cdf = 0.0;
                        int32_t pick = dist.id[0];
                        for (int i = 0; i < dist.n; ++i) if (dist.p[i] > 0.0f) { pick = dist.id[i]; cdf += dist.p[i]; if (u < cdf) break; }
                        bonus_tok = pick;
                    } else {
                        bonus_tok = sample_one_from_topk(h_samp_ids_pin_ + (size_t)e * k, h_samp_vals_pin_ + (size_t)e * k,
                                                         k, r->params.temperature, r->params.top_p, r->rng);
                    }
                    goto solo_lin_done;
                }
            }
            bonus_tok = sample_one_from_topk(h_samp_ids_pin_ + (size_t)kDfDrafts * k, h_samp_vals_pin_ + (size_t)kDfDrafts * k,
                                             k, r->params.temperature, r->params.top_p, r->rng);
        } else {
            if (h_logits_.size() < (size_t)kDfBlock * kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
            CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, (size_t)kDfBlock * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int e = 0; e < kDfDrafts; ++e) {
                const float* row = h_logits_.data() + (size_t)e * kVocab;
                compute_probs(row, r->params.temperature, r->params.top_p, r->params.top_k, h_probs_);
                int32_t dtok = drafts[e];
                float pv = h_probs_[static_cast<size_t>(dtok)];
                float qv = 0.0f;
                for (int c = 0; c < kDfSelTopK; ++c) if (cand_ids[e * kDfSelTopK + c] == dtok) { qv = q_rows[e * kDfSelTopK + c]; break; }
                float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(r->rng) < acc_p) ++n_acc;
                else {
                    for (int c = 0; c < kDfSelTopK; ++c) {
                        int32_t cid = cand_ids[e * kDfSelTopK + c];
                        if (cid >= 0 && cid < kVocab)
                            h_probs_[static_cast<size_t>(cid)] = std::max(0.0f, h_probs_[static_cast<size_t>(cid)] - q_rows[e * kDfSelTopK + c]);
                    }
                    double rsum = 0.0;
                    for (int32_t v = 0; v < kVocab; ++v) rsum += h_probs_[v];
                    if (rsum > 1e-12) {
                        double u = rand_u01(r->rng) * rsum, cdf = 0.0;
                        int32_t pick = 0;
                        for (int32_t v = 0; v < kVocab; ++v) if (h_probs_[v] > 0.0f) { pick = v; cdf += h_probs_[v]; if (u < cdf) break; }
                        bonus_tok = pick;
                    } else {
                        bonus_tok = sample_one(row, r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
                    }
                    goto solo_lin_done;
                }
            }
            bonus_tok = sample_one(h_logits_.data() + (size_t)kDfDrafts * kVocab,
                                   r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
        }
    solo_lin_done:
        const int n_commit = n_acc + 1;
        df_ingest_ctx(s, n_commit, r->cur_pos);
        for (int i = 0; i < n_commit; ++i) sl.cached_ids.push_back(verify_blk[i]);
        r->cur_pos += n_commit;
        ++r->stats.spec_steps;
        r->stats.spec_accepted += n_commit;
        for (int i = 0; i < n_acc; ++i) {
            if (r->stats.completion_tokens >= r->params.max_tokens) { update_live_dec(); release_slot(s, "length"); return; }
            ++r->stats.completion_tokens;
            r->push_token(drafts[i]);
            if (r->is_stop(drafts[i])) { update_live_dec(); release_slot(s, "stop"); return; }
        }
        if (r->stats.completion_tokens >= r->params.max_tokens) { update_live_dec(); release_slot(s, "length"); return; }
        ++r->stats.completion_tokens;
        update_live_dec();
        r->push_token(bonus_tok);
        if (r->is_stop(bonus_tok)) { release_slot(s, "stop"); return; }
        if (r->stats.completion_tokens >= r->params.max_tokens) { release_slot(s, "length"); return; }
        r->cur_tok = bonus_tok;
    }
}

void MuseEngine::step_decode_batched(const std::vector<int>& decode_slots) {
    wait_all_df_async();
    std::vector<int> df_batch, bare_batch;
    for (int s : decode_slots) {
        auto r = slots_[s].req;
        if (!r || r->stage != ActiveReq::Stage::Decode) continue;
        if (r->cancelled.load(std::memory_order_relaxed)) { release_slot(s, "cancelled"); continue; }
        if (r->stats.completion_tokens >= r->params.max_tokens || r->cur_pos + 1 >= max_ctx_) {
            release_slot(s, "length");
            continue;
        }
        if (r->use_df && r->cur_pos + 34 < max_ctx_) df_batch.push_back(s);
        else bare_batch.push_back(s);
    }

    // Group active slots by identical effective ablate_alpha so per-request subspace projection is never cross-contaminated
    auto group_by_ablate = [&](const std::vector<int>& in_slots) -> std::vector<std::vector<int>> {
        std::vector<std::vector<int>> groups;
        for (int s : in_slots) {
            const float a = slots_[s].req->eff_abl;
            bool placed = false;
            for (auto& g : groups) {
                if (std::fabs(slots_[g[0]].req->eff_abl - a) <= 1e-6f) {
                    g.push_back(s);
                    placed = true;
                    break;
                }
            }
            if (!placed) groups.push_back({s});
        }
        return groups;
    };

    auto update_slot_live = [&](int s) {
        auto& sl = slots_[s];
        auto  r  = sl.req;
        sl.cached_len.store(static_cast<int>(sl.cached_ids.size()), std::memory_order_relaxed);
        if (!r) return;
        r->live_ctx.store(r->cur_pos, std::memory_order_relaxed);
        r->live_gen.store(r->stats.completion_tokens, std::memory_order_relaxed);
        r->live_steps.store(r->stats.spec_steps, std::memory_order_relaxed);
        r->live_acc.store(r->stats.spec_accepted, std::memory_order_relaxed);
        r->live_dec_us.store(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - r->t_dec0).count(), std::memory_order_relaxed);
    };

    // 1) Batched Bare Decode (grouped by eff_abl, M = B_bare <= kMaxSlots)
    for (const auto& bare_grp : group_by_ablate(bare_batch)) {
        const int B = (int)bare_grp.size();
        int     b_slots[kMaxSlots], b_pos[kMaxSlots];
        int32_t b_ids[kMaxSlots];
        bool    all_greedy = true;
        bool    all_gpu_k  = true;
        int     max_k      = 1;
        float   eff_abl = slots_[bare_grp[0]].req->eff_abl;
        for (int b = 0; b < B; ++b) {
            auto r = slots_[bare_grp[b]].req;
            b_slots[b] = bare_grp[b];
            b_pos[b]   = r->cur_pos;
            b_ids[b]   = r->cur_tok;
            all_greedy &= r->greedy;
            if (!r->greedy) {
                if (can_gpu_topk(r->params.top_k)) max_k = std::max(max_k, eff_top_k(r->params.top_k));
                else all_gpu_k = false;
            }
        }
        forward_target_batched(b_slots, b_ids, b_pos, B, 1, false, all_greedy, eff_abl);
        if (all_greedy) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else if (all_gpu_k) {
            topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                              d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), B, kVocab, max_k, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_,    d_argmax_ids_.ptr, (size_t)B * sizeof(int32_t),       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,   (size_t)B * max_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr,  (size_t)B * max_k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            if (h_logits_.size() < (size_t)B * kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, (size_t)B * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        for (int b = 0; b < B; ++b) {
            int s = b_slots[b];
            auto& sl = slots_[s];
            auto  r  = sl.req;
            sl.cached_ids.push_back(r->cur_tok);
            ++r->cur_pos;
            int32_t nt = 0;
            if (r->greedy) nt = h_argmax_pin_[b];
            else if (all_gpu_k) {
                const int sk = eff_top_k(r->params.top_k);
                nt = sample_one_from_topk(h_samp_ids_pin_ + (size_t)b * max_k, h_samp_vals_pin_ + (size_t)b * max_k,
                                          sk, r->params.temperature, r->params.top_p, r->rng);
            } else {
                nt = sample_one(h_logits_.data() + (size_t)b * kVocab, r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
            }
            r->cur_tok = nt;
            ++r->stats.completion_tokens;
            update_slot_live(s);
            r->push_token(nt);
            if (r->is_stop(nt)) release_slot(s, "stop");
            else if (r->stats.completion_tokens >= r->params.max_tokens) release_slot(s, "length");
        }
    }

    // 2) Batched DFlash-2 Speculative Decode (grouped by eff_abl, up to 4 slots x 16 or 2 slots x 32 = 64 tokens per pass!)
    for (const auto& df_grp : group_by_ablate(df_batch)) {
        if (df_grp.size() == 1) {
            step_decode_solo(df_grp[0]);
            continue;
        }
        for (size_t off = 0; off < df_grp.size(); off += 4) {
            const int B = (int)std::min<size_t>(4, df_grp.size() - off);
            if (B == 1) { step_decode_solo(df_grp[off]); break; }

            int     b_slots[4], b_pos[4];
            int32_t b_anchors[4];
            bool    b_greedys[4];
            float   b_temps[4];
            bool    all_greedy = true;
            bool    all_gpu_k  = true;
            int     max_k      = 1;
            float   eff_abl    = slots_[df_grp[off]].req->eff_abl;

            for (int b = 0; b < B; ++b) {
                int s = df_grp[off + b];
                auto r = slots_[s].req;
                b_slots[b]   = s;
                b_pos[b]     = r->cur_pos;
                b_anchors[b] = r->cur_tok;
                b_greedys[b] = r->greedy;
                b_temps[b]   = r->params.temperature;
                all_greedy  &= r->greedy;
                if (!r->greedy) {
                    if (can_gpu_topk(r->params.top_k)) max_k = std::max(max_k, eff_top_k(r->params.top_k));
                    else all_gpu_k = false;
                }
            }

        if (use_ddtree_) {
            // Batched Pairwise-DDTree + Suffix Automaton + Batched df_ingest_ctx!
            const int K_tree = (B == 2) ? std::min(32, tree_max_n_) : 16;
            const int M      = B * K_tree;

            df_propose_pairwise_batched(b_slots, b_anchors, b_pos, b_greedys, b_temps, B);

            MuseTreePlan    df_plans[4], fused_plans[4];
            const MuseTreePlan* plan_ptrs[4];
            LookupTraceMeta traces[4];
            constexpr size_t kCandPerSlot   = (size_t)kDfDrafts * kDfSelTopK;
            constexpr size_t kPtransPerSlot = (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK;

            for (int b = 0; b < B; ++b) {
                const int s = b_slots[b];
                auto& sl = slots_[s];
                auto  r  = sl.req;
                build_pairwise_ddtree(b_anchors[b],
                                      h_cand_ids_pin_ + b * kCandPerSlot,
                                      h_p0_pin_       + (size_t)b * kDfSelTopK,
                                      h_ptrans_pin_   + b * kPtransPerSlot,
                                      K_tree, std::min(kTreeDfDrafts, K_tree - 1), df_plans[b]);
                plan_ptrs[b] = &df_plans[b];
                if (tree_use_suffix_ && r->suffix_inited) {
                    fuse_suffix_into_muse_tree(df_plans[b], sl.suffix_idx, sl.lookup_model,
                                               K_tree, std::min(kMaxTreeDepth, K_tree - 1),
                                               fused_plans[b], traces[b]);
                    plan_ptrs[b] = &fused_plans[b];
                }
                const auto& pl = *plan_ptrs[b];
                const int valid_n = std::min(pl.n_nodes, K_tree);
                h_tree_args_[b].pos       = b_pos[b];
                h_tree_args_[b].abl_alpha = eff_abl;
                for (int i = 0; i < valid_n; ++i) {
                    h_ids_pin_[b * K_tree + i]       = pl.tok[i];
                    h_tree_args_[b].depth[i]         = pl.depth[i];
                    h_tree_args_[b].anc_mask[i]      = pl.anc_mask[i];
                }
                for (int i = valid_n; i < K_tree; ++i) {
                    h_ids_pin_[b * K_tree + i]       = pl.tok[0];
                    h_tree_args_[b].depth[i]         = 0;
                    h_tree_args_[b].anc_mask[i]      = 1ULL;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_tree_args_.ptr, h_tree_args_, (size_t)B * sizeof(TreeArgs), cudaMemcpyHostToDevice, stream_));

            forward_target_batched(b_slots, h_ids_pin_, b_pos, B, K_tree, /*capture_aux=*/true, all_greedy, eff_abl,
                                   d_tree_args_.as<TreeArgs>());

            if (all_greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else if (all_gpu_k) {
                topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                                  d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), M, kVocab, max_k, stream_);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_,    d_argmax_ids_.ptr, (size_t)M * sizeof(int32_t),         cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,   (size_t)M * max_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr,  (size_t)M * max_k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                if (h_logits_.size() < (size_t)M * kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, (size_t)M * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            }

            TreeVerifyResult vrs[4];
            int ing_commits[4], ing_aux_rows[4];
            for (int b = 0; b < B; ++b) {
                const int s = b_slots[b];
                auto& sl = slots_[s];
                auto  r  = sl.req;
                const auto& pl = *plan_ptrs[b];
                const int eval_n = std::min(pl.n_nodes, K_tree);

                if (r->greedy) {
                    vrs[b] = verify_tree_greedy(pl, eval_n, h_argmax_pin_ + b * K_tree);
                } else if (all_gpu_k) {
                    const int sk = eff_top_k(r->params.top_k);
                    auto fetch_sparse = [&](int node_idx, SparseProbDist& dist) {
                        const size_t row = (size_t)(b * K_tree + node_idx) * max_k;
                        compute_sparse_probs_from_topk(h_samp_ids_pin_ + row, h_samp_vals_pin_ + row,
                                                       sk, r->params.temperature, r->params.top_p, dist);
                    };
                    vrs[b] = verify_tree_stochastic_sparse(pl, eval_n, fetch_sparse,
                                                           [&]() { return rand_u01(r->rng); });
                } else {
                    auto fetch_probs = [&](int node_idx, std::vector<float>& probs) {
                        compute_probs(h_logits_.data() + (size_t)(b * K_tree + node_idx) * kVocab,
                                      r->params.temperature, r->params.top_p, r->params.top_k, probs);
                    };
                    vrs[b] = verify_tree_stochastic(pl, eval_n, kVocab, fetch_probs,
                                                    [&]() { return rand_u01(r->rng); }, h_probs_);
                }

                if (tree_use_suffix_ && r->suffix_inited && traces[b].active) {
                    int chain_acc = 0;
                    while (chain_acc < vrs[b].n_accept && chain_acc < traces[b].chain_len &&
                           vrs[b].accept_toks[chain_acc] == traces[b].chain[chain_acc]) ++chain_acc;
                    if (chain_acc == vrs[b].n_accept && chain_acc < traces[b].chain_len &&
                        vrs[b].bonus_tok == traces[b].chain[chain_acc]) ++chain_acc;
                    sl.lookup_model.observe(traces[b].match_len, traces[b].agree, traces[b].chain_len, chain_acc);
                }

                const int n_commit = vrs[b].n_accept + 1;
                ing_commits[b]  = n_commit;
                ing_aux_rows[b] = b * K_tree;
                bool need_compact = false;
                for (int d = 0; d < n_commit; ++d) if (vrs[b].accept_nodes[d] != d) { need_compact = true; break; }
                if (need_compact) {
                    int32_t* h_acc_b = h_accept_idx_pin_ + b * kMaxTreeNodes;
                    int32_t* d_acc_b = d_accept_idx_.as<int32_t>() + b * kMaxTreeNodes;
                    std::memcpy(h_acc_b, vrs[b].accept_nodes, (size_t)n_commit * sizeof(int32_t));
                    CUDA_CHECK(cudaMemcpyAsync(d_acc_b, h_acc_b, (size_t)n_commit * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                    compact_tree_kv_and_aux(slot_swa_k(s), slot_swa_v(s), slot_full_k(s), slot_full_v(s),
                                            aux_concat_.as<__nv_bfloat16>() + (size_t)(b * K_tree) * kDfNumTaps * kHidden,
                                            d_acc_b, b_pos[b], n_commit, max_ctx_, stream_);
                }
            }

            // ONE batched DFlash-2 context ingestion across all B slots!
            df_ingest_ctx_batched(b_slots, ing_commits, b_pos, ing_aux_rows, B);

            for (int b = 0; b < B; ++b) {
                const int s = b_slots[b];
                auto& sl = slots_[s];
                auto  r  = sl.req;
                const auto& vr = vrs[b];
                const int n_commit = ing_commits[b];

                sl.cached_ids.push_back(r->cur_tok);
                for (int i = 0; i < vr.n_accept; ++i) sl.cached_ids.push_back(vr.accept_toks[i]);
                r->cur_pos += n_commit;
                ++r->stats.spec_steps;
                r->stats.spec_accepted += n_commit;

                bool finished = false;
                for (int i = 0; i < vr.n_accept; ++i) {
                    if (r->stats.completion_tokens >= r->params.max_tokens) { update_slot_live(s); release_slot(s, "length"); finished = true; break; }
                    int32_t tok = vr.accept_toks[i];
                    ++r->stats.completion_tokens;
                    r->push_token(tok);
                    if (r->is_stop(tok)) { update_slot_live(s); release_slot(s, "stop"); finished = true; break; }
                }
                if (finished) continue;
                if (r->stats.completion_tokens >= r->params.max_tokens) { update_slot_live(s); release_slot(s, "length"); continue; }
                ++r->stats.completion_tokens;
                update_slot_live(s);
                r->push_token(vr.bonus_tok);
                if (r->is_stop(vr.bonus_tok)) { release_slot(s, "stop"); continue; }
                if (r->stats.completion_tokens >= r->params.max_tokens) { release_slot(s, "length"); continue; }

                if (tree_use_suffix_ && r->suffix_inited) {
                    if (vr.n_accept > 0) sl.suffix_idx.append(vr.accept_toks, vr.n_accept);
                    sl.suffix_idx.append(&vr.bonus_tok, 1);
                }
                r->cur_tok = vr.bonus_tok;
            }
            continue;
        }

        // Batched Linear DFlash-2 path (when MUSE_TREE_MODE=linear)
        float   uniforms_flat[4 * kDfDrafts];
        int32_t drafts_flat[4 * kDfDrafts];
        int32_t cand_ids_flat[4 * kDfDrafts * kDfSelTopK];
        float   q_rows_flat[4 * kDfDrafts * kDfSelTopK];
        int32_t verify_blk[4 * kDfBlock];
        for (int b = 0; b < B; ++b) {
            auto r = slots_[b_slots[b]].req;
            for (int e = 0; e < kDfDrafts; ++e) uniforms_flat[b * kDfDrafts + e] = rand_u01(r->rng);
        }

        df_propose_batched(b_slots, b_anchors, b_pos, b_greedys, b_temps, uniforms_flat,
                           B, drafts_flat, cand_ids_flat, q_rows_flat);

        for (int b = 0; b < B; ++b) {
            verify_blk[b * kDfBlock + 0] = b_anchors[b];
            for (int e = 0; e < kDfDrafts; ++e) verify_blk[b * kDfBlock + 1 + e] = drafts_flat[b * kDfDrafts + e];
        }

        forward_target_batched(b_slots, verify_blk, b_pos, B, kDfBlock, /*capture_aux=*/true, all_greedy, eff_abl);

        const int M = B * kDfBlock;
        if (all_greedy) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else if (all_gpu_k) {
            topk_var_rows_f32(d_logits_.as<float>(), d_samp_ids_.as<int32_t>(), d_samp_vals_.as<float>(),
                              d_samp_tmp_v_.as<float>(), d_samp_tmp_i_.as<int32_t>(), M, kVocab, max_k, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_,    d_argmax_ids_.ptr, (size_t)M * sizeof(int32_t),         cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_ids_pin_,  d_samp_ids_.ptr,   (size_t)M * max_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_samp_vals_pin_, d_samp_vals_.ptr,  (size_t)M * max_k * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            if (h_logits_.size() < (size_t)M * kVocab) h_logits_.resize((size_t)kMaxBatchLogits * kVocab);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, (size_t)M * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }

        int n_accs[4], bonus_toks[4], ing_commits[4], ing_aux_rows[4];
        for (int b = 0; b < B; ++b) {
            auto r = slots_[b_slots[b]].req;
            const int32_t* drafts   = drafts_flat   + b * kDfDrafts;
            const int32_t* cand_ids = cand_ids_flat + b * kDfDrafts * kDfSelTopK;
            const float*   q_rows   = q_rows_flat   + b * kDfDrafts * kDfSelTopK;
            const int32_t* argm     = h_argmax_pin_ + b * kDfBlock;

            int n_acc = 0;
            int32_t bonus_tok = 0;
            if (r->greedy) {
                for (int e = 0; e < kDfDrafts; ++e) {
                    if (argm[e] == drafts[e]) ++n_acc;
                    else { bonus_tok = argm[e]; goto batch_ver_done; }
                }
                bonus_tok = argm[kDfDrafts];
            } else if (all_gpu_k) {
                const int sk = eff_top_k(r->params.top_k);
                SparseProbDist dist;
                for (int e = 0; e < kDfDrafts; ++e) {
                    const size_t row = (size_t)(b * kDfBlock + e) * max_k;
                    compute_sparse_probs_from_topk(h_samp_ids_pin_ + row, h_samp_vals_pin_ + row,
                                                   sk, r->params.temperature, r->params.top_p, dist);
                    int32_t dtok = drafts[e];
                    float pv = dist.lookup(dtok);
                    float qv = 0.0f;
                    for (int c = 0; c < kDfSelTopK; ++c) if (cand_ids[e * kDfSelTopK + c] == dtok) { qv = q_rows[e * kDfSelTopK + c]; break; }
                    float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(r->rng) < acc_p) ++n_acc;
                    else {
                        for (int i = 0; i < dist.n; ++i) {
                            for (int c = 0; c < kDfSelTopK; ++c) {
                                if (cand_ids[e * kDfSelTopK + c] == dist.id[i]) {
                                    dist.p[i] = std::max(0.0f, dist.p[i] - q_rows[e * kDfSelTopK + c]);
                                    break;
                                }
                            }
                        }
                        double rsum = 0.0;
                        for (int i = 0; i < dist.n; ++i) rsum += dist.p[i];
                        if (rsum > 1e-12) {
                            double u = rand_u01(r->rng) * rsum, cdf = 0.0;
                            int32_t pick = dist.id[0];
                            for (int i = 0; i < dist.n; ++i) if (dist.p[i] > 0.0f) { pick = dist.id[i]; cdf += dist.p[i]; if (u < cdf) break; }
                            bonus_tok = pick;
                        } else {
                            bonus_tok = sample_one_from_topk(h_samp_ids_pin_ + row, h_samp_vals_pin_ + row,
                                                             sk, r->params.temperature, r->params.top_p, r->rng);
                        }
                        goto batch_ver_done;
                    }
                }
                const size_t row_last = (size_t)(b * kDfBlock + kDfDrafts) * max_k;
                bonus_tok = sample_one_from_topk(h_samp_ids_pin_ + row_last, h_samp_vals_pin_ + row_last,
                                                 sk, r->params.temperature, r->params.top_p, r->rng);
            } else {
                const float* base_logits = h_logits_.data() + (size_t)(b * kDfBlock) * kVocab;
                for (int e = 0; e < kDfDrafts; ++e) {
                    const float* row = base_logits + (size_t)e * kVocab;
                    compute_probs(row, r->params.temperature, r->params.top_p, r->params.top_k, h_probs_);
                    int32_t dtok = drafts[e];
                    float pv = h_probs_[static_cast<size_t>(dtok)];
                    float qv = 0.0f;
                    for (int c = 0; c < kDfSelTopK; ++c) if (cand_ids[e * kDfSelTopK + c] == dtok) { qv = q_rows[e * kDfSelTopK + c]; break; }
                    float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(r->rng) < acc_p) ++n_acc;
                    else {
                        for (int c = 0; c < kDfSelTopK; ++c) {
                            int32_t cid = cand_ids[e * kDfSelTopK + c];
                            if (cid >= 0 && cid < kVocab)
                                h_probs_[static_cast<size_t>(cid)] = std::max(0.0f, h_probs_[static_cast<size_t>(cid)] - q_rows[e * kDfSelTopK + c]);
                        }
                        double rsum = 0.0;
                        for (int32_t v = 0; v < kVocab; ++v) rsum += h_probs_[v];
                        if (rsum > 1e-12) {
                            double u = rand_u01(r->rng) * rsum, cdf = 0.0;
                            int32_t pick = 0;
                            for (int32_t v = 0; v < kVocab; ++v) if (h_probs_[v] > 0.0f) { pick = v; cdf += h_probs_[v]; if (u < cdf) break; }
                            bonus_tok = pick;
                        } else {
                            bonus_tok = sample_one(row, r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
                        }
                        goto batch_ver_done;
                    }
                }
                bonus_tok = sample_one(base_logits + (size_t)kDfDrafts * kVocab,
                                       r->params.temperature, r->params.top_p, r->params.top_k, r->rng);
            }
        batch_ver_done:
            n_accs[b]       = n_acc;
            bonus_toks[b]   = bonus_tok;
            ing_commits[b]  = n_acc + 1;
            ing_aux_rows[b] = b * kDfBlock;
        }

        df_ingest_ctx_batched(b_slots, ing_commits, b_pos, ing_aux_rows, B);

        for (int b = 0; b < B; ++b) {
            int s = b_slots[b];
            auto& sl = slots_[s];
            auto  r  = sl.req;
            const int32_t* drafts = drafts_flat + b * kDfDrafts;
            const int n_acc = n_accs[b];
            const int n_commit = ing_commits[b];
            const int32_t bonus_tok = bonus_toks[b];

            for (int i = 0; i < n_commit; ++i) sl.cached_ids.push_back(verify_blk[b * kDfBlock + i]);
            r->cur_pos += n_commit;
            ++r->stats.spec_steps;
            r->stats.spec_accepted += n_commit;

            bool finished = false;
            for (int i = 0; i < n_acc; ++i) {
                if (r->stats.completion_tokens >= r->params.max_tokens) { update_slot_live(s); release_slot(s, "length"); finished = true; break; }
                ++r->stats.completion_tokens;
                r->push_token(drafts[i]);
                if (r->is_stop(drafts[i])) { update_slot_live(s); release_slot(s, "stop"); finished = true; break; }
            }
            if (finished) continue;
            if (r->stats.completion_tokens >= r->params.max_tokens) { update_slot_live(s); release_slot(s, "length"); continue; }
            ++r->stats.completion_tokens;
            update_slot_live(s);
            r->push_token(bonus_tok);
            if (r->is_stop(bonus_tok)) { release_slot(s, "stop"); continue; }
            if (r->stats.completion_tokens >= r->params.max_tokens) { release_slot(s, "length"); continue; }

                if (tree_use_suffix_ && r->suffix_inited) {
                    if (n_acc > 0) sl.suffix_idx.append(drafts, n_acc);
                    sl.suffix_idx.append(&bonus_tok, 1);
                }
                r->cur_tok = bonus_tok;
            }
        }
    }
}

void MuseEngine::worker_loop() {
    while (true) {
        // 1) Run any exclusive diagnostic/admin ops when no slots are active
        {
            std::function<void()> op;
            bool any_active = false;
            for (int s = 0; s < max_slots_; ++s) if (slots_[s].req) { any_active = true; break; }
            if (!any_active) {
                std::lock_guard<std::mutex> lk(sched_mu_);
                if (!exclusive_ops_.empty()) {
                    op = std::move(exclusive_ops_.front());
                    exclusive_ops_.pop_front();
                }
            }
            if (op) {
                op();
                continue;
            }
        }

        // 2) Admit queued requests into idle slots
        admit_queued_requests();

        // 3) Partition active slots into prefill vs decode
        int prefill_slot = -1;
        std::vector<int> decode_slots;
        for (int s = 0; s < max_slots_; ++s) {
            if (!slots_[s].req) continue;
            if (slots_[s].req->stage == ActiveReq::Stage::Prefill) {
                if (prefill_slot < 0) prefill_slot = s;
            } else if (slots_[s].req->stage == ActiveReq::Stage::Decode) {
                decode_slots.push_back(s);
            }
        }

        if (prefill_slot < 0 && decode_slots.empty()) {
            std::unique_lock<std::mutex> lk(sched_mu_);
            worker_cv_.wait(lk, [&] {
                return stop_worker_ || !pending_queue_.empty() || !exclusive_ops_.empty();
            });
            if (stop_worker_ && pending_queue_.empty() && exclusive_ops_.empty()) break;
            continue;
        }

        // 4) Interleaved execution: 1 prefill chunk + 1 decode round so streaming users never stall!
        if (prefill_slot >= 0) {
            step_prefill(prefill_slot, !decode_slots.empty());
        }
        if (!decode_slots.empty()) {
            if (decode_slots.size() == 1) step_decode_solo(decode_slots[0]);
            else                          step_decode_batched(decode_slots);
        }
    }
}

void MuseEngine::profile_breakdown() {
    run_exclusive([&] {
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
        auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

        printf("=== Full Per-Op X-Ray & Numerical Audit on DRIVE Thor (sm_110a) ===\n");
        for (int M : {1, 16, 32, 64, 512, 2048, 4096}) {
            float t_qkvg = time_ms([&]{ nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
            float t_qkr  = time_ms([&]{ target_qk_norm_rope_store_fused(qkvg, q_buf_.as<__nv_bfloat16>(), slot_swa_k(0), slot_swa_v(0), M, 2048, kSwaRingCap, false, stream_); }, 5);
            float t_aswa = (M <= 48) ? time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), slot_swa_k(0), slot_swa_v(0), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 2048, kSwaRingCap, false, stream_); }, 5)
                                     : time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), slot_swa_k(0), slot_swa_v(0), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 2048, kSwaRingCap, false, stream_, nullptr, nullptr, nullptr, qkvg); }, 5);
            float t_af4k = (M <= 48) ? time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), slot_full_k(0), slot_full_v(0), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 4096, max_ctx_, true, stream_); }, 5)
                                     : time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), slot_full_k(0), slot_full_v(0), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 4096, max_ctx_, true, stream_, nullptr, nullptr, nullptr, qkvg); }, 5);
            const int hi_pos = (max_ctx_ >= 262144) ? 258000 : std::max(4096, max_ctx_ - 4100);
            float t_afhi = (M <= 48) ? time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), slot_full_k(0), slot_full_v(0), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, hi_pos, max_ctx_, true, stream_); }, 5)
                                     : time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), slot_full_k(0), slot_full_v(0), a_out, split_o_.as<float>(), split_ml_.as<float>(), M, hi_pos, max_ctx_, true, stream_, nullptr, nullptr, nullptr, qkvg, gemm_scratch_.ptr, gemm_scratch_.bytes); }, 5);
            float t_o    = time_ms([&]{ nvfp4_linear(lw.o_proj, a_out, x_nrm, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
            float t_mlp_f = time_ms([&]{
                target_fused_attn_to_mlp_to_next(x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
                    lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, weights_.layers[1].input_ln,
                    x_res_.as<__nv_bfloat16>(), x_nrm, m_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);
            }, 5);
            float t_lm = (M <= 64) ? time_ms([&]{ nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(), M, gemm_scratch_.ptr, true, stream_); }, 5) : 0.0f;
            float gemm52 = 52.0f * (t_qkvg + t_o + t_mlp_f);
            float attn52 = 52.0f * t_qkr + 39.0f * t_aswa + 13.0f * t_af4k;
            float attn_hi = 52.0f * t_qkr + 39.0f * t_aswa + 13.0f * t_afhi;
            printf("[Target M=%4d] qkvg=%.3f qkr=%.3f swa=%.3f f4k=%.3f f%dk=%.3f o=%.3f fused_mlp=%.3f | 52L_core=%.2f 52L_attn@4k=%.2f @%dk=%.2f lm=%.2f => @4k=%.2fms (%.0f t/s) @%dk=%.2fms (%.0f t/s)\n",
                   M, t_qkvg, t_qkr, t_aswa, t_af4k, hi_pos / 1024, t_afhi, t_o, t_mlp_f,
                   gemm52, attn52, hi_pos / 1024, attn_hi, t_lm,
                   gemm52 + attn52 + t_lm, M * 1000.0f / std::max(0.01f, gemm52 + attn52 + t_lm),
                   hi_pos / 1024, gemm52 + attn_hi + t_lm, M * 1000.0f / std::max(0.01f, gemm52 + attn_hi + t_lm));
        }
        lt_set_tuning_phase(false);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        reset_prefix_cache_locked();
    });
}

void MuseEngine::warmup() {
    run_exclusive([&] {
        lt_set_tuning_phase(true);
        {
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
                for (int m : {128, 256, 384, 512, 1024, 2048, 4096, 4224, 4352, 4480, 4608}) {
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
            if (vision_.loaded()) {
                vision_.warmup(stream_, gemm_scratch_.ptr, gemm_scratch_.bytes);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        lt_set_tuning_phase(false);

        std::vector<int32_t> wchunk(512, 100);
        if (512 <= max_ctx_ - 64) {
            forward_target(0, wchunk.data(), 512, 0, weights_.df.loaded, 1, 0, true);
            if (weights_.df.loaded) df_ingest_ctx(0, 512, 0);
        }
        forward_target(0, wchunk.data(), 1, 512, false, 1, 0, true);
        forward_target(0, wchunk.data(), 1, 512, false, 1, 0, false);

        if (weights_.df.loaded) {
            int32_t d[kDfDrafts], c[kDfDrafts * kDfSelTopK];
            float q[kDfDrafts * kDfSelTopK], u[kDfDrafts] = {};
            df_propose(0, 100, 512, true, 0.0f, u, d, c, q);
            forward_target(0, wchunk.data(), 16, 512, true, 16, 0, true);

            df_propose_pairwise(0, 100, 512, true, 0.0f);
            MuseTreePlan tp;
            tp.n_nodes = 48;
            for (int i = 0; i < 48; ++i) {
                tp.tok[i] = 100 + i;
                tp.parent[i] = (i == 0) ? -1 : ((i <= 15) ? (i - 1) : ((i - 16) / 2));
                tp.depth[i]  = (i == 0) ? 0  : (tp.depth[tp.parent[i]] + 1);
                tp.anc_mask[i] = (i == 0) ? 1ULL : (tp.anc_mask[tp.parent[i]] | (1ULL << i));
            }
            forward_target_tree(0, tp, 16, 512, true);
            forward_target_tree(0, tp, 32, 512, true);
            forward_target_tree(0, tp, 48, 512, true);
            forward_target_tree(0, tp, 16, 512, false);
            forward_target_tree(0, tp, 32, 512, false);
            forward_target_tree(0, tp, 48, 512, false);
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
                float t_df  = ms_of([&]{ df_propose_pairwise(0, 100, 512, true, 0.0f); });
                float t_t16 = ms_of([&]{ forward_target_tree(0, tp, 16, 512, true); });
                float t_t32 = ms_of([&]{ forward_target_tree(0, tp, 32, 128, true); });
                float t_t48 = ms_of([&]{ forward_target_tree(0, tp, 48, 128, true); });
                float t_in  = ms_of([&]{ df_ingest_ctx(0, 4, 512); });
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
        reset_prefix_cache_locked();
    });
}

} // namespace muse
