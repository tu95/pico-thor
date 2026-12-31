#include "pp_pipeline.cuh"
#include "pp_peak.hpp"
#include "pp_wire.hpp"
#include "http/security.hpp"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace pico {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

inline void require_pp(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline void io_exact(int fd, bool wr, void* data, size_t n) {
    char* ptr = static_cast<char*>(data);
    while (n > 0) {
        ssize_t r = wr ? send(fd, ptr, n, MSG_NOSIGNAL) : recv(fd, ptr, n, 0);
        if (r < 0 && errno == EINTR) continue;
        require_pp(r > 0, "PP TCP transfer closed");
        ptr += r;
        n -= static_cast<size_t>(r);
    }
}

struct PPMeter {
    cudaEvent_t evt[640]{};
    int n = 0;
    int seq = 0;
    const char* label[640]{};
    bool active = false;
    bool ev_init = false;

    void begin(int key) {
        static const bool meter_en = (std::getenv("PICO_PP_METER") != nullptr &&
                                      std::atoi(std::getenv("PICO_PP_METER")) != 0);
        if (key < 1024 || !meter_en) {
            active = false;
            seq = 0;
            return;
        }
        int j = ++seq;
        active = (j == 2 || j == 7);
        if (!active) return;
        if (!ev_init) {
            for (auto& x : evt) CUDA_CHECK(cudaEventCreate(&x));
            ev_init = true;
        }
        n = 0;
    }

    void mark(const char* name, cudaStream_t st) {
        if (!active || n >= 638) return;
        label[n] = name;
        CUDA_CHECK(cudaEventRecord(evt[n++], st));
    }

    void report(int key, int stage) {
        if (!active) return;
        if (n <= 1) {
            active = false;
            return;
        }
        CUDA_CHECK(cudaEventSynchronize(evt[n - 1]));
        std::map<std::string, float> sums;
        float tot = 0.0f;
        for (int i = 1; i < n; i += 2) {
            float dt = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&dt, evt[i - 1], evt[i]));
            sums[label[i - 1]] += dt;
            tot += dt;
        }
        std::string result;
        char buf[96];
        for (auto& item : sums) {
            std::snprintf(buf, sizeof(buf), " %s=%.2f", item.first.c_str(), item.second);
            result += buf;
        }
        fprintf(stderr, "[ppop] stage=%d split=%d T=%d total=%.2fms%s\n",
                stage, pp_wire::pp_split_layer(), key, tot, result.c_str());
        active = false;
    }
};

static PPMeter g_pp_meter;
static __nv_bfloat16* g_auxwire = nullptr;
static thread_local __nv_bfloat16* g_ext_hyper = nullptr;
static thread_local __nv_bfloat16* g_ext_auxwire = nullptr;

inline void ensure_auxwire() {
    if (!g_auxwire) {
        CUDA_CHECK(cudaMalloc(&g_auxwire, 4096ull * kHidden * sizeof(__nv_bfloat16)));
    }
}

struct RatePP {
    std::deque<std::pair<Clock::time_point, long>> history;
    long total = 0;

    void add(int n) { total += n; }

    double now(bool active) {
        auto t = Clock::now();
        if (!active) {
            history.clear();
            return 0.0;
        }
        while (history.size() > 1 && t - history[1].first > std::chrono::milliseconds(950)) {
            history.pop_front();
        }
        if (history.empty() || t - history.back().first >= std::chrono::milliseconds(40)) {
            history.emplace_back(t, total);
        }
        double dt = std::chrono::duration<double>(t - history.front().first).count();
        return dt >= 0.04 ? (total - history.front().second) / dt : 0.0;
    }
};

static RatePP g_live_pf, g_live_dec;

inline bool pp_prof_enabled() {
    static const bool en = (std::getenv("PICO_PP_PROF") != nullptr &&
                            std::atoi(std::getenv("PICO_PP_PROF")) != 0);
    return en;
}

constexpr uint32_t kPpAuthMagic = 0x50504155u;  // "PPAU"

inline bool pp_stage1_verify_token(int fd, const std::string& token) {
    if (token.empty()) return true;
    struct timeval tv_short{3, 0};
    struct timeval tv_zero{0, 0};
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_short, sizeof(tv_short));
    uint8_t frame[36]{};
    try {
        io_exact(fd, false, frame, sizeof(frame));
    } catch (...) {
        return false;
    }
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_zero, sizeof(tv_zero));
    uint32_t magic = 0;
    std::memcpy(&magic, frame, 4);
    if (magic != kPpAuthMagic) return false;
    const auto expected = pico_sec::sha256_digest(token);
    return pico_sec::constant_time_bytes_eq(frame + 4, expected.data(), 32);
}

inline void pp_stage2_send_token(int fd, const std::string& token) {
    if (token.empty()) return;
    uint8_t frame[36]{};
    const uint32_t magic = kPpAuthMagic;
    std::memcpy(frame, &magic, 4);
    const auto digest = pico_sec::sha256_digest(token);
    std::memcpy(frame + 4, digest.data(), 32);
    io_exact(fd, true, frame, sizeof(frame));
}

} // namespace

int pp_active_stage() {
    return pp_wire::pp_stage_mode();
}

int pp_active_split_layer() {
    return pp_wire::pp_split_layer();
}

double pp_live_prefill_tps(bool active) {
    return g_live_pf.now(active);
}

double pp_live_decode_tps(bool active) {
    return g_live_dec.now(active);
}

void Engine::forward_pp(int stage,
                        SlotState& slot,
                        const int32_t* h_tokens,
                        int T,
                        int pos_start,
                        bool update_state,
                        bool capture_aux,
                        bool compute_logits,
                        bool logits_last_only,
                        const uint16_t* preloaded_ple_host,
                        const ActiveSession* vis_sess,
                        const std::function<void()>& after_ple_cb,
                        const std::function<void()>& before_ple_cb,
                        int aux_start) {
    if (update_state && T >= 512) update_peak();
    flush_gdn_deferred(slot, stream_main_);

    if (ple_h2d_pending_) {
        CUDA_CHECK(cudaEventSynchronize(ev_ple_h2d_));
        ple_h2d_pending_ = false;
    }
    if (stage != 2) {
        std::memcpy(h_ids_pinned_, h_tokens, static_cast<size_t>(T) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, h_ids_pinned_,
                                   static_cast<size_t>(T) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_main_));
    }

    const bool graph = !update_state && T == kDfBlock;
    auto& exec = graph_verify8_[slot.slot_id][0];
    if (graph) {
        if (stage == 1) {
            weights_.ple_disk.lookup_bf16(slot.prev_tokens, h_tokens, T, h_ple_dec_pinned_);
            CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_dec_pinned_,
                                       static_cast<size_t>(T) * kPleEmbedDim * 2,
                                       cudaMemcpyHostToDevice, stream_main_));
        }
        h_step_meta_->pos_start = pos_start;
        h_step_meta_->rope_delta = slot.mrope_delta;
        CUDA_CHECK(cudaMemcpyAsync(d_step_meta_.ptr, h_step_meta_, sizeof(StepMeta),
                                   cudaMemcpyHostToDevice, stream_main_));
        if (exec) {
            CUDA_CHECK(cudaGraphLaunch(exec, stream_main_));
            return;
        }
        CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
    }
    auto finish = [&]() {
        if (!graph) return;
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaGraphLaunch(exec, stream_main_));
    };

    g_pp_meter.begin(T);
    __nv_bfloat16* cur_hyper = (!graph && g_ext_hyper) ? g_ext_hyper : ws_hyper_.as<__nv_bfloat16>();
    __nv_bfloat16* cur_auxwire = (!graph && g_ext_auxwire) ? g_ext_auxwire : g_auxwire;

    if (stage != 2) {
        g_pp_meter.mark("embed_lookup_bf16", stream_main_);
        embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),
                          cur_hyper, T, true, stream_main_);
        g_pp_meter.mark("end", stream_main_);
    }
    if (stage == 1 && vis_sess && !vis_sess->encoded_images.empty()) {
        for (size_t i = 0; i < vis_sess->images.size(); ++i) {
            if (i < vis_sess->encoded_images.size() && vis_sess->encoded_images[i].ptr) {
                const VisionImageInput& img = vis_sess->images[i];
                vision_scatter_to_hc4(vis_sess->encoded_images[i].as<__nv_bfloat16>(),
                                      cur_hyper, pos_start, T,
                                      img.token_offset, img.num_merged_tokens(),
                                      stream_main_);
            }
        }
    }
    const int32_t* d_mrope_pos3 = (vis_sess && vis_sess->d_mrope_pos3.ptr)
                                      ? vis_sess->d_mrope_pos3.as<int32_t>()
                                      : nullptr;
    const int mrope_stride = d_mrope_pos3 ? static_cast<int>(vis_sess->prompt_ids.size()) : 0;

    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    bool attn_mixed_ready = false;
    bool attn_mixed_preamax = false;

    ensure_auxwire();
    if (!cur_auxwire) cur_auxwire = g_auxwire;
    const int split_l = pp_wire::pp_split_layer();
    if (stage == 2 && split_l > 20 && capture_aux && ws_aux_concat_.ptr) {
        const int aux_n = std::min(kDfWindow, std::max(0, T - aux_start));
        if (aux_n > 0) {
            hc4_copy_aux_tap(cur_auxwire, ws_aux_concat_.as<__nv_bfloat16>(),
                             aux_n, kDfNumTaps * kHidden, 0, stream_main_);
        }
    }

    const int end = (stage == 1) ? split_l : kLayers;
    for (int l = (stage == 2 ? split_l : 0); l < end; ++l) {
        const LayerWeights& lw = weights_.layers[l];

        if (lw.has_ple) {
            if (!graph) {
                if (before_ple_cb) {
                    cudaStreamQuery(stream_main_);
                    before_ple_cb();
                }
                if (ple_h2d_pending_) {
                    CUDA_CHECK(cudaEventSynchronize(ev_ple_h2d_));
                    ple_h2d_pending_ = false;
                }
                const uint16_t* ple_src = preloaded_ple_host;
                if (!ple_src) {
                    cudaStreamQuery(stream_main_);
                    weights_.ple_disk.lookup_bf16(slot.prev_tokens, h_tokens, T, h_ple_sync_pinned_);
                    ple_src = h_ple_sync_pinned_;
                }
                CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, ple_src,
                                           static_cast<size_t>(T) * kPleEmbedDim * 2,
                                           cudaMemcpyHostToDevice, stream_main_));
                CUDA_CHECK(cudaEventRecord(ev_ple_h2d_, stream_main_));
                ple_h2d_pending_ = true;
                if (after_ple_cb) after_ple_cb();
            }
            g_pp_meter.mark("ple_forward", stream_main_);
            ple_forward(cublas_main_, lw.ple,
                        ws_ple_emb_.as<__nv_bfloat16>(),
                        cur_hyper,
                        slot.ple_conv.as<__nv_bfloat16>(),
                        ws_ple_key_.as<__nv_bfloat16>(),
                        ws_ple_val_.as<__nv_bfloat16>(),
                        ws_ple_gated_.as<__nv_bfloat16>(),
                        update_state ? ws_ple_gnorm_pf_.as<__nv_bfloat16>()
                                     : (ws_ple_gnorm_.as<__nv_bfloat16>() + static_cast<size_t>(slot.slot_id) * kDfBlock * kHCDim),
                        fp8_scr, T, update_state, stream_main_);
            g_pp_meter.mark("end", stream_main_);
            attn_mixed_ready = false;
            attn_mixed_preamax = false;
        }

        if (!attn_mixed_ready) {
            g_pp_meter.mark("hc4_mix", stream_main_);
            hc4_mix(cublas_main_, lw.attn_hc,
                    cur_hyper,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_inject_w_.as<float>(),
                    ws_hc_xn_.as<__nv_bfloat16>(),
                    ws_hc_down_.as<__nv_bfloat16>(),
                    ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, T, stream_main_, false);
            g_pp_meter.mark("end", stream_main_);
            attn_mixed_preamax = false;
        }

        if (stage == 2 && split_l == 20 && l == 20 && capture_aux) {
            const int aux_n0 = std::min(kDfWindow, std::max(0, T - aux_start));
            if (aux_n0 > 0) {
                g_pp_meter.mark("hc4_copy_aux_tap", stream_main_);
                hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>() + static_cast<size_t>(aux_start) * kHidden,
                                 ws_aux_concat_.as<__nv_bfloat16>(),
                                 aux_n0, kDfNumTaps * kHidden, 0, stream_main_);
                g_pp_meter.mark("end", stream_main_);
            }
        }

        const float* blk_out_scale = nullptr;
        const float* blk_tok_scale = nullptr;
        const bool defer_blk_sc = (T > 64 && lw.mlp_hc.up.dtype == DenseDType::FP8);
        if (!lw.is_qsa) {
            int gi = gdn_idx_of(l);
            float* S_ptr = slot.gdn_S.as<float>() + static_cast<size_t>(gi) * kGdnVHeads * 128 * 128;
            __nv_bfloat16* C_ptr = slot.gdn_conv.as<__nv_bfloat16>() + static_cast<size_t>(gi) * 3 * kGdnQKVDim;
            g_pp_meter.mark("gdn_forward", stream_main_);
            gdn_forward(cublas_main_, lw.gdn,
                        ws_mixed_.as<__nv_bfloat16>(),
                        ws_block_out_.as<__nv_bfloat16>(),
                        S_ptr, C_ptr,
                        ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                        ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                        ws_gdn_z_.as<__nv_bfloat16>(),
                        ws_gdn_a_.as<float>(),
                        ws_gdn_b_.as<float>(),
                        ws_gdn_outv_.as<__nv_bfloat16>(),
                        fp8_scr, ws_shared_big_.ptr,
                        update_state ? nullptr : &gdn_traces_[slot.slot_id][gi],
                        T, update_state, stream_main_, false, nullptr,
                        defer_blk_sc ? &blk_out_scale : nullptr,
                        defer_blk_sc ? &blk_tok_scale : nullptr,
                        attn_mixed_preamax,
                        ws_gdn_out_sc_.as<float>());
            g_pp_meter.mark("end", stream_main_);
        } else {
            int qi = qsa_idx_of(l);
            g_pp_meter.mark("qsa_forward", stream_main_);
            qsa_forward(cublas_main_, lw.qsa,
                        slot.qsa_cache[qi],
                        ws_mixed_.as<__nv_bfloat16>(),
                        ws_block_out_.as<__nv_bfloat16>(),
                        ws_qsa_qgate_.as<__nv_bfloat16>(),
                        ws_qsa_k_.as<__nv_bfloat16>(),
                        ws_qsa_v_.as<__nv_bfloat16>(),
                        ws_qsa_iqk_.as<__nv_bfloat16>(),
                        ws_qsa_attn_.as<__nv_bfloat16>(),
                        ws_shared_big_.ptr,
                        ws_shared_big_.bytes,
                        ws_qsa_topk_.as<int32_t>(),
                        ws_qsa_split_o_.as<float>(),
                        ws_qsa_split_ml_.as<float>(),
                        fp8_scr, pos_start, T, !update_state, stream_main_,
                        graph ? &d_step_meta_.as<StepMeta>()->pos_start : nullptr,
                        d_mrope_pos3, mrope_stride, slot.mrope_delta,
                        graph ? &d_step_meta_.as<StepMeta>()->rope_delta : nullptr,
                        defer_blk_sc ? &blk_out_scale : nullptr,
                        attn_mixed_preamax);
            g_pp_meter.mark("end", stream_main_);
        }
        attn_mixed_preamax = false;

        g_pp_meter.mark("hc4_inject_and_mix", stream_main_);
        hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                           cur_hyper,
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(),
                           ws_hc_xn_.as<__nv_bfloat16>(),
                           ws_hc_down_.as<__nv_bfloat16>(),
                           ws_hc_up_.as<__nv_bfloat16>(),
                           fp8_scr, T, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr,
                           nullptr, nullptr, nullptr, blk_out_scale,
                           nullptr, blk_tok_scale);
        g_pp_meter.mark("end", stream_main_);

        static const bool moe_pf_fuse_hc4 = []() {
            const char* e = std::getenv("PICO_MOE_PREFILL_FUSE_HC4");
            return e ? (std::atoi(e) != 0) : true;
        }();
        const bool fuse_pf_hc4 = moe_pf_fuse_hc4 && (T > 128) && (l + 1 < end) &&
                                 !weights_.layers[l + 1].has_ple &&
                                 (weights_.layers[l + 1].attn_hc.up.dtype == DenseDType::FP8);
        MoePrefillCombineSrc moe_pf_src{};
        g_pp_meter.mark("moe_forward", stream_main_);
        moe_forward(cublas_main_, lw.moe, moe_ws_,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_block_out_.as<__nv_bfloat16>(),
                    fp8_scr, ws_shared_big_.ptr, T, stream_main_, false,
                    fuse_pf_hc4 ? &moe_pf_src : nullptr);
        g_pp_meter.mark("end", stream_main_);

        if (l + 1 < end && !weights_.layers[l + 1].has_ple) {
            g_pp_meter.mark("hc4_inject_and_mix", stream_main_);
            hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                               cur_hyper,
                               ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(),
                               ws_hc_down_.as<__nv_bfloat16>(),
                               ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T, stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr,
                               nullptr, nullptr, nullptr, nullptr,
                               (moe_pf_src.dn_out != nullptr) ? &moe_pf_src : nullptr,
                               nullptr,
                               (T > 64) ? lt_context().d_part_amax : nullptr,
                               &attn_mixed_preamax);
            g_pp_meter.mark("end", stream_main_);
            attn_mixed_ready = true;
        } else {
            g_pp_meter.mark("hc4_inject_add", stream_main_);
            hc4_inject_add(cur_hyper,
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(), T, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr);
            g_pp_meter.mark("end", stream_main_);
            attn_mixed_ready = false;
            attn_mixed_preamax = false;
        }

        if (stage == 1 && split_l > 20 && l == 19 && capture_aux) {
            const int aux_n = std::min(kDfWindow, std::max(0, T - aux_start));
            if (aux_n > 0) {
                CUDA_CHECK(cudaMemcpyAsync(cur_auxwire,
                                           ws_mixed_.as<__nv_bfloat16>() + static_cast<size_t>(aux_start) * kHidden,
                                           static_cast<size_t>(aux_n) * kHidden * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_main_));
            }
        } else if (stage == 2 && capture_aux && ws_aux_concat_.ptr) {
            int tap = df_tap_slot(l);
            if (tap >= 0) {
                const int aux_n = std::min(kDfWindow, std::max(0, T - aux_start));
                if (aux_n > 0) {
                    g_pp_meter.mark("hc4_copy_aux_tap", stream_main_);
                    hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>() + static_cast<size_t>(aux_start) * kHidden,
                                     ws_aux_concat_.as<__nv_bfloat16>(),
                                     aux_n, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
                    g_pp_meter.mark("end", stream_main_);
                }
            }
        }
    }

    if (!compute_logits) {
        finish();
        g_pp_meter.report(T, stage);
        return;
    }
    if (logits_last_only) {
        const __nv_bfloat16* last_hy = cur_hyper + static_cast<size_t>(T - 1) * kHCDim;
        g_pp_meter.mark("hc4_mix", stream_main_);
        hc4_mix(cublas_main_, weights_.final_hc,
                last_hy, ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, 1, stream_main_);
        g_pp_meter.mark("end", stream_main_);
        g_pp_meter.mark("lm_head_f32", stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                    ws_logits_f32_.as<float>(), 1, fp8_scr, stream_main_);
        g_pp_meter.mark("end", stream_main_);
    } else {
        g_pp_meter.mark("hc4_mix", stream_main_);
        hc4_mix(cublas_main_, weights_.final_hc,
                cur_hyper, ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T, stream_main_);
        g_pp_meter.mark("end", stream_main_);
        g_pp_meter.mark("lm_head_f32", stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                    ws_logits_f32_.as<float>(), T, fp8_scr, stream_main_);
        g_pp_meter.mark("end", stream_main_);
    }
    finish();
    g_pp_meter.report(T, stage);
}

// ============================================================================
// Dual-Thor PP=2 Stage 1 Worker & Stage 2 Head Runtime (PdBench)
// ============================================================================
namespace {

struct PpPacket {
    int B, N, cut, sid[8], pos[8];
    DfTreePack tp[8];
};

struct PpAccepted {
    int count[8];
    uint8_t path[8][kMaxTreeNodes];
};

void fill_tree_topology_meta(BatchStepMeta& m, int b, const DfTreePack& tp, int N) {
    auto walk_back = [&](int node, int steps) -> int8_t {
        int cur = node;
        for (int s = 0; s < steps; ++s) {
            if (cur < 0) cur -= 1;
            else {
                int p = static_cast<int>(tp.parent[cur]);
                cur = (p >= 0) ? p : -1;
            }
        }
        return static_cast<int8_t>(cur);
    };
    uint16_t anc[kMaxTreeNodes] = {};
    for (int i = 0; i < N; ++i) {
        m.tree_parent[b][i] = tp.parent[i];
        m.tree_depth[b][i]  = tp.depth[i];
        const int p = static_cast<int>(tp.parent[i]);
        anc[i] = static_cast<uint16_t>(((p >= 0) ? anc[p] : 0u) | (1u << i));
        m.tree_anc_mask[b][i] = anc[i];
        for (int k = 0; k < 4; ++k) {
            m.tree_gdn_tap[b][i][k] = walk_back(i, 3 - k);
            m.tree_ple_tap[b][i][k] = walk_back(i, (3 - k) * 3);
        }
    }
}

} // namespace

struct PpImpl {
    using S = Engine::ActiveSession;

    static void commit_tree(Engine& e, int stage, PpPacket& q, PpAccepted& y, int bank = 0) {
        int base = 32 * bank;
        int B = q.B, N = q.N;
        auto st = e.stream_main_;
        auto& m = *e.h_commit_meta_;
        e.fill_batch_meta_pointers(m, B, q.sid, true, N);
        if (base) {
            for (auto& t : m.qsa_tree_kv) {
                if (t.k_fp8) {
                    t.k_fp8 += base * 512;
                    t.v_fp8 += base * 512;
                    t.k_scale += base * 2;
                    t.v_scale += base * 2;
                } else {
                    t.k_bf16 += base * 512;
                    t.v_bf16 += base * 512;
                }
                t.idx_k_comp += base * 512;
                t.idx_k_raw += base * 128;
            }
        }
        for (int j = 0; j < B; ++j) {
            if (base) {
                for (int l = 0; l < kGdnLayers; ++l) {
                    auto& t = m.gdn_trace[l][j];
                    t.qkv_raw += static_cast<size_t>(base) * kGdnQKVDim;
                    t.k_norm += base * 2048;
                    t.v_val += base * 4096;
                    t.g_val += base * 32;
                    t.beta += base * 32;
                }
            }
            int take = y.count[j];
            require_pp(take >= 1 && take <= N, "PP path length");
            auto& sl = e.slots_.at(q.sid[j]);
            int parent = -1;
            for (int k = 0; k < take; ++k) {
                int node = y.path[j][k];
                require_pp(node < N && q.tp[j].parent[node] == parent, "PP tree path");
                parent = node;
                if (stage == 2 && sl.ckpts[0].pos >= 64 && static_cast<int>(sl.cached_tokens.size()) == q.pos[j] + k) {
                    sl.cached_tokens.push_back(q.tp[j].tok[node]);
                }
                sl.prev_tokens[0] = sl.prev_tokens[1];
                sl.prev_tokens[1] = q.tp[j].tok[node];
            }
            m.pos_start[j] = q.pos[j];
            m.n_commit[j] = take;
            std::memcpy(m.commit_path[j], y.path[j], kMaxTreeNodes);
            sl.seq_len = q.pos[j] + take;
        }
        CUDA_CHECK(cudaMemcpyAsync(e.d_commit_meta_.ptr, &m, sizeof(m), cudaMemcpyHostToDevice, st));
        const int split_c = pp_wire::pp_split_layer();
        static cudaGraphExec_t tab[4][9][17][2]{};
        auto& cg = tab[split_c - 20][B][N][bank];
        if (!cg) {
            auto* dm = e.d_commit_meta_.as<BatchStepMeta>();
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (stage == 1) {
                ple_commit_batch_meta(dm, e.ws_ple_gnorm_.as<__nv_bfloat16>() + base * kHCDim, B, N, st);
            }
            for (int l = (stage == 1 ? 0 : split_c); l < (stage == 1 ? split_c : 40); ++l) {
                if (is_qsa_layer(l)) {
                    qsa_commit_tree_batch_meta(dm, e.weights_.layers[l].qsa.idx_k_norm, qsa_idx_of(l), B, N, st);
                } else {
                    gdn_commit_batch_meta(dm, gdn_idx_of(l), B, st);
                }
            }
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            pdl_upgrade_graph(g);
            CUDA_CHECK(cudaGraphInstantiate(&cg, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(cg, st));
        if (stage == 2) {
            DFlash2KvRing* rings[8];
            int ord[8];
            for (int j = 0; j < B; ++j) {
                rings[j] = &e.slots_.at(q.sid[j]).df_ring;
                ord[j] = j;
            }
            dflash2_materialize_ctx_kv_batch(e.cublas_main_, e.weights_.dflash2, rings, e.df2_ws_,
                                             e.ws_aux_concat_.as<__nv_bfloat16>(),
                                             e.ws_fp8_dequant_.as<__nv_bfloat16>(),
                                             B, N, ord, q.pos, y.count, st, y.path);
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
    }

    static void body(Engine& e, int stage, int B, int blk, int base, bool greedy) {
        const bool update_state = false, capture_aux = (stage == 2), is_tree = true, defer_gdn = false;
        const int T_tot = B * blk;
        __nv_bfloat16* fp8_scr = e.ws_fp8_dequant_.as<__nv_bfloat16>();
        const BatchStepMeta* dm = e.d_batch_meta_.as<BatchStepMeta>();
        bool attn_mixed_ready = false;

        ensure_auxwire();
        const int split_l = pp_wire::pp_split_layer();
        if (stage == 1) {
            g_pp_meter.mark("forward_target_batch_l0_body", e.stream_main_);
            e.forward_target_batch_l0_body(B, blk, false, false, true);
            g_pp_meter.mark("end", e.stream_main_);
        }
        if (stage == 2 && split_l > 20 && e.ws_aux_concat_.ptr) {
            hc4_copy_aux_tap(g_auxwire,
                             e.ws_aux_concat_.as<__nv_bfloat16>() + static_cast<size_t>(base) * kHidden * kDfNumTaps,
                             T_tot, kDfNumTaps * kHidden, 0, e.stream_main_);
        }
        const int end = (stage == 1) ? split_l : kLayers;
        for (int l = (stage == 1 ? 1 : split_l); l < end; ++l) {
            const LayerWeights& lw = e.weights_.layers[l];

            if (lw.has_ple) {
                g_pp_meter.mark("ple_forward", e.stream_main_);
                ple_forward_batch_meta(e.cublas_main_, lw.ple,
                                       e.ws_ple_emb_.as<__nv_bfloat16>(),
                                       e.ws_hyper_.as<__nv_bfloat16>(),
                                       dm,
                                       e.ws_ple_key_.as<__nv_bfloat16>(),
                                       e.ws_ple_val_.as<__nv_bfloat16>(),
                                       e.ws_ple_gated_.as<__nv_bfloat16>(),
                                       update_state ? e.ws_ple_gnorm_pf_.as<__nv_bfloat16>()
                                                    : (e.ws_ple_gnorm_.as<__nv_bfloat16>() + static_cast<size_t>(base) * kHCDim),
                                       fp8_scr, B, blk, update_state, e.stream_main_);
                g_pp_meter.mark("end", e.stream_main_);
                attn_mixed_ready = false;
            }

            if (!attn_mixed_ready) {
                g_pp_meter.mark("hc4_mix", e.stream_main_);
                hc4_mix(e.cublas_main_, lw.attn_hc,
                        e.ws_hyper_.as<__nv_bfloat16>(),
                        e.ws_mixed_.as<__nv_bfloat16>(),
                        e.ws_inject_w_.as<float>(),
                        e.ws_hc_xn_.as<__nv_bfloat16>(),
                        e.ws_hc_down_.as<__nv_bfloat16>(),
                        e.ws_hc_up_.as<__nv_bfloat16>(),
                        fp8_scr, T_tot, e.stream_main_, false);
                g_pp_meter.mark("end", e.stream_main_);
            }

            if (stage == 2 && split_l == 20 && l == 20) {
                g_pp_meter.mark("hc4_copy_aux_tap", e.stream_main_);
                hc4_copy_aux_tap(e.ws_mixed_.as<__nv_bfloat16>(),
                                 e.ws_aux_concat_.as<__nv_bfloat16>() + static_cast<size_t>(base) * kHidden * kDfNumTaps,
                                 T_tot, kDfNumTaps * kHidden, 0, e.stream_main_);
                g_pp_meter.mark("end", e.stream_main_);
            }

            if (!lw.is_qsa) {
                g_pp_meter.mark("gdn_forward", e.stream_main_);
                gdn_forward_batch_meta(e.cublas_main_, lw.gdn,
                                       e.ws_mixed_.as<__nv_bfloat16>(),
                                       e.ws_block_out_.as<__nv_bfloat16>(),
                                       dm, gdn_idx_of(l),
                                       e.ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                                       e.ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                       e.ws_gdn_z_.as<__nv_bfloat16>(),
                                       e.ws_gdn_a_.as<float>(),
                                       e.ws_gdn_b_.as<float>(),
                                       e.ws_gdn_outv_.as<__nv_bfloat16>(),
                                       fp8_scr, e.ws_shared_big_.ptr,
                                       B, blk, update_state, e.stream_main_, defer_gdn, is_tree);
                g_pp_meter.mark("end", e.stream_main_);
            } else {
                g_pp_meter.mark("qsa_forward", e.stream_main_);
                qsa_forward_batch_meta(e.cublas_main_, lw.qsa, dm, qsa_idx_of(l),
                                       e.ws_mixed_.as<__nv_bfloat16>(),
                                       e.ws_block_out_.as<__nv_bfloat16>(),
                                       e.ws_qsa_qgate_.as<__nv_bfloat16>(),
                                       e.ws_qsa_k_.as<__nv_bfloat16>(),
                                       e.ws_qsa_v_.as<__nv_bfloat16>(),
                                       e.ws_qsa_iqk_.as<__nv_bfloat16>(),
                                       e.ws_qsa_attn_.as<__nv_bfloat16>(),
                                       e.ws_shared_big_.ptr,
                                       e.ws_qsa_topk_.as<int32_t>(),
                                       e.ws_qsa_split_o_.as<float>(),
                                       e.ws_qsa_split_ml_.as<float>(),
                                       fp8_scr, B, blk, !update_state, e.stream_main_, is_tree);
                g_pp_meter.mark("end", e.stream_main_);
            }

            g_pp_meter.mark("hc4_inject_and_mix", e.stream_main_);
            hc4_inject_and_mix(e.cublas_main_, lw.mlp_hc,
                               e.ws_hyper_.as<__nv_bfloat16>(),
                               e.ws_block_out_.as<__nv_bfloat16>(),
                               e.ws_mixed_.as<__nv_bfloat16>(),
                               e.ws_inject_w_.as<float>(),
                               e.ws_hc_xn_.as<__nv_bfloat16>(),
                               e.ws_hc_down_.as<__nv_bfloat16>(),
                               e.ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T_tot, e.stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr);
            g_pp_meter.mark("end", e.stream_main_);

            static const bool moe_fuse_hc4 = []() {
                const char* ev = std::getenv("PICO_MOE_FUSE_HC4");
                return ev ? (std::atoi(ev) != 0) : false;
            }();
            const bool fuse_m1_hc4 = moe_fuse_hc4 && (T_tot == 1) && (l + 1 < end) &&
                                     !e.weights_.layers[l + 1].has_ple &&
                                     (lw.moe.shared_gate.dtype == DenseDType::FP8 &&
                                      lw.moe.shared_up.dtype == DenseDType::FP8 &&
                                      lw.moe.shared_down.dtype == DenseDType::FP8) &&
                                     (e.weights_.layers[l + 1].attn_hc.down.dtype == DenseDType::FP8);
            g_pp_meter.mark("moe_forward", e.stream_main_);
            moe_forward(e.cublas_main_, lw.moe, e.moe_ws_,
                        e.ws_mixed_.as<__nv_bfloat16>(),
                        e.ws_block_out_.as<__nv_bfloat16>(),
                        fp8_scr, e.ws_shared_big_.ptr, T_tot, e.stream_main_, fuse_m1_hc4);
            g_pp_meter.mark("end", e.stream_main_);

            if (l + 1 < end && !e.weights_.layers[l + 1].has_ple) {
                g_pp_meter.mark("hc4_inject_and_mix", e.stream_main_);
                hc4_inject_and_mix(e.cublas_main_, e.weights_.layers[l + 1].attn_hc,
                                   e.ws_hyper_.as<__nv_bfloat16>(),
                                   e.ws_block_out_.as<__nv_bfloat16>(),
                                   e.ws_mixed_.as<__nv_bfloat16>(),
                                   e.ws_inject_w_.as<float>(),
                                   e.ws_hc_xn_.as<__nv_bfloat16>(),
                                   e.ws_hc_down_.as<__nv_bfloat16>(),
                                   e.ws_hc_up_.as<__nv_bfloat16>(),
                                   fp8_scr, T_tot, e.stream_main_,
                                   lw.has_ablate ? &lw.ablate : nullptr,
                                   fuse_m1_hc4 ? e.moe_ws_.out_f32 : nullptr,
                                   fuse_m1_hc4 ? e.moe_ws_.sh_down : nullptr,
                                   fuse_m1_hc4 ? e.moe_ws_.sh_gate_s : nullptr);
                g_pp_meter.mark("end", e.stream_main_);
                attn_mixed_ready = true;
            } else {
                g_pp_meter.mark("hc4_inject_add", e.stream_main_);
                hc4_inject_add(e.ws_hyper_.as<__nv_bfloat16>(),
                               e.ws_block_out_.as<__nv_bfloat16>(),
                               e.ws_inject_w_.as<float>(), T_tot, e.stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr);
                g_pp_meter.mark("end", e.stream_main_);
                attn_mixed_ready = false;
            }

            if (stage == 1 && split_l > 20 && l == 19) {
                CUDA_CHECK(cudaMemcpyAsync(g_auxwire, e.ws_mixed_.ptr,
                                           static_cast<size_t>(T_tot) * kHidden * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, e.stream_main_));
            } else if (capture_aux && e.ws_aux_concat_.ptr) {
                int tap = df_tap_slot(l);
                if (tap >= 0) {
                    g_pp_meter.mark("hc4_copy_aux_tap", e.stream_main_);
                    hc4_copy_aux_tap(e.ws_mixed_.as<__nv_bfloat16>(),
                                     e.ws_aux_concat_.as<__nv_bfloat16>() + static_cast<size_t>(base) * kHidden * kDfNumTaps,
                                     T_tot, kDfNumTaps * kHidden, tap * kHidden, e.stream_main_);
                    g_pp_meter.mark("end", e.stream_main_);
                }
            }
        }

        if (stage == 1) return;
        g_pp_meter.mark("hc4_mix", e.stream_main_);
        hc4_mix(e.cublas_main_, e.weights_.final_hc,
                e.ws_hyper_.as<__nv_bfloat16>(), e.ws_mixed_.as<__nv_bfloat16>(), nullptr,
                e.ws_hc_xn_.as<__nv_bfloat16>(), e.ws_hc_down_.as<__nv_bfloat16>(),
                e.ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T_tot, e.stream_main_);
        g_pp_meter.mark("end", e.stream_main_);

        if (greedy) {
            g_pp_meter.mark("lm_argmax", e.stream_main_);
            lm_head_argmax_f32(e.cublas_main_, e.weights_.lm_head, e.ws_mixed_.as<__nv_bfloat16>(),
                               e.ws_argmax_out_.as<int32_t>(), T_tot, fp8_scr, e.ws_shared_big_.ptr,
                               e.ws_logits_f32_.as<float>(), e.stream_main_);
            g_pp_meter.mark("end", e.stream_main_);
        } else {
            g_pp_meter.mark("lm_head_f32", e.stream_main_);
            lm_head_f32(e.cublas_main_, e.weights_.lm_head, e.ws_mixed_.as<__nv_bfloat16>(),
                        e.ws_logits_f32_.as<float>(), T_tot, fp8_scr, e.stream_main_);
            g_pp_meter.mark("end", e.stream_main_);
        }
    }

    static void packed(Engine& e, int stage, PpPacket& q, int first, int B,
                       bool greedy = false, int bank = 0, const uint16_t* pre_ple = nullptr) {
        const int base = first * q.N + 32 * bank;
        int N = q.N, *slots = q.sid + first;
        int ids[64];
        auto st = e.stream_main_;
        auto& m = *e.h_batch_meta_;
        e.fill_batch_meta_pointers(m, B, slots, true, N);
        int prev[8][2];
        for (int j = 0; j < B; ++j) {
            fill_tree_topology_meta(m, j, q.tp[first + j], N);
            std::copy_n(q.tp[first + j].tok, N, ids + j * N);
            if (base) {
                for (int l = 0; l < kGdnLayers; ++l) {
                    auto& t = m.gdn_trace[l][j];
                    t.qkv_raw += static_cast<size_t>(base) * kGdnQKVDim;
                    t.k_norm += base * 2048;
                    t.v_val += base * 4096;
                    t.g_val += base * 32;
                    t.beta += base * 32;
                }
            }
            auto& sl = e.slots_.at(slots[j]);
            m.pos_start[j] = sl.seq_len;
            m.gdn_pending[j] = 0;
            prev[j][0] = sl.prev_tokens[0];
            prev[j][1] = sl.prev_tokens[1];
        }
        if (base) {
            for (auto& t : m.qsa_tree_kv) {
                if (t.k_fp8) {
                    t.k_fp8 += base * 512;
                    t.v_fp8 += base * 512;
                    t.k_scale += base * 2;
                    t.v_scale += base * 2;
                } else {
                    t.k_bf16 += base * 512;
                    t.v_bf16 += base * 512;
                }
                t.idx_k_comp += base * 512;
                t.idx_k_raw += base * 128;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(e.d_batch_meta_.ptr, &m, sizeof(m), cudaMemcpyHostToDevice, st));
        if (stage == 1) {
            const uint16_t* ple_src = pre_ple;
            if (!ple_src) {
                e.weights_.ple_disk.lookup_bf16_tree_batch(B, prev, ids, m.tree_parent, N, e.h_ple_dec_pinned_);
                ple_src = e.h_ple_dec_pinned_;
            }
            CUDA_CHECK(cudaMemcpyAsync(e.ws_token_ids_.ptr, ids, B * N * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(e.ws_ple_emb_.ptr, ple_src,
                                       static_cast<size_t>(B) * N * kPleEmbedDim * 2,
                                       cudaMemcpyHostToDevice, st));
        }
        g_pp_meter.begin(B);
        static cudaGraphExec_t graphs[4][9][17][9][2]{};
        auto& g = graphs[pp_wire::pp_split_layer() - 20][B][N][bank ? 8 : first][greedy];
        if (!g) {
            g_pp_meter.active = false;
            cudaGraph_t cap = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body(e, stage, B, N, base, greedy);
            CUDA_CHECK(cudaStreamEndCapture(st, &cap));
            pdl_upgrade_graph(cap);
            CUDA_CHECK(cudaGraphInstantiate(&g, cap, 0));
            CUDA_CHECK(cudaGraphDestroy(cap));
        }
        if (g_pp_meter.active) {
            body(e, stage, B, N, base, greedy);
            g_pp_meter.report(B, stage);
        } else {
            CUDA_CHECK(cudaGraphLaunch(g, st));
        }
    }

    static void draft(Engine& e, S** batch, PpPacket& q) {
        const int B = q.B, N = q.N;
        auto& m = *e.h_batch_meta_;
        const DraftVocabWindow* win[8] = {};
        int32_t roots[8] = {};
        for (int j = 0; j < B; ++j) {
            win[j] = &batch[j]->vocab_win;
            roots[j] = m.anchor_token[j];
        }
        m.df_vocab = select_batch_draft_vocab_plan(win, roots, B, 2);
        e.launch_df2_tree_batch_graph(B, N);
        CUDA_CHECK(cudaMemcpyAsync(q.tp, e.df2_ws_.tree_out, B * sizeof(DfTreePack),
                                   cudaMemcpyDeviceToHost, e.stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(e.stream_main_));
        for (int j = 0; j < B; ++j) {
            auto& r = *batch[j];
            auto& t = q.tp[j];
            if (!r.spec_lookup_en) continue;
            SpecTreePackView v{}, out{};
            for (int k = 0; k < N; ++k) {
                v.tok[k] = t.tok[k];
                v.parent[k] = t.parent[k];
                v.depth[k] = t.depth[k];
                v.node_prob[k] = t.node_prob[k];
            }
            const int max_d = (N > 8) ? 11 : 7;
            const int n = fuse_lookup_into_ddtree(v, N, r.lookup_idx, r.lookup_model, N, max_d, out, r.lookup_trace);
            if (!r.lookup_trace.active || n != N) continue;
            for (int k = 0; k < N; ++k) {
                t.tok[k] = out.tok[k];
                t.parent[k] = out.parent[k];
                t.depth[k] = out.depth[k];
                t.node_prob[k] = out.node_prob[k];
            }
        }
    }

    inline static int resume_tip[8] = {};

    static void save_turn(Engine& e, int fd, S** batch, int count) {
        for (int j = 0; j < count; ++j) {
            auto& r = *batch[j];
            if (r.phase != S::Phase::DONE || !r.images.empty()) continue;
            auto& sl = e.slots_.at(r.slot_id);
            const int n = sl.seq_len;
            if (sl.ckpts[0].pos < 64 || n <= sl.ckpts[0].pos || n >= e.cfg_.max_context ||
                static_cast<int>(sl.cached_tokens.size()) != n || !sl.ckpts[1].has_df_ring) {
                continue;
            }
            int save[3] = {-7, r.slot_id, n};
            io_exact(fd, true, save, sizeof(save));
            e.save_checkpoint(sl, 1, n, true, std::max(0, n - kDfWindow));
        }
    }

    struct RxRing {
        static constexpr int kMaxWireTok = 12288;
        static constexpr int kSlots = 4;
        pp_wire::PinnedBuf comp[kSlots];
        pp_wire::PinnedBuf hyper[kSlots];
        pp_wire::PinnedBuf aux[kSlots];
        __nv_bfloat16* d_hyper_slot[kSlots]{};
        __nv_bfloat16* d_aux_slot[kSlots]{};
        cudaEvent_t ev_h2d[kSlots]{};
        cudaEvent_t ev_unpacked[kSlots]{};
        cudaEvent_t ev_consumed[kSlots]{};
        cudaStream_t stream_rx_dma = nullptr;
        bool inited = false;

        struct Frame {
            int h[3]{};
            int aux_count = 0;
            int ring = 0;
            bool in_dev_slot = false;
        };

        std::thread th;
        std::mutex mu;
        std::condition_variable cv_free, cv_ready;
        std::deque<Frame> ready_q;
        bool slot_busy[kSlots]{};
        int write_idx = 0;
        int active_fd = -1;
        std::atomic<bool> stop{false};
        std::string err;

        ~RxRing() {
            teardown();
            if (inited) {
                int dev = 0;
                if (cudaGetDevice(&dev) == cudaSuccess) {
                    for (int r = 0; r < kSlots; ++r) {
                        if (ev_h2d[r]) cudaEventDestroy(ev_h2d[r]);
                        if (ev_unpacked[r]) cudaEventDestroy(ev_unpacked[r]);
                        if (ev_consumed[r]) cudaEventDestroy(ev_consumed[r]);
                        if (d_hyper_slot[r]) cudaFree(d_hyper_slot[r]);
                        if (d_aux_slot[r]) cudaFree(d_aux_slot[r]);
                    }
                    if (stream_rx_dma) cudaStreamDestroy(stream_rx_dma);
                }
                inited = false;
            }
        }

        void init_buffers() {
            if (inited) return;
            pp_wire::verify_gpu_wire_codec_self_test();
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream_rx_dma, cudaStreamNonBlocking));
            for (int r = 0; r < kSlots; ++r) {
                comp[r].alloc(static_cast<size_t>(kMaxWireTok) * kHCDim * 2 + 262144);
                hyper[r].alloc(static_cast<size_t>(kMaxWireTok) * kHCDim * 2);
                aux[r].alloc(4096ull * kHidden * 2);
                CUDA_CHECK(cudaMalloc(&d_hyper_slot[r], static_cast<size_t>(kMaxWireTok) * kHCDim * 2));
                CUDA_CHECK(cudaMalloc(&d_aux_slot[r], 4096ull * kHidden * 2));
                CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d[r], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&ev_unpacked[r], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&ev_consumed[r], cudaEventDisableTiming));
            }
            fprintf(stderr, "[pico-qwen4-pp2] Stage 2 RxRing 4-slot async stream_rx_dma + GPU 0-bit codec verified\n");
            inited = true;
        }

        void teardown() {
            int fd_to_close = -1;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop.store(true, std::memory_order_release);
                fd_to_close = active_fd;
            }
            if (fd_to_close >= 0) shutdown(fd_to_close, SHUT_RDWR);
            cv_free.notify_all();
            cv_ready.notify_all();
            if (th.joinable()) th.join();
            if (stream_rx_dma) {
                cudaError_t se = cudaStreamSynchronize(stream_rx_dma);
                (void)se;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                ready_q.clear();
                for (int r = 0; r < kSlots; ++r) slot_busy[r] = false;
                write_idx = 0;
                active_fd = -1;
                stop.store(false, std::memory_order_release);
                err.clear();
            }
        }

        void attach(int fd) {
            init_buffers();
            if (active_fd == fd && th.joinable() && err.empty()) return;
            teardown();
            {
                std::lock_guard<std::mutex> lk(mu);
                active_fd = fd;
            }
            th = std::thread([this, fd]() {
                CUDA_CHECK(cudaSetDevice(0));
                try {
                    for (;;) {
                        int r = write_idx;
                        write_idx = (write_idx + 1) % kSlots;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_free.wait(lk, [&]() { return !slot_busy[r] || stop.load(std::memory_order_acquire); });
                            if (stop.load(std::memory_order_acquire)) break;
                            slot_busy[r] = true;
                        }
                        CUDA_CHECK(cudaEventSynchronize(ev_h2d[r]));
                        CUDA_CHECK(cudaEventSynchronize(ev_consumed[r]));

                        int hdr[4]{};
                        io_exact(fd, false, hdr, sizeof(hdr));
                        auto t_r0 = Clock::now();
                        const int count = std::abs(hdr[2]);
                        require_pp(hdr[2] >= -64 && count >= 1 && count <= kMaxWireTok, "PP wire count");
                        const uint32_t u3 = static_cast<uint32_t>(hdr[3]);
                        const bool has_aux = (u3 & pp_wire::kWireFlagAux) != 0u;
                        const bool is_gpu  = (u3 & pp_wire::kWireFlagGpu) != 0u;
                        const uint32_t comp_sz = (u3 & pp_wire::kWireSizeMask);
                        const size_t raw_bytes = static_cast<size_t>(count) * kHCDim * 2;
                        const bool to_dev_slot = (hdr[0] >= 0);

                        double recv_ms = 0.0, dec_ms = 0.0;
                        if (is_gpu && comp_sz > 0) {
                            require_pp(comp_sz <= comp[r].cap - 16, "PP GPU comp_sz");
                            io_exact(fd, false, comp[r].ptr, comp_sz);
                            pp_wire::arm_quickack(fd);
                            recv_ms = elapsed_ms(t_r0);
                        } else if (comp_sz > 0) {
                            require_pp(comp_sz <= comp[r].cap - 16, "PP CPU comp_sz");
                            io_exact(fd, false, comp[r].ptr, comp_sz);
                            pp_wire::arm_quickack(fd);
                            recv_ms = elapsed_ms(t_r0);
                            auto t_d0 = Clock::now();
                            std::memset(comp[r].ptr + comp_sz, 0, 16);
                            pp_wire::bf16_hc4_decompress(comp[r].ptr, comp_sz, reinterpret_cast<uint16_t*>(hyper[r].ptr), count);
                            dec_ms = elapsed_ms(t_d0);
                        } else {
                            io_exact(fd, false, hyper[r].ptr, raw_bytes);
                            pp_wire::arm_quickack(fd);
                            recv_ms = elapsed_ms(t_r0);
                        }

                        int aux_cnt = 0;
                        if (has_aux) {
                            if (hdr[0] == -1) {
                                aux_cnt = count;
                            } else {
                                io_exact(fd, false, &aux_cnt, 4);
                                require_pp(aux_cnt > 0 && aux_cnt <= std::min(kDfWindow, count), "PP rx aux_cnt");
                            }
                            io_exact(fd, false, aux[r].ptr, static_cast<size_t>(aux_cnt) * kHidden * 2);
                            pp_wire::arm_quickack(fd);
                        }

                        bool in_dev = false;
                        if (is_gpu && comp_sz > 0) {
                            pp_wire::validate_gpu_hc4_packet(comp[r].ptr, comp_sz, count);
                            pp_wire::launch_gpu_hc4_unpack(
                                comp[r].d_ptr, count,
                                reinterpret_cast<uint16_t*>(d_hyper_slot[r]), stream_rx_dma);
                            if (aux_cnt > 0) {
                                CUDA_CHECK(cudaMemcpyAsync(d_aux_slot[r], aux[r].ptr,
                                                           static_cast<size_t>(aux_cnt) * kHidden * 2,
                                                           cudaMemcpyHostToDevice, stream_rx_dma));
                            }
                            CUDA_CHECK(cudaEventRecord(ev_unpacked[r], stream_rx_dma));
                            in_dev = true;
                        } else if (to_dev_slot) {
                            CUDA_CHECK(cudaMemcpyAsync(d_hyper_slot[r], hyper[r].ptr, raw_bytes,
                                                       cudaMemcpyHostToDevice, stream_rx_dma));
                            if (aux_cnt > 0) {
                                CUDA_CHECK(cudaMemcpyAsync(d_aux_slot[r], aux[r].ptr,
                                                           static_cast<size_t>(aux_cnt) * kHidden * 2,
                                                           cudaMemcpyHostToDevice, stream_rx_dma));
                            }
                            CUDA_CHECK(cudaEventRecord(ev_unpacked[r], stream_rx_dma));
                            in_dev = true;
                        }

                        if (count >= 1024 && pp_prof_enabled()) {
                            fprintf(stderr, "[pp_rx] pos=%d n=%d tcp_recv=%.1fms decomp=%.1fms gpu=%d\n",
                                    hdr[1], count, recv_ms, dec_ms, static_cast<int>(is_gpu));
                        }

                        Frame fr;
                        fr.h[0] = hdr[0]; fr.h[1] = hdr[1]; fr.h[2] = hdr[2];
                        fr.aux_count = aux_cnt;
                        fr.ring = r;
                        fr.in_dev_slot = in_dev;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            ready_q.push_back(fr);
                        }
                        cv_ready.notify_one();
                    }
                } catch (const std::exception& ex) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        err = ex.what();
                        stop.store(true, std::memory_order_release);
                    }
                    cv_ready.notify_all();
                }
            });
        }

        Frame pop_raw() {
            auto t_p0 = Clock::now();
            Frame fr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_ready.wait(lk, [&]() { return !ready_q.empty() || stop.load(std::memory_order_acquire); });
                if (ready_q.empty()) throw std::runtime_error(err.empty() ? "PP rx ring closed" : err);
                fr = ready_q.front();
                ready_q.pop_front();
            }
            const int count = std::abs(fr.h[2]);
            if (count >= 1024 && pp_prof_enabled()) {
                fprintf(stderr, "[pp_b] pos=%d n=%d pop_wait=%.1fms dev=%d\n",
                        fr.h[1], count, elapsed_ms(t_p0), static_cast<int>(fr.in_dev_slot));
            }
            return fr;
        }

        void release_dev_slot(int r, cudaStream_t st) {
            CUDA_CHECK(cudaEventRecord(ev_consumed[r], st));
            {
                std::lock_guard<std::mutex> lk(mu);
                slot_busy[r] = false;
            }
            cv_free.notify_one();
        }

        Frame pop_and_upload(void* d_hyper, cudaStream_t st) {
            Frame fr = pop_raw();
            const int count = std::abs(fr.h[2]);
            if (fr.in_dev_slot) {
                CUDA_CHECK(cudaStreamWaitEvent(st, ev_unpacked[fr.ring], 0));
                CUDA_CHECK(cudaMemcpyAsync(d_hyper, d_hyper_slot[fr.ring],
                                           static_cast<size_t>(count) * kHCDim * 2,
                                           cudaMemcpyDeviceToDevice, st));
                if (fr.aux_count > 0) {
                    ensure_auxwire();
                    CUDA_CHECK(cudaMemcpyAsync(g_auxwire, d_aux_slot[fr.ring],
                                               static_cast<size_t>(fr.aux_count) * kHidden * 2,
                                               cudaMemcpyDeviceToDevice, st));
                }
                release_dev_slot(fr.ring, st);
                return fr;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_hyper, hyper[fr.ring].ptr,
                                       static_cast<size_t>(count) * kHCDim * 2,
                                       cudaMemcpyHostToDevice, st));
            if (fr.aux_count > 0) {
                ensure_auxwire();
                CUDA_CHECK(cudaMemcpyAsync(g_auxwire, aux[fr.ring].ptr,
                                           static_cast<size_t>(fr.aux_count) * kHidden * 2,
                                           cudaMemcpyHostToDevice, st));
            }
            CUDA_CHECK(cudaEventRecord(ev_h2d[fr.ring], st));
            {
                std::lock_guard<std::mutex> lk(mu);
                slot_busy[fr.ring] = false;
            }
            cv_free.notify_one();
            return fr;
        }
    };
};

void PdBench::serve_stage1(Engine& e) {
    ensure_auxwire();
    pp_wire::verify_gpu_wire_codec_self_test();
    const auto& pcfg = pp_wire::pp_config();
    const int split_l = pcfg.split_layer;

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    require_pp(listen_fd >= 0, "PP Stage 1 socket() failed");
    int reuse = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in bind_addr{};
    require_pp(pp_wire::resolve_ipv4_addr(pcfg.bind_host, pcfg.port, bind_addr),
               "Invalid --pp-bind address");
    require_pp(bind(listen_fd, reinterpret_cast<sockaddr*>(&bind_addr), sizeof(bind_addr)) == 0 &&
               listen(listen_fd, 4) == 0,
               "PP Stage 1 bind/listen failed");

    in_addr allow_addr{};
    bool has_allow = false;
    if (!pcfg.allow_peer.empty()) {
        sockaddr_in tmp{};
        require_pp(pp_wire::resolve_ipv4_addr(pcfg.allow_peer, pcfg.port, tmp),
                   "Invalid --pp-allow-peer address");
        allow_addr = tmp.sin_addr;
        has_allow = true;
    }

    if (pcfg.bind_host == "0.0.0.0" && !has_allow && pcfg.auth_token.empty()) {
        fprintf(stderr,
                "[pico-qwen4-pp2] SECURITY WARNING: Stage 1 listening on 0.0.0.0:%d without --pp-allow-peer or --pp-token; "
                "use --pp-bind <LAN_IP> --pp-allow-peer <STAGE2_IP> --pp-token <SECRET> on shared networks.\n",
                pcfg.port);
    }
    fprintf(stderr, "[pico-qwen4-pp2] Stage 1 ready on %s:%d (layers 0..%d, max_slots=%d, wire_mode=%d, auth=%s, GPU 0-bit codec verified)\n",
            pcfg.bind_host.c_str(), pcfg.port, split_l - 1, e.config().max_slots, pp_wire::wire_omp_threads(),
            pcfg.auth_token.empty() ? "off" : "sha256");
    std::puts("STAGE_1_READY");
    std::fflush(stdout);

    constexpr int kMaxWireTok = 12288;
    constexpr int kTxRing = 6;
    cudaStream_t stream_tx_dma = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_tx_dma, cudaStreamNonBlocking));
    __nv_bfloat16* d_hyper_pf[2]{};
    __nv_bfloat16* d_auxwire_pf[2]{};
    cudaEvent_t ev_pf_done[2]{}, ev_hb_free[2]{};
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMalloc(&d_hyper_pf[b], static_cast<size_t>(kMaxWireTok) * kHCDim * 2));
        CUDA_CHECK(cudaMalloc(&d_auxwire_pf[b], 4096ull * kHidden * 2));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_done[b], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_hb_free[b], cudaEventDisableTiming));
    }

    pp_wire::PinnedBuf pin_hyper[kTxRing], pin_comp[kTxRing], pin_aux[kTxRing], pin_esc[kTxRing];
    uint32_t* d_esc_cnt[kTxRing]{};
    cudaEvent_t ev_d2h[kTxRing]{};
    for (int r = 0; r < kTxRing; ++r) {
        pin_hyper[r].alloc(static_cast<size_t>(kMaxWireTok) * kHCDim * 2);
        pin_comp[r].alloc(static_cast<size_t>(kMaxWireTok) * kHCDim * 2 + 262144);
        pin_aux[r].alloc(4096ull * kHidden * 2);
        pin_esc[r].alloc(64);
        CUDA_CHECK(cudaMalloc(&d_esc_cnt[r], sizeof(uint32_t)));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_d2h[r], cudaEventDisableTiming));
    }

    constexpr int kPleRing = 4;
    pp_wire::PinnedBuf ple_pool[kPleRing];
    for (int r = 0; r < kPleRing; ++r) {
        ple_pool[r].alloc(static_cast<size_t>(kMaxWireTok) * kPleEmbedDim * 2);
    }

    const int n_slots = e.config().max_slots;
    const int max_ctx = e.config().max_context;

    for (;;) {
        sockaddr_in peer_addr{};
        socklen_t peer_len = sizeof(peer_addr);
        int fd = accept(listen_fd, reinterpret_cast<sockaddr*>(&peer_addr), &peer_len);
        if (fd < 0) continue;
        if (has_allow && peer_addr.sin_addr.s_addr != allow_addr.s_addr) {
            close(fd);
            continue;
        }
        char peer_ip[INET_ADDRSTRLEN]{};
        inet_ntop(AF_INET, &peer_addr.sin_addr, peer_ip, sizeof(peer_ip));
        if (!pp_stage1_verify_token(fd, pcfg.auth_token)) {
            fprintf(stderr, "[pico-qwen4-pp2] Rejected unauthenticated Stage 2 peer %s (invalid --pp-token)\n", peer_ip);
            close(fd);
            continue;
        }
        const bool zc_on = pp_wire::configure_pp_socket(fd, true);
        fprintf(stderr, "[pico-qwen4-pp2] Stage 1 connected to Stage 2 peer %s (SO_ZEROCOPY=%d, split=%d, wire_mode=%d)\n",
                peer_ip, static_cast<int>(zc_on), pp_wire::pp_split_layer(), pp_wire::wire_omp_threads());

        struct ImgPay { int a[4]; std::vector<uint8_t> bytes; };
        struct StageACmd {
            int h[3]{};
            bool want_aux = false;
            bool image = false;
            int aux_n_wire = 0;
            PpPacket q{};
            PpAccepted acc{};
            std::vector<int32_t> ids;
            int vis_meta[3]{};
            std::vector<ImgPay> imgs;
            int ple_slot = -1;
        };
        struct TxJob {
            int msg[3]{};
            int ring = 0;
            int count = 0;
            int aux_count = 0;
            bool sync_done = false;
            bool gpu_packed = false;
        };

        std::mutex rx_mu, tx_mu;
        std::condition_variable rx_cv_push, rx_cv_pop, tx_cv_push, tx_cv_pop;
        std::deque<StageACmd> cmd_q;
        std::deque<TxJob> tx_q;
        bool ple_busy[kPleRing]{};
        bool tx_ring_busy[kTxRing]{};
        std::atomic<bool> sess_dead{false};
        std::string rx_err, tx_err;

        std::thread tx_th([&]() {
            pp_wire::WireEncoderScratch enc_scr;
            pp_wire::ZcTxRingState zc;
            zc.enabled = zc_on;
            bool slot_zc_armed[kTxRing]{};
            uint32_t slot_zc_seq[kTxRing]{};
            std::deque<int> zc_hold;
            auto release_tx_slot = [&](int sr) {
                {
                    std::lock_guard<std::mutex> lk(tx_mu);
                    tx_ring_busy[sr] = false;
                }
                tx_cv_pop.notify_one();
            };
            try {
                for (;;) {
                    TxJob job;
                    {
                        std::unique_lock<std::mutex> lk(tx_mu);
                        if (tx_q.empty() && !zc_hold.empty()) {
                            lk.unlock();
                            while (!zc_hold.empty()) {
                                int hr = zc_hold.front();
                                zc.wait_seq(fd, slot_zc_armed[hr], slot_zc_seq[hr]);
                                slot_zc_armed[hr] = false;
                                zc_hold.pop_front();
                                release_tx_slot(hr);
                            }
                            lk.lock();
                        }
                        tx_cv_push.wait(lk, [&]() { return !tx_q.empty() || sess_dead.load(); });
                        if (tx_q.empty()) break;
                        job = tx_q.front();
                        tx_q.pop_front();
                    }
                    auto t_w0 = Clock::now();
                    if (!job.sync_done) {
                        CUDA_CHECK(cudaEventSynchronize(ev_d2h[job.ring]));
                    }

                    auto t_c0 = Clock::now();
                    const size_t raw_bytes = static_cast<size_t>(job.count) * kHCDim * 2;
                    const size_t aux_bytes = static_cast<size_t>(job.aux_count) * kHidden * 2;
                    const uint32_t aux_flag = (job.aux_count > 0) ? pp_wire::kWireFlagAux : 0u;
                    uint32_t gpu_flag = 0u;
                    uint32_t comp_sz = 0;

                    if (job.gpu_packed) {
                        uint32_t tot_esc = *reinterpret_cast<const uint32_t*>(pin_esc[job.ring].ptr);
                        size_t csz = pp_wire::gpu_hc4_total_bytes(job.count, tot_esc);
                        comp_sz = static_cast<uint32_t>(csz);
                        gpu_flag = pp_wire::kWireFlagGpu;
                    } else if (job.count >= 256 && pp_wire::wire_omp_threads() > 0) {
                        size_t csz = pp_wire::bf16_hc4_compress(
                            reinterpret_cast<const uint16_t*>(pin_hyper[job.ring].ptr),
                            job.count, pin_comp[job.ring].ptr, enc_scr);
                        if (csz < raw_bytes) comp_sz = static_cast<uint32_t>(csz);
                    }

                    auto t_s0 = Clock::now();
                    int hdr[4] = {job.msg[0], job.msg[1], job.msg[2], static_cast<int>(aux_flag | gpu_flag | comp_sz)};
                    io_exact(fd, true, hdr, sizeof(hdr));
                    if (comp_sz > 0) {
                        zc.send_pinned(fd, pin_comp[job.ring].ptr, comp_sz, slot_zc_armed[job.ring], slot_zc_seq[job.ring]);
                    } else {
                        zc.send_pinned(fd, pin_hyper[job.ring].ptr, raw_bytes, slot_zc_armed[job.ring], slot_zc_seq[job.ring]);
                    }
                    if (aux_bytes > 0) {
                        if (job.msg[0] != -1) {
                            io_exact(fd, true, &job.aux_count, 4);
                        }
                        zc.send_pinned(fd, pin_aux[job.ring].ptr, aux_bytes, slot_zc_armed[job.ring], slot_zc_seq[job.ring]);
                    }
                    if (job.count >= 1024 && pp_prof_enabled()) {
                        fprintf(stderr, "[pp_tx] pos=%d n=%d gpu_wait=%.1fms comp=%.1fms (%.1f->%.1fMB gpu=%d) tx_call=%.1fms zc=%d\n",
                                job.msg[1], job.count, elapsed_ms(t_w0) - elapsed_ms(t_c0), elapsed_ms(t_c0) - elapsed_ms(t_s0),
                                raw_bytes / 1e6, (comp_sz ? comp_sz : raw_bytes) / 1e6, static_cast<int>(job.gpu_packed),
                                elapsed_ms(t_s0), static_cast<int>(slot_zc_armed[job.ring]));
                    }
                    if (!slot_zc_armed[job.ring]) {
                        release_tx_slot(job.ring);
                    } else {
                        zc_hold.push_back(job.ring);
                    }
                    if (!zc_hold.empty()) {
                        zc.reap(fd);
                        while (!zc_hold.empty()) {
                            int hr = zc_hold.front();
                            if (zc.is_done(slot_zc_seq[hr])) {
                                slot_zc_armed[hr] = false;
                                zc_hold.pop_front();
                                release_tx_slot(hr);
                            } else if (zc_hold.size() > 2) {
                                zc.wait_seq(fd, slot_zc_armed[hr], slot_zc_seq[hr]);
                                slot_zc_armed[hr] = false;
                                zc_hold.pop_front();
                                release_tx_slot(hr);
                            } else {
                                break;
                            }
                        }
                    }
                }
            } catch (const std::exception& ex) {
                {
                    std::lock_guard<std::mutex> lk(tx_mu);
                    tx_err = ex.what();
                }
                sess_dead.store(true);
                tx_cv_pop.notify_all();
                rx_cv_push.notify_all();
                rx_cv_pop.notify_all();
            }
        });

        std::thread rx_th([&]() {
            int32_t sh_prev[8][2];
            int32_t sh_ckpt[8][2][2];
            for (int s0 = 0; s0 < 8; ++s0) {
                sh_prev[s0][0] = sh_prev[s0][1] = kEosTokenId;
                for (int c0 = 0; c0 < 2; ++c0) sh_ckpt[s0][c0][0] = sh_ckpt[s0][c0][1] = kEosTokenId;
            }
            PpPacket sh_qs[2]{};
            auto alloc_ple_slot = [&]() -> int {
                std::unique_lock<std::mutex> lk(rx_mu);
                rx_cv_pop.wait(lk, [&]() {
                    if (sess_dead.load()) return true;
                    for (int r = 0; r < kPleRing; ++r) if (!ple_busy[r]) return true;
                    return false;
                });
                if (sess_dead.load()) return -1;
                for (int r = 0; r < kPleRing; ++r) {
                    if (!ple_busy[r]) { ple_busy[r] = true; return r; }
                }
                return -1;
            };
            try {
                for (;;) {
                    StageACmd cmd;
                    io_exact(fd, false, cmd.h, sizeof(cmd.h));
                    int i = cmd.h[0], pos = cmd.h[1], n = cmd.h[2];
                    bool verify = (i == -1 || i == -3);
                    int bank = (i == -3 || i == -4);

                    if (i == -5 || i == -6 || i == -7 || i == -8) {
                        const int c_idx = (i <= -7) ? 1 : 0;
                        if (pos >= 0 && pos < n_slots) {
                            if (i == -5 || i == -7) {
                                sh_ckpt[pos][c_idx][0] = sh_prev[pos][0];
                                sh_ckpt[pos][c_idx][1] = sh_prev[pos][1];
                            } else {
                                sh_prev[pos][0] = sh_ckpt[pos][c_idx][0];
                                sh_prev[pos][1] = sh_ckpt[pos][c_idx][1];
                            }
                        }
                    } else if (i == -2 || i == -4) {
                        io_exact(fd, false, &cmd.acc, sizeof(cmd.acc));
                        const PpPacket& pq = sh_qs[bank];
                        for (int j = 0; j < pq.B; ++j) {
                            int sid = pq.sid[j];
                            int take = cmd.acc.count[j];
                            for (int k = 0; k < take; ++k) {
                                int node = cmd.acc.path[j][k];
                                sh_prev[sid][0] = sh_prev[sid][1];
                                sh_prev[sid][1] = pq.tp[j].tok[node];
                            }
                        }
                    } else if (verify) {
                        io_exact(fd, false, &cmd.q, sizeof(cmd.q));
                        sh_qs[bank] = cmd.q;
                        if (cmd.q.cut == cmd.q.B && cmd.q.B >= 1 && cmd.q.B <= n_slots && cmd.q.B * cmd.q.N <= 64) {
                            int ps = alloc_ple_slot();
                            if (ps >= 0) {
                                int prev_loc[8][2];
                                int ids_loc[64];
                                int8_t par_loc[8][kMaxTreeNodes]{};
                                for (int j = 0; j < cmd.q.B; ++j) {
                                    int sid = cmd.q.sid[j];
                                    prev_loc[j][0] = sh_prev[sid][0];
                                    prev_loc[j][1] = sh_prev[sid][1];
                                    std::copy_n(cmd.q.tp[j].tok, cmd.q.N, ids_loc + j * cmd.q.N);
                                    std::copy_n(cmd.q.tp[j].parent, cmd.q.N, par_loc[j]);
                                }
                                e.weights_.ple_disk.lookup_bf16_tree_batch(
                                    cmd.q.B, prev_loc, ids_loc, par_loc, cmd.q.N,
                                    reinterpret_cast<uint16_t*>(ple_pool[ps].ptr));
                                cmd.ple_slot = ps;
                            }
                        }
                    } else {
                        cmd.want_aux = (i & 16) != 0;
                        cmd.image    = (i & 8)  != 0;
                        int slot     = (i & 7);
                        cmd.h[0]     = slot;
                        require_pp(slot >= 0 && slot < n_slots && pos >= 0 && n > 0 && n <= kMaxWireTok && pos <= max_ctx - n, "PP span");
                        int aux_n_wire = 0;
                        if (cmd.want_aux) {
                            io_exact(fd, false, &aux_n_wire, 4);
                            require_pp(aux_n_wire > 0 && aux_n_wire <= std::min(kDfWindow, n), "PP aux_n_wire");
                        }
                        cmd.aux_n_wire = aux_n_wire;
                        cmd.ids.resize(static_cast<size_t>(n));
                        io_exact(fd, false, cmd.ids.data(), 4 * static_cast<size_t>(n));
                        pp_wire::arm_quickack(fd);
                        if (!pos) { sh_prev[slot][0] = kEosTokenId; sh_prev[slot][1] = kEosTokenId; }
                        if (cmd.image) {
                            io_exact(fd, false, cmd.vis_meta, sizeof(cmd.vis_meta));
                            int total_vis = cmd.vis_meta[0];
                            int num = cmd.vis_meta[1];
                            require_pp(total_vis >= n && total_vis <= max_ctx &&
                                       num > 0 && num <= pico_sec::kMaxImagesPerRequest,
                                       "PP visual meta");
                            cmd.imgs.resize(static_cast<size_t>(num));
                            int64_t cum_merged = 0;
                            for (int k = 0; k < num; ++k) {
                                io_exact(fd, false, cmd.imgs[k].a, sizeof(cmd.imgs[k].a));
                                int gh = cmd.imgs[k].a[2], gw = cmd.imgs[k].a[3], gt = cmd.imgs[k].a[1];
                                require_pp(gt == 1 && gh >= 2 && gh <= 8192 && gw >= 2 && gw <= 8192 &&
                                           !(gh % 2) && !(gw % 2),
                                           "PP grid");
                                const int64_t merged = static_cast<int64_t>(gh / 2) * static_cast<int64_t>(gw / 2);
                                require_pp(merged > 0 && merged <= total_vis && cum_merged + merged <= total_vis,
                                           "PP grid token budget");
                                cum_merged += merged;
                                size_t bsz = static_cast<size_t>(merged) * kHidden * 2;
                                cmd.imgs[k].bytes.resize(bsz);
                                io_exact(fd, false, cmd.imgs[k].bytes.data(), bsz);
                            }
                        }
                        int ps = alloc_ple_slot();
                        if (ps >= 0) {
                            e.weights_.ple_disk.lookup_bf16(
                                sh_prev[slot], cmd.ids.data(), n,
                                reinterpret_cast<uint16_t*>(ple_pool[ps].ptr));
                            cmd.ple_slot = ps;
                        }
                        sh_prev[slot][0] = (n == 1) ? sh_prev[slot][1] : cmd.ids[static_cast<size_t>(n - 2)];
                        sh_prev[slot][1] = cmd.ids.back();
                    }

                    {
                        std::unique_lock<std::mutex> lk(rx_mu);
                        rx_cv_pop.wait(lk, [&]() { return cmd_q.size() < 6 || sess_dead.load(); });
                        if (sess_dead.load()) break;
                        cmd_q.push_back(std::move(cmd));
                    }
                    rx_cv_push.notify_one();
                }
            } catch (const std::exception& ex) {
                {
                    std::lock_guard<std::mutex> lk(rx_mu);
                    rx_err = ex.what();
                }
                sess_dead.store(true);
                rx_cv_push.notify_all();
                tx_cv_push.notify_all();
                tx_cv_pop.notify_all();
            }
        });

        auto acquire_tx_ring = [&](int r) {
            std::unique_lock<std::mutex> lk(tx_mu);
            tx_cv_pop.wait(lk, [&]() { return !tx_ring_busy[r] || sess_dead.load(); });
            if (sess_dead.load()) throw std::runtime_error(tx_err.empty() ? "PP tx closed" : tx_err);
            tx_ring_busy[r] = true;
        };
        auto enqueue_tx = [&](TxJob job) {
            {
                std::lock_guard<std::mutex> lk(tx_mu);
                tx_q.push_back(job);
            }
            tx_cv_push.notify_one();
        };
        auto release_ple_slot = [&](int ps) {
            if (ps < 0) return;
            {
                std::lock_guard<std::mutex> lk(rx_mu);
                ple_busy[ps] = false;
            }
            rx_cv_pop.notify_one();
        };

        std::unique_ptr<Engine::ActiveSession> vis[8];
        PpPacket qs[2]{};
        bool busy[2] = {};
        bool seen[8] = {};
        int cur_tx_ring = 0;
        int pf_flip = 0;
        try {
            for (;;) {
                StageACmd cmd;
                {
                    std::unique_lock<std::mutex> lk(rx_mu);
                    rx_cv_push.wait(lk, [&]() { return !cmd_q.empty() || sess_dead.load(); });
                    if (cmd_q.empty()) throw std::runtime_error(rx_err.empty() ? "PP rx closed" : rx_err);
                    cmd = std::move(cmd_q.front());
                    cmd_q.pop_front();
                }
                rx_cv_pop.notify_one();

                int i = cmd.h[0], pos = cmd.h[1], n = cmd.h[2];
                bool verify = (i == -1 || i == -3);
                int bank = (i == -3 || i == -4);
                auto& q = qs[bank];
                auto& pending = busy[bank];

                if (i == -5 || i == -6 || i == -7 || i == -8) {
                    const int c_idx = (i <= -7) ? 1 : 0;
                    require_pp(pos >= 0 && pos < n_slots && seen[pos] && n >= 64 && n < max_ctx, "PP checkpoint");
                    for (int b = 0; b < 2; ++b) {
                        if (busy[b]) {
                            for (int j = 0; j < qs[b].B; ++j) require_pp(qs[b].sid[j] != pos, "PP busy checkpoint");
                        }
                    }
                    auto& sl = e.slots_.at(pos);
                    if (i == -5 || i == -7) {
                        require_pp(sl.seq_len == n, "PP save position");
                        e.save_checkpoint(sl, c_idx, n, false, 0);
                    } else {
                        require_pp(sl.ckpts[c_idx].pos == n, "PP resume position");
                        e.restore_checkpoint(sl, c_idx, false);
                        sl.clear_prefix_cache();
                    }
                    continue;
                }
                if (i == -2 || i == -4) {
                    require_pp(pending, "PP unexpected commit");
                    PpImpl::commit_tree(e, 1, q, cmd.acc, bank);
                    pending = false;
                    continue;
                }
                if (verify) {
                    require_pp(!pending, "PP uncommitted tree");
                    q = cmd.q;
                    int B = q.B, N = q.N;
                    require_pp(B >= 1 && B <= n_slots && (N == 4 || N == 6 || N == 8 || N == 10 || N == 12 || N == 16) &&
                               B * N <= 64 && n == -B * N, "PP shape");
                    bool used[8] = {};
                    if (bank) require_pp(B * N <= 32 && q.cut == B, "PP bank size");
                    if (busy[1 - bank]) {
                        auto& prev_q = qs[1 - bank];
                        require_pp(prev_q.B * prev_q.N <= 32 && B * N <= 32, "PP overlap");
                        for (int k = 0; k < prev_q.B; ++k) used[prev_q.sid[k]] = true;
                    }
                    for (int j = 0; j < B; ++j) {
                        int sid = q.sid[j];
                        require_pp(sid >= 0 && sid < n_slots && seen[sid] && !used[sid], "PP slot");
                        used[sid] = true;
                        require_pp(q.pos[j] == e.slots_.at(sid).seq_len && q.pos[j] <= max_ctx - N, "PP position");
                        auto& t = q.tp[j];
                        require_pp(t.depth[0] == 0 && t.parent[0] == -1, "PP root");
                        for (int k = 0; k < N; ++k) {
                            require_pp(t.tok[k] >= 0 && t.tok[k] < kVocab, "PP token");
                            if (k > 0) {
                                int p = t.parent[k];
                                require_pp(p >= 0 && p < k && t.depth[k] == t.depth[p] + 1 && t.depth[k] <= 15, "PP topology");
                            }
                        }
                    }
                    require_pp(q.cut >= 1 && q.cut <= B, "PP cut");
                    const int cur_split = pp_wire::pp_split_layer();
                    const uint16_t* pre_ple = (cmd.ple_slot >= 0) ? reinterpret_cast<const uint16_t*>(ple_pool[cmd.ple_slot].ptr) : nullptr;
                    for (int first = 0; first < B; first += q.cut) {
                        int w = std::min(B - first, q.cut);
                        int r = cur_tx_ring;
                        cur_tx_ring = (cur_tx_ring + 1) % kTxRing;
                        acquire_tx_ring(r);
                        PpImpl::packed(e, 1, q, first, w, false, bank, (first == 0) ? pre_ple : nullptr);
                        const int count = w * N;
                        const int aux_cnt = (cur_split > 20) ? count : 0;
                        CUDA_CHECK(cudaMemcpyAsync(pin_hyper[r].ptr, e.ws_hyper_.ptr,
                                                   static_cast<size_t>(count) * kHCDim * 2,
                                                   cudaMemcpyDeviceToHost, e.stream_main_));
                        if (aux_cnt > 0) {
                            CUDA_CHECK(cudaMemcpyAsync(pin_aux[r].ptr, g_auxwire,
                                                       static_cast<size_t>(aux_cnt) * kHidden * 2,
                                                       cudaMemcpyDeviceToHost, e.stream_main_));
                        }
                        CUDA_CHECK(cudaEventRecord(ev_d2h[r], e.stream_main_));
                        CUDA_CHECK(cudaEventSynchronize(ev_d2h[r]));
                        if (first == 0) release_ple_slot(cmd.ple_slot);
                        enqueue_tx(TxJob{{-1, N, -count}, r, count, aux_cnt, true, false});
                    }
                    pending = true;
                    continue;
                } else {
                    for (int b = 0; b < 2; ++b) {
                        if (busy[b]) {
                            for (int j = 0; j < qs[b].B; ++j) require_pp(qs[b].sid[j] != i, "PP busy");
                        }
                    }
                    for (auto x : cmd.ids) require_pp(x >= 0 && x < kVocab, "PP token");
                    auto& sl = e.slots_.at(i);
                    if (!pos) {
                        sl.reset(e.stream_main_);
                        seen[i] = true;
                        vis[i].reset();
                    }
                    if (cmd.image) {
                        int total = cmd.vis_meta[0], num = cmd.vis_meta[1], end_off = 0;
                        require_pp(total >= n && total <= max_ctx && num > 0 && num <= 1024, "PP visual shape");
                        vis[i] = std::make_unique<Engine::ActiveSession>();
                        auto& v = *vis[i];
                        v.prompt_ids.resize(static_cast<size_t>(total));
                        v.images.resize(static_cast<size_t>(num));
                        v.encoded_images.resize(static_cast<size_t>(num));
                        for (int k = 0; k < num; ++k) {
                            auto& im = v.images[static_cast<size_t>(k)];
                            im.token_offset = cmd.imgs[static_cast<size_t>(k)].a[0];
                            im.grid_t       = cmd.imgs[static_cast<size_t>(k)].a[1];
                            im.grid_h       = cmd.imgs[static_cast<size_t>(k)].a[2];
                            im.grid_w       = cmd.imgs[static_cast<size_t>(k)].a[3];
                            require_pp(im.token_offset >= end_off && im.token_offset < total, "PP visual span");
                            end_off = im.token_offset + im.num_merged_tokens();
                            size_t bsz = cmd.imgs[static_cast<size_t>(k)].bytes.size();
                            v.encoded_images[static_cast<size_t>(k)].alloc(bsz);
                            CUDA_CHECK(cudaMemcpy(v.encoded_images[static_cast<size_t>(k)].ptr,
                                                  cmd.imgs[static_cast<size_t>(k)].bytes.data(),
                                                  bsz, cudaMemcpyHostToDevice));
                        }
                        std::vector<int32_t> xyz;
                        build_qwen4_mrope_positions(total, v.images, xyz, v.prompt_mrope_delta);
                        require_pp(v.prompt_mrope_delta == cmd.vis_meta[2], "PP mrope");
                        v.d_mrope_pos3.alloc(xyz.size() * 4);
                        CUDA_CHECK(cudaMemcpy(v.d_mrope_pos3.ptr, xyz.data(), xyz.size() * 4, cudaMemcpyHostToDevice));
                        sl.mrope_delta = v.prompt_mrope_delta;
                    }
                    require_pp(seen[i] && sl.seq_len == pos, "PP sequence");
                    if (vis[i]) require_pp(pos + n <= static_cast<int>(vis[i]->prompt_ids.size()), "PP image bounds");

                    const int cur_split = pp_wire::pp_split_layer();
                    const bool cap_aux = (cur_split > 20) && cmd.want_aux;
                    const int exact_aux_n = (cmd.aux_n_wire > 0) ? cmd.aux_n_wire : std::min(kDfWindow, n);
                    const int aux_sub = cap_aux ? std::max(0, n - exact_aux_n) : std::max(0, n - kDfWindow);
                    const uint16_t* pre_ple = (cmd.ple_slot >= 0) ? reinterpret_cast<const uint16_t*>(ple_pool[cmd.ple_slot].ptr) : nullptr;
                    int ps_to_free = cmd.ple_slot;

                    const int hb = pf_flip;
                    pf_flip ^= 1;
                    CUDA_CHECK(cudaStreamWaitEvent(e.stream_main_, ev_hb_free[hb], 0));
                    g_ext_hyper = d_hyper_pf[hb];
                    g_ext_auxwire = d_auxwire_pf[hb];
                    e.forward_pp(1, sl, cmd.ids.data(), n, pos, true, cap_aux, false, true, pre_ple, vis[i].get(),
                                 [&]() { release_ple_slot(ps_to_free); ps_to_free = -1; }, {}, aux_sub);
                    g_ext_hyper = nullptr;
                    g_ext_auxwire = nullptr;
                    release_ple_slot(ps_to_free);
                    CUDA_CHECK(cudaEventRecord(ev_pf_done[hb], e.stream_main_));
                    sl.seq_len = pos + n;
                    sl.prev_tokens[0] = (n == 1) ? sl.prev_tokens[1] : cmd.ids[static_cast<size_t>(n - 2)];
                    sl.prev_tokens[1] = cmd.ids.back();

                    int r = cur_tx_ring;
                    cur_tx_ring = (cur_tx_ring + 1) % kTxRing;
                    acquire_tx_ring(r);
                    const int aux_cnt = cap_aux ? (n - aux_sub) : 0;
                    const bool do_gpu_pack = (n >= 64 && pp_wire::wire_omp_threads() < 0);
                    CUDA_CHECK(cudaStreamWaitEvent(stream_tx_dma, ev_pf_done[hb], 0));
                    if (do_gpu_pack) {
                        pp_wire::launch_gpu_hc4_pack(
                            reinterpret_cast<const uint16_t*>(d_hyper_pf[hb]), n,
                            pin_comp[r].d_ptr, d_esc_cnt[r],
                            reinterpret_cast<uint32_t*>(pin_esc[r].d_ptr), stream_tx_dma);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(pin_hyper[r].ptr, d_hyper_pf[hb],
                                                   static_cast<size_t>(n) * kHCDim * 2,
                                                   cudaMemcpyDeviceToHost, stream_tx_dma));
                    }
                    if (aux_cnt > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(pin_aux[r].ptr, d_auxwire_pf[hb],
                                                   static_cast<size_t>(aux_cnt) * kHidden * 2,
                                                   cudaMemcpyDeviceToHost, stream_tx_dma));
                    }
                    CUDA_CHECK(cudaEventRecord(ev_hb_free[hb], stream_tx_dma));
                    CUDA_CHECK(cudaEventRecord(ev_d2h[r], stream_tx_dma));
                    if (vis[i] && pos + n == static_cast<int>(vis[i]->prompt_ids.size())) {
                        CUDA_CHECK(cudaEventSynchronize(ev_d2h[r]));
                        vis[i].reset();
                    }
                    enqueue_tx(TxJob{{i, pos, n}, r, n, aux_cnt, false, do_gpu_pack});
                }
            }
        } catch (const std::exception& x) {
            g_ext_hyper = nullptr;
            g_ext_auxwire = nullptr;
            fprintf(stderr, "[pico-qwen4-pp2] Stage 1 session ended: %s\n", x.what());
        }
        sess_dead.store(true);
        shutdown(fd, SHUT_RDWR);
        rx_cv_push.notify_all(); rx_cv_pop.notify_all();
        tx_cv_push.notify_all(); tx_cv_pop.notify_all();
        if (rx_th.joinable()) rx_th.join();
        if (tx_th.joinable()) tx_th.join();
        CUDA_CHECK(cudaStreamSynchronize(stream_tx_dma));
        close(fd);
    }
}

void PdBench::init_session(Engine& e, Engine::ActiveSession& r, int sid) {
    auto& sl = e.slots_.at(sid);
    int n = 0, which = 0;
    if (r.images.empty()) {
        for (int idx : {1, 0}) {
            auto& c = sl.ckpts[idx];
            if (c.pos < 64 || !c.df_ring_populated || static_cast<int>(r.prompt_ids.size()) <= c.pos ||
                static_cast<int>(sl.cached_tokens.size()) < c.pos) {
                continue;
            }
            if (std::equal(sl.cached_tokens.begin(), sl.cached_tokens.begin() + c.pos, r.prompt_ids.begin())) {
                which = idx;
                n = c.pos;
                break;
            }
        }
    }
    e.start_session(r, sid, false);
    if (!n || r.phase != Engine::ActiveSession::Phase::PREFILL) return;
    PpImpl::resume_tip[sid] = which;
    auto& ck = sl.ckpts[which];
    ck.pos = n;
    ck.df_ring_populated = true;
    ck.df_valid_from = std::max(0, n - kDfWindow);
    e.restore_checkpoint(sl, which, true);
    sl.clear_prefix_cache();
    r.prefill_off = n;
    r.stats.cached_tokens = n;
    r.df_ring_valid_from = std::max(0, n - kDfWindow);
}

void PdBench::pump(Engine& e,
                   std::vector<Engine::ActiveSession*>& p,
                   std::vector<Engine::ActiveSession*>& d,
                   std::function<void()> tick,
                   std::function<bool()> pause) {
    using S = Engine::ActiveSession;
    static int fd = -1;
    static PpImpl::RxRing rx_ring;
    ensure_auxwire();
    const auto& pcfg = pp_wire::pp_config();
    const int split_l = pcfg.split_layer;

    std::vector<S*> jobs = d;
    static size_t rotate = 0;
    if (d.empty() || p.size() <= 2) {
        jobs.insert(jobs.end(), p.begin(), p.end());
    } else {
        for (int j = 0; j < 2; ++j) jobs.push_back(p[(rotate + j) % p.size()]);
        rotate = (rotate + 2) % p.size();
    }
    if (jobs.empty()) return;

    int ahead[8] = {};
    int unit = pcfg.chunk_unit;
    int mixed = pcfg.mixed_chunk;
    int depth = pcfg.rolling_depth;
    const bool rolling = d.empty();
    const bool img = std::any_of(p.begin(), p.end(), [](S* s) { return !s->images.empty() && !s->prefill_off; });
    if (img && p.size() > 1) depth = 1;

    std::vector<int> spans;
    if (rolling) {
        jobs.clear();
        int rem[8] = {};
        for (auto* q : p) rem[q->slot_id] = static_cast<int>(q->prompt_ids.size()) - q->prefill_off;
        int eff_unit = unit;
        bool last = false;
        for (int k = 0; k < 512 && !last; ++k) {
            for (auto* q : p) {
                int& left = rem[q->slot_id];
                if (left <= 0) continue;
                int step = eff_unit;
                if (left > step && (left - step) <= 512 && left <= 8064) step = left;
                int size = std::min(step, left);
                jobs.push_back(q);
                spans.push_back(size);
                left -= size;
            }
            last = std::all_of(p.begin(), p.end(), [&](S* q) { return rem[q->slot_id] == 0; });
        }
    }
    if (!d.empty() && jobs.size() == d.size() + 1) {
        S* one = jobs.back();
        if (one->prefill_off + mixed < static_cast<int>(one->prompt_ids.size())) jobs.push_back(one);
    }

    static int offered[8] = {}, accepted[8] = {};
    int32_t blocks[8][8] = {};
    auto stream = e.stream_main_;

    try {
        require_pp(e.cfg_.enable_dflash && e.weights_.dflash2.loaded, "PP Stage 2 requires --dflash2 drafter weights");
        require_pp(!pcfg.peer_host.empty(), "PP Stage 2 requires --pp-peer <STAGE1_HOST[:PORT]> (or PICO_PP_PEER)");

        if (fd >= 0 && !pp_wire::socket_alive(fd)) {
            fprintf(stderr, "[pico-qwen4-pp2] Stale Stage 1 TCP socket detected; reconnecting transparently to %s:%d...\n",
                    pcfg.peer_host.c_str(), pcfg.peer_port);
            rx_ring.teardown();
            close(fd);
            fd = -1;
            e.clear_all_prefix_caches();
        }
        if (fd < 0) {
            sockaddr_in peer_addr{};
            require_pp(pp_wire::resolve_ipv4_addr(pcfg.peer_host, pcfg.peer_port, peer_addr),
                       "Failed to resolve --pp-peer address");
            auto connect_stage_a = [&]() -> int {
                for (int att = 0; att < 10; ++att) {
                    int sfd = socket(AF_INET, SOCK_STREAM, 0);
                    if (sfd < 0) continue;
                    pp_wire::configure_pp_socket(sfd, false);
                    if (connect(sfd, reinterpret_cast<sockaddr*>(&peer_addr), sizeof(peer_addr)) == 0) return sfd;
                    close(sfd);
                    usleep(200000);
                }
                return -1;
            };
            fd = connect_stage_a();
            require_pp(fd >= 0, "PP Stage 1 peer unavailable");
            pp_stage2_send_token(fd, pcfg.auth_token);
            fprintf(stderr, "[pico-qwen4-pp2] Connected to Stage 1 peer %s:%d (split=%d, chunk=%d, depth=%d)\n",
                    pcfg.peer_host.c_str(), pcfg.peer_port, split_l, unit, depth);
            rx_ring.attach(fd);
        }

        // 1) Multi-slot (B >= 2) double-banked pipelined decode
        if (p.empty() && d.size() >= 2 &&
            std::all_of(d.begin(), d.end(), [&](S* r) { return e.slots_[r->slot_id].seq_len + 16 <= e.cfg_.max_context; })) {
            PpPacket queue[2]{};
            int W = std::all_of(d.begin(), d.end(), [](S* r) { return r->params.max_tokens <= 192; }) ? 6 : pcfg.batch_tree_n;
            int split = (static_cast<int>(d.size()) + 1) / 2;
            if (split * W > 32) W = 8;

            auto submit = [&](int bank) {
                PpPacket& q = queue[bank];
                int from = bank ? split : 0;
                int B = q.B = q.cut = bank ? (static_cast<int>(d.size()) - split) : split;
                auto& m = *e.h_batch_meta_;
                int N = W;
                for (int j = 0; j < B; ++j) {
                    auto* r = d[static_cast<size_t>(from + j)];
                    int i = q.sid[j] = r->slot_id;
                    auto& sl = e.slots_[i];
                    m.pos_start[j] = q.pos[j] = sl.seq_len;
                    m.anchor_token[j] = sl.pending_token;
                    if (sl.seq_len + N > e.cfg_.max_context) N = 8;
                    m.temperature[j] = 0;
                    m.greedy[j] = 1;
                }
                q.N = N;
                e.fill_batch_meta_pointers(m, B, q.sid, true, N);
                PpImpl::draft(e, d.data() + from, q);
                int hdr[3] = {-1 - 2 * bank, N, -B * N};
                io_exact(fd, true, hdr, sizeof(hdr));
                io_exact(fd, true, &q, sizeof(q));
            };

            submit(0);
            submit(1);
            int tail = 2;
            auto start = Clock::now();
            bool closing = false;
            for (int round = 0; round < tail; ++round) {
                int bank = round % 2;
                PpPacket& req = queue[bank];
                int B = req.B, N = req.N, total = B * N;
                int from = bank ? split : 0;
                auto fr = rx_ring.pop_and_upload(e.ws_hyper_.ptr, stream);
                require_pp(fr.h[0] == -1 && fr.h[1] == N && fr.h[2] == -total, "PP pipeline header");
                bool fused = true, need_preds = false;
                for (int j = 0; j < B; ++j) {
                    auto& z = *d[static_cast<size_t>(from + j)];
                    if (z.params.temperature <= 0 && !z.params.has_penalties()) need_preds = true;
                    if (z.params.temperature > 0 || z.params.has_penalties()) fused = false;
                }
                PpImpl::packed(e, 2, req, 0, B, fused);
                int preds[32]{};
                if (!fused && need_preds) {
                    argmax_rows_f32(e.ws_logits_f32_.as<float>(), e.ws_argmax_out_.as<int32_t>(), total, kVocab, stream);
                }
                if (need_preds) {
                    CUDA_CHECK(cudaMemcpyAsync(preds, e.ws_argmax_out_.ptr, total * 4, cudaMemcpyDeviceToHost, stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                PpAccepted path{};
                for (int lane = 0; lane < B; ++lane) {
                    S& r = *d[static_cast<size_t>(from + lane)];
                    int i = r.slot_id;
                    auto& sl = e.slots_.at(i);
                    int pos = sl.seq_len, offset = lane * N, take = 0;
                    offered[i] += N - 1;
                    ++r.stats.verify_steps;
                    const bool fast = (r.params.temperature <= 0 && !r.params.has_penalties());
                    int observed = 0, node = 0;
                    int32_t obs[kMaxTreeNodes];
                    for (int k = 0; k < N; ++k) {
                        int row = node;
                        path.path[lane][k] = static_cast<uint8_t>(node);
                        int tok = fast
                                      ? preds[offset + row]
                                      : e.sample_one_from_logits(e.ws_logits_f32_.as<float>() + static_cast<size_t>(offset + row) * kVocab,
                                                                 r.params, r.rng, &r);
                        if (r.think_guard.observe_token(tok, r.stats.completion_tokens + 1, e.tok_class_tbl_)) {
                            r.think_guard.mark_closed();
                            r.stats.think_loop_trigger = r.think_guard.trigger_reason();
                            r.stats.think_tokens_forced_at = r.think_guard.think_tokens();
                            tok = kThinkCloseTokenId;
                        }
                        ++take;
                        bool hit = false;
                        for (int c = row + 1; c < N; ++c) {
                            if (req.tp[lane].parent[c] == row && req.tp[lane].tok[c] == tok) {
                                node = c;
                                hit = true;
                                break;
                            }
                        }
                        if (hit) ++accepted[i];
                        obs[observed++] = tok;
                        r.record_pen_token(tok);
                        sl.pending_token = tok;
                        ++r.stats.completion_tokens;
                        r.stats.decode_ms = elapsed_ms(r.t_dec0);
                        g_live_dec.add(1);
                        auto& stops = r.params.stop_token_ids;
                        if (std::find(stops.begin(), stops.end(), tok) != stops.end() || (r.on_token && !r.on_token(tok))) {
                            r.stats.finish_reason = "stop";
                            r.phase = S::Phase::DONE;
                        } else if (r.stats.completion_tokens >= r.params.max_tokens || pos + take + 1 >= e.cfg_.max_context) {
                            r.stats.finish_reason = "length";
                            r.phase = S::Phase::DONE;
                        } else {
                            r.phase = S::Phase::DECODE;
                        }
                        if (r.phase == S::Phase::DONE || !hit) break;
                    }
                    r.observe_spec_tokens(obs, observed);
                    path.count[lane] = take;
                    if (r.phase == S::Phase::DONE || pos + take + 16 > e.cfg_.max_context) closing = true;
                }
                int signal[3] = {-2 - 2 * bank, 0, 0};
                io_exact(fd, true, signal, sizeof(signal));
                io_exact(fd, true, &path, sizeof(path));
                PpImpl::commit_tree(e, 2, req, path);
                PpImpl::save_turn(e, fd, d.data() + from, B);
                if (elapsed_ms(start) >= 105.0 || round >= 22 || pause()) closing = true;
                if (!closing) {
                    submit(bank);
                    ++tail;
                }
                if (round % 2) tick();
            }
            return;
        }

        // 2) Fast Solo (B == 1, p.empty()) multi-step tight decode loop
        if (p.empty() && d.size() == 1 && e.slots_[d[0]->slot_id].seq_len + 16 <= e.cfg_.max_context) {
            const int soloN = pcfg.solo_tree_n;
            S* r_ptr = d[0];
            S& r = *r_ptr;
            const int sid0 = r.slot_id;
            auto& sl = e.slots_.at(sid0);
            auto t_loop0 = Clock::now();
            for (int s_iter = 0; s_iter < 16; ++s_iter) {
                if (r.phase != S::Phase::DECODE || sl.seq_len + soloN > e.cfg_.max_context) break;
                if (s_iter > 0 && (pause() || elapsed_ms(t_loop0) >= 120.0)) break;

                PpPacket req{};
                req.B = 1; req.N = soloN; req.cut = 1;
                req.sid[0] = sid0; req.pos[0] = sl.seq_len;
                auto& m = *e.h_batch_meta_;
                m.pos_start[0] = sl.seq_len;
                m.anchor_token[0] = sl.pending_token;
                m.greedy[0] = 1; m.temperature[0] = 0;
                e.fill_batch_meta_pointers(m, 1, req.sid, true, soloN);
                PpImpl::draft(e, &r_ptr, req);
                int hdr[3] = {-1, soloN, -soloN};
                io_exact(fd, true, hdr, sizeof(hdr));
                io_exact(fd, true, &req, sizeof(req));
                offered[sid0] += soloN - 1;

                auto fr = rx_ring.pop_and_upload(e.ws_hyper_.ptr, stream);
                require_pp(fr.h[0] == -1 && fr.h[1] == soloN && fr.h[2] == -soloN, "PP solo verify hdr");

                const bool fast = (r.params.temperature <= 0 && !r.params.has_penalties());
                const bool fused = fast;
                PpImpl::packed(e, 2, req, 0, 1, fused);
                int preds[16]{};
                if (!fused && fast) {
                    argmax_rows_f32(e.ws_logits_f32_.as<float>(), e.ws_argmax_out_.as<int32_t>(), soloN, kVocab, stream);
                }
                if (fast) {
                    CUDA_CHECK(cudaMemcpyAsync(preds, e.ws_argmax_out_.ptr, soloN * 4, cudaMemcpyDeviceToHost, stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));

                PpAccepted path{};
                ++r.stats.verify_steps;
                int pos = sl.seq_len, take = 0, observed = 0, node = 0;
                int32_t obs[kMaxTreeNodes];
                for (int k = 0; k < soloN; ++k) {
                    int row = node;
                    path.path[0][k] = static_cast<uint8_t>(node);
                    int tok = fast
                                  ? preds[row]
                                  : e.sample_one_from_logits(e.ws_logits_f32_.as<float>() + static_cast<size_t>(row) * kVocab,
                                                             r.params, r.rng, &r);
                    if (r.think_guard.observe_token(tok, r.stats.completion_tokens + 1, e.tok_class_tbl_)) {
                        r.think_guard.mark_closed();
                        r.stats.think_loop_trigger = r.think_guard.trigger_reason();
                        r.stats.think_tokens_forced_at = r.think_guard.think_tokens();
                        tok = kThinkCloseTokenId;
                    }
                    ++take;
                    bool hit = false;
                    for (int c = row + 1; c < soloN; ++c) {
                        if (req.tp[0].parent[c] == row && req.tp[0].tok[c] == tok) {
                            node = c;
                            hit = true;
                            break;
                        }
                    }
                    if (hit) ++accepted[sid0];
                    obs[observed++] = tok;
                    r.record_pen_token(tok);
                    sl.pending_token = tok;
                    ++r.stats.completion_tokens;
                    r.stats.decode_ms = elapsed_ms(r.t_dec0);
                    g_live_dec.add(1);
                    auto& stops = r.params.stop_token_ids;
                    if (std::find(stops.begin(), stops.end(), tok) != stops.end() || (r.on_token && !r.on_token(tok))) {
                        r.stats.finish_reason = "stop";
                        r.phase = S::Phase::DONE;
                    } else if (r.stats.completion_tokens >= r.params.max_tokens || pos + take + 1 >= e.cfg_.max_context) {
                        r.stats.finish_reason = "length";
                        r.phase = S::Phase::DONE;
                    } else {
                        r.phase = S::Phase::DECODE;
                    }
                    if (r.phase == S::Phase::DONE || !hit) break;
                }
                r.observe_spec_tokens(obs, observed);
                path.count[0] = take;
                int signal[3] = {-2, 0, 0};
                io_exact(fd, true, signal, sizeof(signal));
                io_exact(fd, true, &path, sizeof(path));
                PpImpl::commit_tree(e, 2, req, path);
                PpImpl::save_turn(e, fd, &r_ptr, 1);
                if ((s_iter & 1) == 1) tick();
            }
            return;
        }

        // 3) Prefill (rolling) and Mixed Prefill + Decode
        int B = 0, preds[64]{};
        PpPacket req{};
        PpAccepted path{};
        int* slots = req.sid;
        std::stable_partition(jobs.begin(), jobs.end(), [&](auto* x) {
            return x->phase == S::Phase::DECODE && e.slots_.at(x->slot_id).seq_len + 8 <= e.cfg_.max_context;
        });
        auto& m = *e.h_batch_meta_;
        for (auto* q : jobs) {
            auto& sl = e.slots_.at(q->slot_id);
            if (q->phase != S::Phase::DECODE || sl.seq_len + 8 > e.cfg_.max_context) break;
            slots[B] = q->slot_id;
            req.pos[B] = sl.seq_len;
            m.pos_start[B] = sl.seq_len;
            m.anchor_token[B] = sl.pending_token;
            m.greedy[B] = 1;
            m.temperature[B] = 0;
            ++B;
        }
        bool fused = true, need_preds = false;
        for (int j = 0; j < B; ++j) {
            auto& z = *jobs[static_cast<size_t>(j)];
            if (z.params.temperature <= 0 && !z.params.has_penalties()) need_preds = true;
            if (z.params.temperature > 0 || z.params.has_penalties()) fused = false;
        }
        int N = (B < 2) ? 8 : (std::all_of(jobs.begin(), jobs.begin() + B, [](S* r) { return r->params.max_tokens <= 192; }) ? 6 : 8);
        int cut = (B >= 4) ? ((B + 1) / 2) : B;
        req.cut = cut;

        if (!d.empty() && img && jobs.size() > d.size() + 1 &&
            !jobs.back()->images.empty() && !jobs.back()->prefill_off) {
            jobs.pop_back();
            if (p.size() > 2) rotate = (rotate + p.size() - 1) % p.size();
            else if (p.size() == 2 && !p[1]->prefill_off && p[0]->prefill_off > 0) jobs.back() = p[1];
        }

        if (B > 0) {
            for (int j = 0; j < B; ++j) if (req.pos[j] + N > e.cfg_.max_context) N = 8;
            req.B = B;
            req.N = N;
            e.fill_batch_meta_pointers(m, B, slots, true, N);
            PpImpl::draft(e, jobs.data(), req);
            int h[3] = {-1, N, -N * B};
            io_exact(fd, true, h, sizeof(h));
            io_exact(fd, true, &req, sizeof(req));
            for (int j = 0; j < B; ++j) offered[slots[j]] += N - 1;
        }

        auto chunk_fn = [&](S& r) {
            return std::min(d.empty() ? unit : mixed, static_cast<int>(r.prompt_ids.size()) - r.prefill_off);
        };
        auto issue = [&](size_t at) {
            S* q = jobs[at];
            const int i = q->slot_id;
            auto& sl = e.slots_.at(i);
            bool pf = (q->phase == S::Phase::PREFILL);
            bool verify = (!pf && sl.seq_len + 8 <= e.cfg_.max_context);
            int n = pf ? std::min(d.empty() ? unit : mixed, static_cast<int>(q->prompt_ids.size()) - q->prefill_off - ahead[i])
                       : (verify ? 8 : 1);
            if (verify) return;
            if (rolling) n = spans[at];
            if (!pf) blocks[i][0] = sl.pending_token;
            else if (!sl.seq_len) { offered[i] = accepted[i] = 0; }
            if (pf && ahead[i] == 0 && q->prefill_off == q->stats.cached_tokens && q->prefill_off > 0) {
                int resume[3] = {PpImpl::resume_tip[i] ? -8 : -6, i, sl.seq_len};
                io_exact(fd, true, resume, sizeof(resume));
                offered[i] = accepted[i] = 0;
            }
            const int chunk_start = sl.seq_len + ahead[i];
            bool image = pf && chunk_start == 0 && !q->images.empty();
            const int prompt_len = static_cast<int>(q->prompt_ids.size());
            const int aux_from = pf ? std::max(chunk_start, prompt_len - kDfWindow) : chunk_start;
            int exact_aux_n = pf ? std::max(0, chunk_start + n - aux_from) : std::min(kDfWindow, n);
            bool want_aux = (split_l > 20) && (exact_aux_n > 0);
            int h[3] = {i + (image ? 8 : 0) + (want_aux ? 16 : 0), chunk_start, n};
            io_exact(fd, true, h, sizeof(h));
            if (want_aux) io_exact(fd, true, &exact_aux_n, 4);
            io_exact(fd, true, pf ? (q->prompt_ids.data() + q->prefill_off + ahead[i]) : blocks[i], static_cast<size_t>(n) * 4);
            if (pf) ahead[i] += n;
            if (image) {
                int meta[3] = {static_cast<int>(q->prompt_ids.size()), static_cast<int>(q->images.size()), q->prompt_mrope_delta};
                io_exact(fd, true, meta, sizeof(meta));
                for (int j = 0; j < meta[1]; ++j) {
                    auto& im = q->images[static_cast<size_t>(j)];
                    int a[4] = {im.token_offset, im.grid_t, im.grid_h, im.grid_w};
                    auto& gpu = q->encoded_images.at(static_cast<size_t>(j));
                    size_t bytes = static_cast<size_t>(im.num_merged_tokens()) * kHidden * 2;
                    require_pp(gpu.ptr && bytes == gpu.bytes, "PP vision embedding");
                    std::vector<uint8_t> tmp(bytes);
                    CUDA_CHECK(cudaMemcpy(tmp.data(), gpu.ptr, bytes, cudaMemcpyDeviceToHost));
                    io_exact(fd, true, a, sizeof(a));
                    io_exact(fd, true, tmp.data(), bytes);
                }
            }
        };

        size_t sent = 0;
        const size_t fill = rolling ? std::min(jobs.size(), static_cast<size_t>(depth)) : jobs.size();
        while (sent < fill) issue(sent++);

        size_t idx = 0;
        bool drain = false;
        while (idx < sent) {
            S* q = jobs[idx];
            S& r = *q;
            const int i = r.slot_id;
            auto& sl = e.slots_.at(i);
            bool pf = (r.phase == S::Phase::PREFILL);
            bool verify = (!pf && sl.seq_len + 8 <= e.cfg_.max_context);
            int lane = static_cast<int>(idx++), pos = sl.seq_len, n = pf ? chunk_fn(r) : (verify ? 8 : 1);
            if (rolling) n = spans[static_cast<size_t>(lane)];
            int first = verify ? ((lane / cut) * cut) : 0;
            int w = verify ? std::min(cut, B - first) : 1;
            PpImpl::RxRing::Frame pf_fr{};
            bool hold_dev_slot = false;

            if (verify) {
                if (lane == first) {
                    auto fr = rx_ring.pop_and_upload(e.ws_hyper_.ptr, stream);
                    int total = N * w;
                    require_pp(fr.h[0] == -1 && fr.h[1] == N && fr.h[2] == -total, "PP verify sequence");
                    PpImpl::packed(e, 2, req, first, w, fused);
                    if (!fused && need_preds) {
                        argmax_rows_f32(e.ws_logits_f32_.as<float>(), e.ws_argmax_out_.as<int32_t>(), total, kVocab, stream);
                    }
                    if (need_preds) {
                        CUDA_CHECK(cudaMemcpyAsync(preds, e.ws_argmax_out_.ptr, total * 4, cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            } else {
                pf_fr = rx_ring.pop_raw();
                require_pp(pf_fr.h[0] == i && pos == pf_fr.h[1] && pf_fr.h[2] == n, "PP prefill sequence");
                if (pf_fr.in_dev_slot) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, rx_ring.ev_unpacked[pf_fr.ring], 0));
                    hold_dev_slot = true;
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(e.ws_hyper_.ptr, rx_ring.hyper[pf_fr.ring].ptr,
                                               static_cast<size_t>(n) * kHCDim * 2,
                                               cudaMemcpyHostToDevice, stream));
                    if (pf_fr.aux_count > 0) {
                        ensure_auxwire();
                        CUDA_CHECK(cudaMemcpyAsync(g_auxwire, rx_ring.aux[pf_fr.ring].ptr,
                                                   static_cast<size_t>(pf_fr.aux_count) * kHidden * 2,
                                                   cudaMemcpyHostToDevice, stream));
                    }
                    CUDA_CHECK(cudaEventRecord(rx_ring.ev_h2d[pf_fr.ring], stream));
                    {
                        std::lock_guard<std::mutex> lk(rx_ring.mu);
                        rx_ring.slot_busy[pf_fr.ring] = false;
                    }
                    rx_ring.cv_free.notify_one();
                }
            }

            int offset = verify ? (N * (lane - first)) : 0;
            bool last = (!pf || pos + n == static_cast<int>(r.prompt_ids.size()));
            const int prompt_len_b = static_cast<int>(r.prompt_ids.size());
            const int aux_from_b = pf ? std::max(pos, prompt_len_b - kDfWindow) : pos;
            bool aux = (!pf || (pos + n > prompt_len_b - kDfWindow));
            int sub = pf ? std::max(0, aux_from_b - pos) : std::max(0, n - kDfWindow);

            if (!verify) {
                if (hold_dev_slot) {
                    g_ext_hyper = rx_ring.d_hyper_slot[pf_fr.ring];
                    g_ext_auxwire = (pf_fr.aux_count > 0) ? rx_ring.d_aux_slot[pf_fr.ring] : nullptr;
                }
                e.forward_pp(2, sl, pf ? (r.prompt_ids.data() + r.prefill_off) : blocks[i],
                             n, pos, true, aux, last, pf, nullptr,
                             (pf && !r.images.empty()) ? &r : nullptr, {}, {}, sub);
                g_ext_hyper = nullptr;
                g_ext_auxwire = nullptr;
                if (hold_dev_slot) {
                    rx_ring.release_dev_slot(pf_fr.ring, stream);
                    hold_dev_slot = false;
                }
            }

            int take = pf ? n : 0;
            if (pf) {
                r.prefill_off += n;
                g_live_pf.add(n);
                if (!last) tick();
            }
            if (last) {
                if (!pf) ++r.stats.verify_steps;
                const bool fast = verify && r.params.temperature <= 0 && !r.params.has_penalties();
                int observed = 0, node = 0;
                int32_t obs[kMaxTreeNodes];
                for (int k = 0; k < (verify ? N : 1); ++k) {
                    int row = node;
                    if (verify) path.path[lane][k] = static_cast<uint8_t>(node);
                    int tok = fast
                                  ? preds[offset + row]
                                  : e.sample_one_from_logits(e.ws_logits_f32_.as<float>() + static_cast<size_t>(offset + row) * kVocab,
                                                             r.params, r.rng, &r);
                    if (r.think_guard.observe_token(tok, r.stats.completion_tokens + 1, e.tok_class_tbl_)) {
                        r.think_guard.mark_closed();
                        r.stats.think_loop_trigger = r.think_guard.trigger_reason();
                        r.stats.think_tokens_forced_at = r.think_guard.think_tokens();
                        tok = kThinkCloseTokenId;
                    }
                    if (!pf) ++take;
                    bool hit = false;
                    if (verify) {
                        for (int c = row + 1; c < N; ++c) {
                            if (req.tp[lane].parent[c] == row && req.tp[lane].tok[c] == tok) {
                                node = c;
                                hit = true;
                                break;
                            }
                        }
                    }
                    if (hit) ++accepted[i];
                    obs[observed++] = tok;
                    r.record_pen_token(tok);
                    sl.pending_token = tok;
                    ++r.stats.completion_tokens;
                    if (pf) {
                        r.stats.prefill_ms = elapsed_ms(r.t_pf0);
                        r.t_dec0 = Clock::now();
                    } else {
                        r.stats.decode_ms = elapsed_ms(r.t_dec0);
                        g_live_dec.add(1);
                    }
                    auto& stops = r.params.stop_token_ids;
                    if (std::find(stops.begin(), stops.end(), tok) != stops.end() || (r.on_token && !r.on_token(tok))) {
                        r.stats.finish_reason = "stop";
                        r.phase = S::Phase::DONE;
                    } else if (r.stats.completion_tokens >= r.params.max_tokens || pos + take + 1 >= e.cfg_.max_context) {
                        r.stats.finish_reason = "length";
                        r.phase = S::Phase::DONE;
                    } else {
                        r.phase = S::Phase::DECODE;
                    }
                    if (r.phase == S::Phase::DONE || !hit) break;
                }
                r.observe_spec_tokens(obs, observed);
            }
            if (verify) {
                path.count[lane] = take;
                if (lane + 1 == B) {
                    int signal[3] = {-2, 0, 0};
                    io_exact(fd, true, signal, sizeof(signal));
                    io_exact(fd, true, &path, sizeof(path));
                    PpImpl::commit_tree(e, 2, req, path);
                    PpImpl::save_turn(e, fd, jobs.data(), B);
                }
            } else {
                sl.seq_len = pos + take;
                const int* span = pf ? (r.prompt_ids.data() + pos) : blocks[i];
                sl.prev_tokens[0] = (take == 1) ? sl.prev_tokens[1] : span[take - 2];
                sl.prev_tokens[1] = span[take - 1];
                if (last) {
                    DFlash2KvRing* ring = &sl.df_ring;
                    int ord = 0;
                    dflash2_materialize_ctx_kv_batch(
                        e.cublas_main_, e.weights_.dflash2, &ring, e.df2_ws_,
                        e.ws_aux_concat_.as<__nv_bfloat16>(), e.ws_fp8_dequant_.as<__nv_bfloat16>(),
                        1, std::min(kDfWindow, take), &ord, &aux_from_b, nullptr, stream);
                    r.df_ring_valid_from = aux_from_b;
                    if (pf && r.images.empty() && sl.seq_len >= 64) {
                        int save[3] = {-5, i, sl.seq_len};
                        io_exact(fd, true, save, sizeof(save));
                        e.save_checkpoint(sl, 0, sl.seq_len, true, aux_from_b);
                        sl.ckpts[1].pos = 0;
                        sl.ckpts[1].df_ring_populated = false;
                        sl.cached_tokens = r.prompt_ids;
                    }
                    if (!pf) PpImpl::save_turn(e, fd, &q, 1);
                }
            }
            if (!verify) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (pf && last && !r.images.empty()) r.release_vision_prefill_buffers();
            }
            if (rolling && !drain && pause()) drain = true;
            if (rolling && !drain && sent < jobs.size()) issue(sent++);
        }
    } catch (const std::exception& ex) {
        g_ext_hyper = nullptr;
        g_ext_auxwire = nullptr;
        fprintf(stderr, "[pico-qwen4-pp2] Stage 2 pump error: %s\n", ex.what());
        rx_ring.teardown();
        if (fd >= 0) close(fd);
        fd = -1;
        e.clear_all_prefix_caches();
        for (size_t k = 0; k < jobs.size(); ++k) {
            auto* r = jobs[k];
            if (r->phase == S::Phase::DONE) continue;
            r->stats.finish_reason = "error";
            r->phase = S::Phase::DONE;
        }
    }
}

} // namespace pico
