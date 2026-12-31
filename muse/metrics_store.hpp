#pragma once

#include "json.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace muse_http {

using ojson = nlohmann::ordered_json;

struct MuseEngineInfo {
    std::string model_dir;
    std::string alias          = "muse-glimmer-1.5-30b";
    std::string version        = "0.14.1-cpp";
    std::string commit         = "sm110a-262k";
    int32_t     max_slots      = 4;
    int32_t     max_context    = 262144;
    bool        enable_dflash  = true;
    bool        enable_vision  = true;
    bool        has_subspace   = false;
    std::string kv_dtype       = "bf16";
    std::string dense_dtype    = "nvfp4+fp8+bf16";
    int32_t     num_layers     = 52;
    int32_t     expert_total   = 0;
    std::string gpu_name       = "NVIDIA DRIVE Thor (SM110a 14-SM)";
    std::string cuda_version   = "13.5";
    std::string driver_version = "Tegra264";
};

struct MuseSlotView {
    int32_t     id              = 0;
    bool        is_processing   = false;
    std::string state           = "idle"; // "idle" | "prefill" | "decode"
    std::string api;
    std::string path;
    int32_t     prompt_tokens   = 0;
    int32_t     reused          = 0;
    int32_t     prefill_done    = 0;
    int32_t     generated       = 0;
    int32_t     max_tokens      = 0;
    int32_t     ctx_used        = 0;
    int32_t     n_ctx           = 262144;
    double      started         = 0.0;
    double      ttft_s          = -1.0;
    double      prompt_ms       = -1.0;
    double      tok_s           = 0.0;
    double      draft_len       = 0.0;
    int64_t     drafts_offered  = 0;
    int64_t     drafts_accepted = 0;
    int32_t     verify_steps    = 0;
};

struct MuseQueuedView {
    std::string api;
    std::string path;
    int32_t     prompt_tokens = 0;
    double      waited_s      = 0.0;
};

struct MuseTelemetryView {
    std::vector<MuseSlotView>   slots;
    std::vector<MuseQueuedView> queue;
    std::string live_state         = "idle"; // "idle" | "reading" | "generating"
    double      live_tok_s         = 0.0;
    double      live_prefill_tok_s = 0.0;
    double      gpu_util_pct       = 0.0;
    uint64_t    gpu_mem_used       = 0;
    uint64_t    gpu_mem_total      = 0;
    uint64_t    gpu_vram_kv        = 0;
    uint64_t    gpu_vram_weights   = 0;
};

struct MuseEndStats {
    int32_t     prompt_tokens     = 0;
    int32_t     cached_tokens     = 0;
    int32_t     completion_tokens = 0;
    int32_t     spec_steps        = 0;
    int32_t     spec_accepted     = 0;
    double      prefill_ms        = 0.0;
    double      decode_ms         = 0.0;
    double      vision_ms         = 0.0;
    int32_t     slot_id           = 0;
    std::string finish_reason     = "stop";
};

class MetricsStore;

class RequestTracker {
public:
    RequestTracker(MetricsStore& store, std::string endpoint, std::string api, bool stream);
    ~RequestTracker();

    RequestTracker(const RequestTracker&) = delete;
    RequestTracker& operator=(const RequestTracker&) = delete;

    void record_vision_preprocess(int32_t num_images, int32_t num_image_tokens, double duration_sec);
    void on_engine_start();
    void on_token();
    void on_engine_finish();

    void record_complete(const MuseEndStats& stats, int32_t prompt_len,
                         const std::string& finish_reason, const std::string& req_id);
    void record_cancelled();
    void record_error(const std::string& error_type);

    double elapsed_sec() const;
    double ttft_sec() const;

private:
    MetricsStore& store_;
    std::string endpoint_;
    std::string api_;
    bool stream_ = false;
    std::chrono::steady_clock::time_point t0_;
    bool in_engine_ = false;
    int phase_ = 0; // 0=none, 1=prefill, 2=decode
    bool has_first_token_ = false;
    std::chrono::steady_clock::time_point first_token_ts_{};
    std::chrono::steady_clock::time_point prev_token_ts_{};
    int32_t streamed_tokens_ = 0;
    int32_t num_images_ = 0;
    bool finalized_ = false;
};

struct MonitorRecord {
    std::string id;
    std::string path;
    std::string model;
    double started_at = 0.0;
    double finished_at = -1.0;
    std::string state = "queued";
    bool stream = false;
    std::string response_format;

    std::string input;
    bool input_truncated = false;
    std::string output;
    bool output_truncated = false;
    std::string reasoning;
    bool reasoning_truncated = false;
    std::string response;
    bool response_truncated = false;

    ojson tools = ojson::array();
    struct CallItem {
        std::string id;
        std::string name;
        std::string arguments;
    };
    std::vector<CallItem> tool_calls;
    bool tool_calls_truncated = false;

    std::string error_msg;
    int http_status = 0;
    ojson usage = ojson::object();
    ojson timings = ojson::object();
    double wallclock_s = -1.0;
    double first_token_s = -1.0;
    std::chrono::steady_clock::time_point clock0{};
    bool cleared = false;
};

class MetricsStore {
public:
    MetricsStore(MuseEngineInfo info, bool api_key_enabled);
    ~MetricsStore();

    void start_sampler(std::function<MuseTelemetryView()> poll_fn);
    void stop_sampler();

    // ---- Logs ----
    void log(const std::string& src, const std::string& lvl, const std::string& msg);
    ojson logs_snapshot(int64_t after_id, const std::string& client_instance) const;
    ojson logs_wait_next(int64_t after_id, const std::string& client_instance, int timeout_ms,
                         const std::atomic<bool>& stop_flag);
    std::string instance_id() const { return instance_id_; }

    // ---- Prometheus /metrics ----
    void record_token_count_request(const std::string& endpoint);
    void record_non_inference_error(const std::string& endpoint, const std::string& error_type);
    std::string render_prometheus(bool engine_up) const;

    // ---- Basalt Web UI /api/state/stream, /status, /slots, pricing, totals ----
    ojson build_basalt_state(const MuseTelemetryView& tel) const;
    ojson build_slots_json(const MuseTelemetryView& tel) const;
    void set_pricing(double in_per_m, double out_per_m,
                     std::optional<double> cw_per_m, std::optional<double> ch_per_m);
    void reset_totals();
    void notify_state_changed();
    void wait_state_tick(uint64_t& last_seq, int timeout_ms, const std::atomic<bool>& stop_flag);

    // ---- API Request Monitor (/api/monitor) ----
    std::string monitor_begin(const std::string& path, const std::string& model,
                              const ojson& req_body, bool stream);
    std::string monitor_begin(const std::string& path, const std::string& model,
                              const nlohmann::json& req_body, bool stream);
    void monitor_append_delta(const std::string& id,
                              std::string_view content,
                              std::string_view reasoning);
    void monitor_record_tool_call(const std::string& id,
                                  const std::string& call_id,
                                  const std::string& name,
                                  const std::string& arguments);
    void monitor_set_json_response(const std::string& id, int http_status,
                                   const ojson& resp_obj, const std::string& err_msg = "");
    void monitor_finish(const std::string& id, int http_status,
                        const ojson& usage, const ojson& timings,
                        const std::string& err_msg = "");
    int monitor_clear();
    ojson monitor_snapshot(const std::string& request_id = "") const;

    void set_live_phase(const std::string& phase);

    const MuseEngineInfo& info() const { return info_; }
    bool api_key_enabled() const { return api_key_enabled_.load(std::memory_order_relaxed); }
    void set_api_key_enabled(bool en) { api_key_enabled_.store(en, std::memory_order_relaxed); }

private:
    friend class RequestTracker;

    struct Histogram {
        std::vector<double> buckets;
        std::vector<uint64_t> counts;
        uint64_t total_count = 0;
        double total_sum = 0.0;

        explicit Histogram(std::vector<double> b) : buckets(std::move(b)), counts(buckets.size(), 0) {}
        void observe(double v);
        void append_prometheus(std::string& out, const std::string& name,
                               const std::string& help, const std::string& base_labels = "") const;
    };

    struct RecentReq {
        std::string id;
        double time = 0.0;
        std::string api;
        std::string path;
        int32_t slot = 0;
        int32_t prompt_tokens = 0;
        int32_t reused = 0;
        int32_t output_tokens = 0;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        double duration_s = 0.0;
        double ttft_s = 0.0;
        double decode_tok_s = 0.0;
        double draft_len = 0.0;
        int64_t drafts_offered = 0;
        int64_t drafts_accepted = 0;
    };

    struct BestRecord {
        bool valid = false;
        double tok_s = 0.0;
        std::string id;
        int32_t tokens = 0;
        double time = 0.0;
    };

    struct LogEntry {
        int64_t id = 0;
        double t = 0.0;
        std::string src;
        std::string lvl;
        std::string msg;
    };

    struct SysSample {
        double cpu_pct = 0.0;
        uint64_t ram_total = 0;
        uint64_t ram_used = 0;
        uint64_t ram_page_cache = 0;
        double disk_read_mb_s = 0.0;
        int gpu_sm_mhz = 0;
        double gpu_temp_c = 0.0;
    };

    void sampler_loop(std::function<MuseTelemetryView()> poll_fn);
    SysSample read_sys_sample();
    void probe_static_hardware();

    static std::string normalize_endpoint(const std::string& path);
    static std::string normalize_error_type(const std::string& etype);
    static std::string normalize_finish_reason(const std::string& raw);
    static ojson extract_offered_tools(const ojson& tools);
    static std::pair<std::string, bool> truncate_monitor(const std::string& s);

    MuseEngineInfo info_;
    std::atomic<bool> api_key_enabled_{false};
    bool vllm_compat_ = true;
    std::string instance_id_;
    std::chrono::steady_clock::time_point start_mono_;
    double start_epoch_ = 0.0;

    mutable std::mutex mu_;

    int64_t requests_in_flight_ = 0;
    int64_t requests_prefilling_ = 0;
    int64_t requests_decoding_ = 0;

    std::map<std::tuple<std::string, std::string, std::string>, uint64_t> requests_total_;
    std::map<std::string, uint64_t> finish_reasons_;
    std::map<std::pair<std::string, std::string>, uint64_t> errors_total_;
    std::map<std::string, uint64_t> token_count_requests_;

    uint64_t prompt_tokens_total_ = 0;
    uint64_t prompt_tokens_cached_total_ = 0;
    uint64_t prompt_tokens_computed_total_ = 0;
    uint64_t generation_tokens_total_ = 0;
    uint64_t completed_generation_tokens_total_ = 0;
    uint64_t decode_verify_steps_total_ = 0;
    uint64_t prefill_kv_computed_tokens_sum_ = 0;
    uint64_t prefill_kv_computed_tokens_count_ = 0;

    Histogram ttft_seconds_;
    Histogram prefill_seconds_;
    Histogram decode_seconds_;
    Histogram e2e_seconds_;
    Histogram itl_seconds_;

    uint64_t vision_requests_total_ = 0;
    uint64_t vision_images_total_ = 0;
    uint64_t vision_image_tokens_total_ = 0;
    Histogram vision_preprocess_seconds_;
    Histogram vision_prefill_seconds_;

    double totals_since_ = 0.0;
    uint64_t tot_requests_ = 0;
    uint64_t tot_written_ = 0;
    uint64_t tot_prompt_ = 0;
    uint64_t tot_reused_ = 0;
    double tot_prompt_ms_ = 0.0;
    double tot_decode_ms_ = 0.0;
    double price_input_per_m_ = 0.0;
    double price_output_per_m_ = 0.0;
    std::optional<double> price_cache_write_per_m_;
    std::optional<double> price_cache_hit_per_m_;

    std::deque<RecentReq> recent_reqs_;
    BestRecord best_decode_;
    BestRecord best_prefill_;
    std::string live_phase_;

    std::string cpu_name_;
    std::string thermal_gpu_path_;
    uint64_t prev_cpu_total_ = 0;
    uint64_t prev_cpu_idle_ = 0;
    uint64_t prev_disk_read_sectors_ = 0;
    std::chrono::steady_clock::time_point prev_disk_ts_{};
    SysSample last_sys_{};

    static constexpr size_t kHistLen = 60;
    std::deque<double> hist_tok_s_;
    std::deque<double> hist_prefill_tok_s_;
    std::vector<std::deque<double>> hist_slot_tok_s_;
    std::deque<double> hist_gpu_util_;
    std::deque<double> hist_gpu_temp_;
    std::deque<double> hist_disk_read_;

    static constexpr size_t kMaxLogs = 2000;
    mutable std::mutex log_mu_;
    std::condition_variable log_cv_;
    std::deque<LogEntry> logs_;
    int64_t next_log_id_ = 1;

    mutable std::mutex state_mu_;
    std::condition_variable state_cv_;
    uint64_t state_seq_ = 0;

    static constexpr size_t kMaxMonitorRecords = 100;
    static constexpr size_t kMaxMonitorChars = 131072;
    mutable std::mutex mon_mu_;
    std::deque<MonitorRecord> mon_records_;

    std::mutex sampler_lifecycle_mu_;
    std::atomic<bool> sampler_stop_{false};
    std::thread sampler_thread_;
};

} // namespace muse_http
