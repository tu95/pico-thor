// Unified Single-Port (:8000) HTTP/SSE Web Console, Benchmark Runner & Multi-Protocol Agent Gateway.
#include "http_server.hpp"
#include "security.hpp"
#include "vision_prep.hpp"

#include "../../third_party/httplib.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <thread>

namespace pico_http {

namespace {

constexpr const char* kPromContentType = "text/plain; version=0.0.4; charset=utf-8";

bool env_is_set(const char* name) {
    const char* raw = std::getenv(name);
    return raw && *raw;
}

int32_t env_nonneg_int(const char* name, int32_t def) {
    const char* raw = std::getenv(name);
    if (raw && *raw) {
        char* end = nullptr;
        long v = std::strtol(raw, &end, 10);
        if (end != raw && v >= 0) return static_cast<int32_t>(v);
    }
    return def;
}

double default_temperature() {
    const char* raw = std::getenv("PICO_DEFAULT_TEMPERATURE");
    if (raw && *raw) {
        char* end = nullptr;
        double v = std::strtod(raw, &end);
        if (end != raw && std::isfinite(v) && v >= 0.0) return v;
    }
    return 1.0;
}

double default_presence_penalty() {
    const char* raw = std::getenv("PICO_DEFAULT_PRESENCE_PENALTY");
    if (raw && *raw) {
        char* end = nullptr;
        double v = std::strtod(raw, &end);
        if (end != raw && std::isfinite(v)) return std::clamp(v, 0.0, 2.0);
    }
    // Safe default for code/tool/agent verbatim copying (0.0); when explicitly > 0,
    // completion counts still reset cleanly at </think> so thinking never poisons tool calls.
    return 0.0;
}

double default_dry_multiplier() {
    const char* raw = std::getenv("PICO_DEFAULT_DRY_MULTIPLIER");
    if (raw && *raw) {
        char* end = nullptr;
        double v = std::strtod(raw, &end);
        if (end != raw && std::isfinite(v)) return std::clamp(v, 0.0, 5.0);
    }
    // OFF by default: DRY with short allowed_length corrupts single-token digits/hex/IPs/UUIDs.
    return 0.0;
}

double default_dry_base() {
    const char* raw = std::getenv("PICO_DEFAULT_DRY_BASE");
    if (raw && *raw) {
        char* end = nullptr;
        double v = std::strtod(raw, &end);
        if (end != raw && std::isfinite(v)) return std::clamp(v, 1.0, 4.0);
    }
    return 1.75;
}

int32_t default_dry_allowed_length() {
    const char* raw = std::getenv("PICO_DEFAULT_DRY_ALLOWED_LENGTH");
    if (raw && *raw) {
        char* end = nullptr;
        long v = std::strtol(raw, &end, 10);
        if (end != raw) return static_cast<int32_t>(std::clamp<long>(v, 1, 32));
    }
    return 12;
}

int32_t default_dry_last_n() {
    const char* raw = std::getenv("PICO_DEFAULT_DRY_LAST_N");
    if (raw && *raw) {
        char* end = nullptr;
        long v = std::strtol(raw, &end, 10);
        if (end != raw) return static_cast<int32_t>(std::clamp<long>(v, 64, 8192));
    }
    return 4096;
}

int32_t default_reasoning_budget() {
    return env_nonneg_int("PICO_DEFAULT_REASONING_BUDGET", 8192);
}

int32_t default_effort_budget_low() {
    return env_nonneg_int("PICO_EFFORT_BUDGET_LOW", 6144);
}

int32_t default_effort_budget_high() {
    return env_nonneg_int("PICO_EFFORT_BUDGET_HIGH", 16384);
}

int32_t default_effort_budget_xhigh() {
    return env_nonneg_int("PICO_EFFORT_BUDGET_XHIGH", 32768);
}

int32_t resolve_default_reasoning_budget(const std::string& eff) {
    if (eff == "off") return 0;
    const bool global_override = env_is_set("PICO_DEFAULT_REASONING_BUDGET");
    const int32_t global_cap = default_reasoning_budget();

    int32_t eff_cap = 0;
    bool eff_override = false;
    if (eff == "low") {
        eff_cap = default_effort_budget_low();
        eff_override = env_is_set("PICO_EFFORT_BUDGET_LOW");
    } else if (eff == "high") {
        eff_cap = default_effort_budget_high();
        eff_override = env_is_set("PICO_EFFORT_BUDGET_HIGH");
    } else if (eff == "xhigh") {
        eff_cap = default_effort_budget_xhigh();
        eff_override = env_is_set("PICO_EFFORT_BUDGET_XHIGH");
    }

    // Explicit PICO_DEFAULT_REASONING_BUDGET=0 disables default caps unless an effort override is set.
    if (global_override && global_cap == 0) {
        return eff_override ? eff_cap : 0;
    }
    if (eff_cap > 0) {
        if (global_override && global_cap > 0 && !eff_override) {
            return std::min(global_cap, eff_cap);
        }
        return eff_cap;
    }
    return global_cap;
}

bool default_think_loop_guard() {
    const char* raw = std::getenv("PICO_DEFAULT_THINK_LOOP_GUARD");
    if (raw && *raw) {
        return !(std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0);
    }
    return true;
}

uint64_t pick_seed(const ojson& body, float temperature) {
    if (body.contains("seed") && body["seed"].is_number_integer()) {
        return static_cast<uint64_t>(body["seed"].get<int64_t>());
    }
    if (temperature == 0.0f) return 42;
    thread_local std::mt19937_64 rng([]() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }());
    return rng() & 0x7FFFFFFFULL;
}

int32_t opt_int(const ojson& body, const char* k, int32_t def) {
    auto it = body.find(k);
    if (it == body.end() || it->is_null()) return def;
    if (it->is_number_integer()) return static_cast<int32_t>(it->get<int64_t>());
    if (it->is_number_float()) return static_cast<int32_t>(it->get<double>());
    return def;
}

float opt_float(const ojson& body, const char* k, float def) {
    auto it = body.find(k);
    if (it == body.end() || it->is_null()) return def;
    if (it->is_number()) return static_cast<float>(it->get<double>());
    return def;
}

bool opt_bool(const ojson& body, const char* k, bool def) {
    auto it = body.find(k);
    if (it == body.end() || it->is_null()) return def;
    if (it->is_boolean()) return it->get<bool>();
    return def;
}

std::string opt_str(const ojson& body, const char* k, const std::string& def = "") {
    auto it = body.find(k);
    if (it == body.end() || !it->is_string()) return def;
    return it->get<std::string>();
}

std::vector<std::string> extract_stop_strings(const ojson& body, const char* key) {
    std::vector<std::string> out;
    auto it = body.find(key);
    if (it == body.end() || it->is_null()) return out;
    if (it->is_string()) {
        std::string s = it->get<std::string>();
        if (!s.empty()) out.push_back(std::move(s));
    } else if (it->is_array()) {
        for (const auto& elem : *it) {
            if (elem.is_string()) {
                std::string s = elem.get<std::string>();
                if (!s.empty()) out.push_back(std::move(s));
            }
        }
    }
    return out;
}

// Streaming stop-string filter with exact longest-prefix-suffix holdback:
// zero extra delay on normal text, never leaks a partial stop string.
class StopStringFilter {
public:
    explicit StopStringFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    bool enabled() const { return !stops_.empty(); }

    // Returns true if a stop string matched (matched_out set, prefix before match in emit_out).
    bool push(std::string_view piece, std::string& emit_out, std::string& matched_out) {
        emit_out.clear();
        if (stops_.empty()) {
            emit_out.assign(piece.data(), piece.size());
            return false;
        }
        buf_.append(piece.data(), piece.size());

        // Find earliest occurrence of any stop string in buf_
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t i = 0; i < stops_.size(); ++i) {
            size_t p = buf_.find(stops_[i]);
            if (p != std::string::npos &&
                (p < best_pos || (p == best_pos && stops_[i].size() > stops_[best_idx].size()))) {
                best_pos = p;
                best_idx = i;
            }
        }
        if (best_pos != std::string::npos) {
            emit_out = buf_.substr(0, best_pos);
            matched_out = stops_[best_idx];
            buf_.clear();
            return true;
        }

        // Compute longest suffix of buf_ that is a strict prefix of any stop string
        size_t hold = 0;
        for (const auto& st : stops_) {
            size_t max_k = std::min(buf_.size(), st.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (std::memcmp(buf_.data() + buf_.size() - k, st.data(), k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        if (buf_.size() > hold) {
            size_t safe = buf_.size() - hold;
            emit_out = buf_.substr(0, safe);
            buf_.erase(0, safe);
        }
        return false;
    }

    std::string flush() {
        std::string r = std::move(buf_);
        buf_.clear();
        return r;
    }

private:
    std::vector<std::string> stops_;
    std::string buf_;
};

// Apply stop strings on a completed text string (for non-streaming endpoints).
bool truncate_at_stop(std::string& text, const std::vector<std::string>& stops, std::string& matched) {
    if (stops.empty() || text.empty()) return false;
    size_t best_pos = std::string::npos;
    size_t best_idx = 0;
    for (size_t i = 0; i < stops.size(); ++i) {
        size_t p = text.find(stops[i]);
        if (p != std::string::npos &&
            (p < best_pos || (p == best_pos && stops[i].size() > stops[best_idx].size()))) {
            best_pos = p;
            best_idx = i;
        }
    }
    if (best_pos != std::string::npos) {
        text.resize(best_pos);
        matched = stops[best_idx];
        return true;
    }
    return false;
}

ojson build_timings_json(const GenEndStats& st) {
    const int32_t computed = std::max(0, st.prompt_tokens - st.cached_tokens);
    const double pf_tps = (st.prefill_ms > 0.0) ? (computed / (st.prefill_ms / 1000.0)) : 0.0;
    const double dec_tps = (st.decode_ms > 0.0 && st.completion_tokens > 0)
        ? (std::max(1, st.completion_tokens - 1) / (st.decode_ms / 1000.0))
        : 0.0;
    return ojson{
        {"prompt_n", computed},
        {"prompt_ms", std::round(st.prefill_ms * 100.0) / 100.0},
        {"prompt_per_second", std::round(pf_tps * 10.0) / 10.0},
        {"predicted_n", st.completion_tokens},
        {"predicted_ms", std::round(st.decode_ms * 100.0) / 100.0},
        {"predicted_per_second", std::round(dec_tps * 10.0) / 10.0},
        {"cache_n", st.cached_tokens},
        {"verify_steps", st.verify_steps},
        {"think_loop_trigger", st.think_loop_trigger},
        {"think_tokens_forced_at", st.think_tokens_forced_at},
    };
}

std::string json_dump_safe(const ojson& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void add_cors_headers(httplib::Response& res) {
    pico_sec::add_agent_cors_headers(res);
}

void set_error_retry_headers(httplib::Response& res, int status) {
    if (status == 429 || status == 500 || status == 502 || status == 503 || status == 504) {
        res.set_header("x-should-retry", "true");
        if (status == 429 || status == 503) {
            if (!res.has_header("Retry-After") && !res.has_header("retry-after")) {
                res.set_header("Retry-After", status == 429 ? "5" : "2");
            }
        }
    } else if (status >= 400 && status < 500) {
        res.set_header("x-should-retry", "false");
    }
}

void send_json(httplib::Response& res, int status, const ojson& obj) {
    add_cors_headers(res);
    res.set_header("Cache-Control", "no-store");
    res.status = status;
    res.set_content(json_dump_safe(obj), "application/json; charset=utf-8");
}

void send_openai_error(httplib::Response& res, int status, const std::string& msg,
                       const std::string& type = "invalid_request_error",
                       const std::string& code = "") {
    set_error_retry_headers(res, status);
    ojson err = ojson{{"message", msg}, {"type", type}};
    if (!code.empty()) err["code"] = code;
    send_json(res, status, ojson{{"error", std::move(err)}});
}

void send_anthropic_error(httplib::Response& res, int status, const std::string& msg,
                          const std::string& type = "invalid_request_error") {
    set_error_retry_headers(res, status);
    send_json(res, status, ojson{{"type", "error"}, {"error", ojson{{"type", type}, {"message", msg}}}});
}

// Extract the first beta token matching prefix from comma-separated anthropic-beta header.
std::string find_beta_token_with_prefix(const httplib::Request& req, std::string_view prefix) {
    if (!req.has_header("anthropic-beta")) return "";
    std::string hdr = req.get_header_value("anthropic-beta");
    size_t pos = 0;
    while (pos < hdr.size()) {
        size_t comma = hdr.find(',', pos);
        std::string_view tok = (comma == std::string::npos)
            ? std::string_view(hdr).substr(pos)
            : std::string_view(hdr).substr(pos, comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok.size() >= prefix.size() && tok.substr(0, prefix.size()) == prefix) {
            return std::string(tok);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return "";
}

bool sse_write(httplib::DataSink& sink, const std::string& payload) {
    if (!sink.is_writable()) return false;
    return sink.write(payload.data(), payload.size());
}

std::string format_req_log(const char* path, bool stream, const GenEndStats& st,
                           int32_t prompt_len, size_t n_imgs, const std::string& fin,
                           double wall_s) {
    char buf[512];
    int32_t p = st.prompt_tokens > 0 ? st.prompt_tokens : prompt_len;
    if (n_imgs > 0) {
        std::snprintf(buf, sizeof(buf),
                      "path=%s stream=%d prompt=%d cached=%d imgs=%zu comp=%d pf=%.0fms dec=%.0fms fin=%s wall=%.2fs",
                      path, stream ? 1 : 0, p, st.cached_tokens, n_imgs, st.completion_tokens,
                      st.prefill_ms, st.decode_ms, fin.c_str(), wall_s);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "path=%s stream=%d prompt=%d cached=%d comp=%d pf=%.0fms dec=%.0fms fin=%s wall=%.2fs",
                      path, stream ? 1 : 0, p, st.cached_tokens, st.completion_tokens,
                      st.prefill_ms, st.decode_ms, fin.c_str(), wall_s);
    }
    std::string out(buf);
    if (!st.think_loop_trigger.empty()) {
        out += " think_guard=" + st.think_loop_trigger + "@" + std::to_string(st.think_tokens_forced_at);
    }
    return out;
}

}  // namespace

struct PicoHttpServer::Impl {
    httplib::Server svr;
    std::thread srv_thread;
    std::filesystem::path web_root;
    std::atomic<bool> bench_busy_{false};
    std::atomic<int> active_sse_{0};
    pico_sec::ApiKeyManager key_mgr_;

    void setup_routes(PicoHttpServer& self);
    bool check_auth(const PicoHttpServer& self, const httplib::Request& req,
                    httplib::Response& res, bool anthropic_format,
                    bool agent_route = true) const;

    struct RenderedPrompt {
        std::vector<int32_t> prompt_ids;
        std::vector<ProcessedImage> images;
        double vision_prep_sec = 0.0;
        int32_t total_image_tokens = 0;
    };

    RenderedPrompt render_chat_prompt(PicoHttpServer& self, const ojson& messages,
                                      const ojson& tools, const ojson& body);
    int32_t count_chat_tokens(PicoHttpServer& self, const ojson& messages,
                              const ojson& tools, const ojson& body);
    void validate_prompt_len(const PicoHttpServer& self, const std::vector<int32_t>& ids);
    GenRequest build_gen_request(const PicoHttpServer& self, const ojson& body,
                                 const std::string& api, const std::string& path,
                                 std::vector<int32_t> prompt_ids,
                                 std::vector<ProcessedImage> images,
                                 int32_t default_max_tokens,
                                 const char* max_tok_key1, const char* max_tok_key2);

    void handle_openai_chat(PicoHttpServer& self, const httplib::Request& req, httplib::Response& res);
    void handle_openai_completions(PicoHttpServer& self, const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_messages(PicoHttpServer& self, const httplib::Request& req, httplib::Response& res);
    void handle_openai_responses(PicoHttpServer& self, const httplib::Request& req, httplib::Response& res);
    void handle_api_bench(PicoHttpServer& self, const httplib::Request& req, httplib::Response& res);
};

// ============================================================================
// Auth & Prompt Rendering Helpers
// ============================================================================
bool PicoHttpServer::Impl::check_auth(const PicoHttpServer& self, const httplib::Request& req,
                                      httplib::Response& res, bool anthropic_format,
                                      bool agent_route) const {
    return pico_sec::check_auth(key_mgr_, req, res, self.cfg_.cors_allow_origin,
                                anthropic_format, agent_route);
}

PicoHttpServer::Impl::RenderedPrompt PicoHttpServer::Impl::render_chat_prompt(
    PicoHttpServer& self, const ojson& messages, const ojson& tools, const ojson& body) {
    auto [norm_msgs, image_specs] = normalize_multimodal_messages(messages);
    if (image_specs.size() > static_cast<size_t>(pico_sec::kMaxImagesPerRequest)) {
        throw VisionInputError("too many images in request (max 64)");
    }

    ChatEncodeOptions opts;
    opts.add_generation_prompt = true;
    auto [en_think, eff] = Qwen4ChatEncoder::resolve_thinking_from_body(body);
    opts.enable_thinking = en_think;
    opts.reasoning_effort = eff;
    opts.preserve_thinking = opt_bool(body, "preserve_thinking", true);

    Qwen4ChatEncoder enc(self.tok_);
    std::vector<int32_t> base_ids = enc.render_tokens(norm_msgs, tools, opts);

    RenderedPrompt rp;
    if (image_specs.empty()) {
        rp.prompt_ids = std::move(base_ids);
        return rp;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ProcessedImage> processed;
    processed.reserve(image_specs.size());
    std::vector<int32_t> merged_counts;
    merged_counts.reserve(image_specs.size());
    for (const auto& spec : image_specs) {
        ProcessedImage pi = preprocess_image_spec(spec);
        merged_counts.push_back(pi.num_merged_tokens());
        rp.total_image_tokens += pi.num_merged_tokens();
        processed.push_back(std::move(pi));
    }
    rp.vision_prep_sec = std::max(0.0, std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count());

    auto [expanded, offsets] = expand_image_pad_tokens(base_ids, merged_counts);
    for (size_t i = 0; i < processed.size(); ++i) {
        processed[i].token_offset = offsets[i];
    }
    rp.prompt_ids = std::move(expanded);
    rp.images = std::move(processed);
    return rp;
}

int32_t PicoHttpServer::Impl::count_chat_tokens(
    PicoHttpServer& self, const ojson& messages, const ojson& tools, const ojson& body) {
    auto [norm_msgs, image_specs] = normalize_multimodal_messages(messages);
    if (image_specs.size() > static_cast<size_t>(pico_sec::kMaxImagesPerRequest)) {
        throw VisionInputError("too many images in request (max 64)");
    }

    ChatEncodeOptions opts;
    opts.add_generation_prompt = true;
    auto [en_think, eff] = Qwen4ChatEncoder::resolve_thinking_from_body(body);
    opts.enable_thinking = en_think;
    opts.reasoning_effort = eff;
    opts.preserve_thinking = opt_bool(body, "preserve_thinking", true);

    Qwen4ChatEncoder enc(self.tok_);
    std::vector<int32_t> base_ids = enc.render_tokens(norm_msgs, tools, opts);
    if (image_specs.empty()) return static_cast<int32_t>(base_ids.size());

    std::vector<int32_t> counts;
    counts.reserve(image_specs.size());
    for (const auto& spec : image_specs) {
        counts.push_back(estimate_image_tokens(spec));
    }
    auto [expanded, _] = expand_image_pad_tokens(base_ids, counts);
    return static_cast<int32_t>(expanded.size());
}

void PicoHttpServer::Impl::validate_prompt_len(const PicoHttpServer& self, const std::vector<int32_t>& ids) {
    const int32_t max_prompt = self.cfg_.max_context - 8;
    if (ids.empty()) {
        throw std::length_error("empty prompt");
    }
    if (static_cast<int32_t>(ids.size()) >= max_prompt) {
        throw std::length_error("prompt length (" + std::to_string(ids.size()) +
                                " tokens) exceeds max_context limit (" + std::to_string(max_prompt) + " tokens)");
    }
}

GenRequest PicoHttpServer::Impl::build_gen_request(
    const PicoHttpServer& self, const ojson& body,
    const std::string& api, const std::string& path,
    std::vector<int32_t> prompt_ids, std::vector<ProcessedImage> images,
    int32_t default_max_tokens, const char* max_tok_key1, const char* max_tok_key2) {
    GenRequest gr;
    gr.req_id = random_hex(12);
    gr.api = api;
    gr.path = path;
    gr.prompt_ids = std::move(prompt_ids);
    gr.images = std::move(images);

    int32_t raw_max = -1;
    if (max_tok_key1 && body.contains(max_tok_key1) && body[max_tok_key1].is_number()) {
        raw_max = opt_int(body, max_tok_key1, default_max_tokens);
    } else if (max_tok_key2 && body.contains(max_tok_key2) && body[max_tok_key2].is_number()) {
        raw_max = opt_int(body, max_tok_key2, default_max_tokens);
    } else {
        raw_max = default_max_tokens;
    }
    int32_t avail = std::max<int32_t>(1, self.cfg_.max_context - static_cast<int32_t>(gr.prompt_ids.size()) - 1);
    gr.max_tokens = std::min(std::max<int32_t>(1, raw_max), avail);

    gr.temperature = std::max(0.0f, opt_float(body, "temperature", static_cast<float>(default_temperature())));
    gr.top_p = opt_float(body, "top_p", 0.95f);
    gr.top_k = opt_int(body, "top_k", 20);
    const float def_pres = (gr.temperature > 0.0f) ? static_cast<float>(default_presence_penalty()) : 0.0f;
    gr.presence_penalty = opt_float(body, "presence_penalty", def_pres);
    gr.frequency_penalty = opt_float(body, "frequency_penalty", 0.0f);
    gr.repetition_penalty = opt_float(body, "repetition_penalty", 1.0f);

    // Option 3 zero-precision-loss anti-loop guardrails: active by default ONLY for stochastic T > 0
    // so greedy T = 0 stays 100% bit-exact unless explicitly requested by the client.
    const float def_dry = (gr.temperature > 0.0f) ? static_cast<float>(default_dry_multiplier()) : 0.0f;
    gr.dry_multiplier = std::clamp(opt_float(body, "dry_multiplier", def_dry), 0.0f, 5.0f);
    gr.dry_base = std::clamp(opt_float(body, "dry_base", static_cast<float>(default_dry_base())), 1.0f, 4.0f);
    gr.dry_allowed_length = std::clamp(opt_int(body, "dry_allowed_length", default_dry_allowed_length()), 1, 32);
    gr.dry_penalty_last_n = std::clamp(opt_int(body, "dry_penalty_last_n", default_dry_last_n()), 64, 8192);

    std::string req_eff;
    try {
        auto [en_think, eff] = Qwen4ChatEncoder::resolve_thinking_from_body(body);
        (void)en_think;
        req_eff = eff;
    } catch (...) {
        req_eff.clear();
    }
    const int32_t def_rb = (gr.temperature > 0.0f) ? resolve_default_reasoning_budget(req_eff) : 0;
    int32_t rb = opt_int(body, "reasoning_budget", opt_int(body, "thinking_budget", -1));
    if (rb < 0 && body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& ckw = body["chat_template_kwargs"];
        rb = opt_int(ckw, "reasoning_budget", opt_int(ckw, "thinking_budget", -1));
    }
    if (rb < 0 && body.contains("thinking") && body["thinking"].is_object()) {
        const auto& tk = body["thinking"];
        const std::string ttype = opt_str(tk, "type");
        if (ttype.empty() || ttype == "enabled") {
            const int32_t bt = opt_int(tk, "budget_tokens", -1);
            if (bt > 0) rb = bt;
        }
    }
    gr.reasoning_budget = (rb >= 0) ? rb : def_rb;

    const bool def_guard = (gr.temperature > 0.0f) ? default_think_loop_guard() : false;
    gr.think_loop_guard = opt_bool(body, "think_loop_guard", def_guard);
    // Keep answer_reserve active even when reasoning_budget > 0 so short max_tokens requests
    // (e.g., max_tokens=1024 with reasoning_budget=6144) still reserve headroom for the final answer.
    const int32_t def_reserve = (gr.think_loop_guard && gr.max_tokens >= 256)
                                    ? std::min<int32_t>(256, gr.max_tokens / 5)
                                    : 0;
    gr.think_answer_reserve = std::max<int32_t>(0, opt_int(body, "think_answer_reserve", def_reserve));

    gr.seed = pick_seed(body, gr.temperature);
    gr.stop_token_ids = {TOK_IM_END, TOK_ENDOFTEXT};
    if (body.contains("stop_token_ids") && body["stop_token_ids"].is_array()) {
        for (const auto& s : body["stop_token_ids"]) {
            if (s.is_number_integer()) gr.stop_token_ids.push_back(static_cast<int32_t>(s.get<int64_t>()));
        }
    }
    return gr;
}

// ============================================================================
// 1. OpenAI Chat Completions: POST /v1/chat/completions
namespace {
struct PrepGuard {
    EngineRunner& runner;
    bool active = true;
    explicit PrepGuard(EngineRunner& r) : runner(r) { runner.begin_prep(); }
    void release() {
        if (active) {
            active = false;
            runner.end_prep();
        }
    }
    ~PrepGuard() { release(); }
};
}  // namespace

// ============================================================================
void PicoHttpServer::Impl::handle_openai_chat(PicoHttpServer& self, const httplib::Request& req,
                                              httplib::Response& res) {
    if (!check_auth(self, req, res, false)) return;
    PrepGuard prep_guard(self.runner_);

    ojson body;
    try {
        body = pico_sec::parse_json_safe(req.body);
        std::string().swap(const_cast<std::string&>(req.body));
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
        std::string().swap(const_cast<std::string&>(req.body));
        self.metrics_.record_non_inference_error("/v1/chat/completions", "invalid_json");
        send_openai_error(res, 400, std::string("Invalid JSON: ") + e.what());
        return;
    }

    const bool stream = opt_bool(body, "stream", false);
    const std::string model_name = opt_str(body, "model", self.cfg_.alias);
    const std::string mon_id = self.metrics_.monitor_begin("/v1/chat/completions", model_name, body, stream);
    auto tracker = std::make_shared<RequestTracker>(self.metrics_, "/v1/chat/completions", "openai", stream);

    RenderedPrompt rp;
    try {
        ojson messages = body.contains("messages") ? body["messages"] : ojson::array();
        ojson tools = body.contains("tools") ? body["tools"] : ojson();
        if (body.contains("tool_choice")) {
            std::tie(messages, tools) = apply_tool_choice(messages, tools, body["tool_choice"]);
        }
        if (body.contains("response_format")) {
            messages = apply_response_format(messages, body["response_format"]);
        }
        rp = render_chat_prompt(self, messages, tools, body);
        if (!rp.images.empty()) {
            tracker->record_vision_preprocess(static_cast<int32_t>(rp.images.size()),
                                              rp.total_image_tokens, rp.vision_prep_sec);
        }
        validate_prompt_len(self, rp.prompt_ids);
    } catch (const std::length_error& e) {
        tracker->record_error("context_length_exceeded");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what(), "invalid_request_error", "context_length_exceeded");
        return;
    } catch (const VisionOverloadedError& e) {
        tracker->record_error("rate_limit_error");
        self.metrics_.monitor_finish(mon_id, 429, {}, {}, e.what());
        res.set_header("Retry-After", "5");
        send_openai_error(res, 429, e.what(), "rate_limit_error", "vision_busy");
        return;
    } catch (const VisionInputError& e) {
        tracker->record_error("invalid_image");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what(), "invalid_request_error", "invalid_image");
        return;
    } catch (const std::exception& e) {
        tracker->record_error("server_error");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what());
        return;
    }

    const size_t n_imgs = rp.images.size();
    const int32_t prompt_len = static_cast<int32_t>(rp.prompt_ids.size());
    const bool starts_in_think = (!rp.prompt_ids.empty() && rp.prompt_ids.back() == TOK_THINK_O);
    const std::vector<std::string> stop_strs = extract_stop_strings(body, "stop");
    bool include_usage = false;
    if (body.contains("stream_options") && body["stream_options"].is_object()) {
        include_usage = opt_bool(body["stream_options"], "include_usage", false);
    }

    GenRequest gr = build_gen_request(self, body, "openai", "/v1/chat/completions",
                                      std::move(rp.prompt_ids), std::move(rp.images),
                                      4096, "max_completion_tokens", "max_tokens");
    body = ojson();  // Release parsed request JSON tree before long generation / SSE stream
    const std::string cid = "chatcmpl-" + random_hex(16);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    auto gen_stream = std::make_shared<GenStream>();
    tracker->on_engine_start();
    self.runner_.submit(std::move(gr), gen_stream);
    prep_guard.release();

    if (!stream) {
        std::vector<int32_t> gen_ids;
        GenEndStats end_stats;
        while (true) {
            int32_t tok = -1;
            auto r = gen_stream->pop(tok, end_stats, 1000);
            if (r == GenStream::PopResult::TIMEOUT) continue;
            if (r == GenStream::PopResult::TOKEN) {
                tracker->on_token();
                gen_ids.push_back(tok);
            } else {
                break;
            }
        }
        tracker->on_engine_finish();

        if (!end_stats.error_msg.empty()) {
            tracker->record_error("engine_error");
            self.metrics_.monitor_finish(mon_id, 500, {}, {}, end_stats.error_msg);
            send_openai_error(res, 500, end_stats.error_msg, "server_error");
            return;
        }

        std::vector<int32_t> parse_ids;
        if (starts_in_think) {
            parse_ids.reserve(gen_ids.size() + 1);
            parse_ids.push_back(TOK_THINK_O);
            parse_ids.insert(parse_ids.end(), gen_ids.begin(), gen_ids.end());
        } else {
            parse_ids = gen_ids;
        }
        auto parsed = safe_parse_assistant_output(parse_ids, self.tok_);

        std::string content_str = parsed.content.value_or("");
        std::string matched_stop;
        bool hit_stop_str = truncate_at_stop(content_str, stop_strs, matched_stop);

        std::string fin = end_stats.finish_reason;
        if (hit_stop_str) fin = "stop";
        if (!parsed.tool_calls.empty() && fin == "stop") fin = "tool_calls";

        ojson msg = ojson{{"role", "assistant"}};
        if (!parsed.tool_calls.empty()) {
            msg["content"] = content_str.empty() ? ojson(nullptr) : ojson(content_str);
        } else {
            msg["content"] = content_str;
        }
        int32_t reasoning_toks = 0;
        if (parsed.reasoning_content.has_value() && !parsed.reasoning_content->empty()) {
            msg["reasoning_content"] = *parsed.reasoning_content;
            self.metrics_.monitor_append_delta(mon_id, content_str, *parsed.reasoning_content);
            reasoning_toks = static_cast<int32_t>(self.tok_.tokenize_segment(*parsed.reasoning_content, false).size());
        } else if (!content_str.empty()) {
            self.metrics_.monitor_append_delta(mon_id, content_str, "");
        }
        if (!parsed.tool_calls.empty()) {
            ojson tcs = ojson::array();
            for (const auto& tc : parsed.tool_calls) {
                std::string call_id = "call_" + random_hex(8);
                std::string arg_s = json_dump_safe(tc.arguments);
                self.metrics_.monitor_record_tool_call(mon_id, call_id, tc.name, arg_s);
                tcs.push_back(ojson{
                    {"id", std::move(call_id)},
                    {"type", "function"},
                    {"function", ojson{{"name", tc.name}, {"arguments", std::move(arg_s)}}},
                });
            }
            msg["tool_calls"] = std::move(tcs);
        }

        const int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
        const int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : static_cast<int32_t>(gen_ids.size());
        const int32_t cached_toks = end_stats.cached_tokens;
        ojson usage = ojson{
            {"prompt_tokens", p_toks},
            {"completion_tokens", c_toks},
            {"total_tokens", p_toks + c_toks},
            {"prompt_tokens_details", ojson{{"cached_tokens", cached_toks}}},
            {"completion_tokens_details", ojson{{"reasoning_tokens", reasoning_toks}}},
        };
        ojson timings = build_timings_json(end_stats);
        ojson resp = ojson{
            {"id", cid},
            {"object", "chat.completion"},
            {"created", created},
            {"model", model_name},
            {"choices", ojson::array({ojson{{"index", 0}, {"message", std::move(msg)}, {"finish_reason", fin}}})},
            {"usage", usage},
            {"timings", timings},
        };
        self.metrics_.monitor_set_json_response(mon_id, 200, resp);
        self.metrics_.monitor_finish(mon_id, 200, usage, timings);
        tracker->record_complete(end_stats, prompt_len, fin, mon_id);
        self.metrics_.log("srv", "info",
                          format_req_log("/v1/chat/completions", false, end_stats, prompt_len, n_imgs, fin, tracker->elapsed_sec()));
        res.set_header("x-reasoning-included", "1");
        send_json(res, 200, resp);
        return;
    }

    // ---- Streaming OpenAI Chat Completions SSE ----
    add_cors_headers(res);
    res.set_header("x-reasoning-included", "1");
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    auto finalized = std::make_shared<std::atomic<bool>>(false);
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [&self, gen_stream, tracker, mon_id, cid, created, model_name, prompt_len, n_imgs,
         starts_in_think, stop_strs, include_usage, finalized](size_t, httplib::DataSink& sink) -> bool {
            bool in_think = starts_in_think;
            bool in_tool = false;
            bool sent_role = false;
            bool had_tool_calls = false;
            bool hit_stop_str = false;
            bool client_dead = false;
            int tool_call_index = 0;
            int32_t streamed_toks = 0;
            int32_t reasoning_toks = 0;
            std::vector<int32_t> tool_ids;
            IncrementalUTF8Decoder utf8;
            StopStringFilter stop_filter(stop_strs);
            GenEndStats end_stats;

            auto send_delta = [&](const ojson& delta, const ojson& fin_reason = nullptr) -> bool {
                ojson d = delta;
                if (!sent_role && !d.empty()) {
                    d["role"] = "assistant";
                    sent_role = true;
                }
                ojson chunk = ojson{
                    {"id", cid},
                    {"object", "chat.completion.chunk"},
                    {"created", created},
                    {"model", model_name},
                    {"choices", ojson::array({ojson{{"index", 0}, {"delta", std::move(d)}, {"finish_reason", fin_reason}}})},
                };
                std::string wire = "data: " + json_dump_safe(chunk) + "\n\n";
                if (!sse_write(sink, wire)) {
                    client_dead = true;
                    gen_stream->cancel();
                    return false;
                }
                return true;
            };

            auto emit_content_piece = [&](std::string_view text) -> bool {
                if (text.empty()) return true;
                std::string emit, matched;
                if (stop_filter.push(text, emit, matched)) {
                    hit_stop_str = true;
                    if (!emit.empty()) {
                        self.metrics_.monitor_append_delta(mon_id, emit, "");
                        if (!send_delta(ojson{{"content", emit}})) return false;
                    }
                    gen_stream->cancel();
                    return false;
                }
                if (!emit.empty()) {
                    self.metrics_.monitor_append_delta(mon_id, emit, "");
                    if (!send_delta(ojson{{"content", emit}})) return false;
                }
                return true;
            };

            while (!client_dead && !hit_stop_str) {
                int32_t tid = -1;
                auto r = gen_stream->pop(tid, end_stats, 4000);
                if (r == GenStream::PopResult::TIMEOUT) {
                    if (!sse_write(sink, ": keepalive\n\n")) {
                        client_dead = true;
                        gen_stream->cancel();
                        break;
                    }
                    continue;
                }
                if (r == GenStream::PopResult::END) break;

                tracker->on_token();
                ++streamed_toks;
                if (tid == TOK_THINK_O) {
                    in_think = true;
                    self.metrics_.set_live_phase("thinking");
                    continue;
                }
                if (tid == TOK_THINK_C) {
                    std::string s = utf8.flush();
                    if (!s.empty()) {
                        self.metrics_.monitor_append_delta(mon_id, "", s);
                        if (!send_delta(ojson{{"reasoning_content", s}})) break;
                    }
                    in_think = false;
                    self.metrics_.set_live_phase("answering");
                    continue;
                }
                if (tid == TOK_TOOL_CALL_O) {
                    std::string s = utf8.flush();
                    if (!s.empty()) {
                        if (in_think) {
                            self.metrics_.monitor_append_delta(mon_id, "", s);
                            if (!send_delta(ojson{{"reasoning_content", s}})) break;
                        } else {
                            if (!emit_content_piece(s)) break;
                        }
                    }
                    in_think = false;
                    in_tool = true;
                    tool_ids.clear();
                    tool_ids.push_back(TOK_TOOL_CALL_O);
                    self.metrics_.set_live_phase("writing a tool call");
                    continue;
                }
                if (in_tool) {
                    tool_ids.push_back(tid);
                    if (tid == TOK_TOOL_CALL_C) {
                        in_tool = false;
                        auto parsed = safe_parse_assistant_output(tool_ids, self.tok_);
                        if (!parsed.tool_calls.empty()) {
                            for (const auto& tc : parsed.tool_calls) {
                                had_tool_calls = true;
                                std::string call_id = "call_" + random_hex(8);
                                std::string arg_s = json_dump_safe(tc.arguments);
                                self.metrics_.monitor_record_tool_call(mon_id, call_id, tc.name, arg_s);
                                self.metrics_.set_live_phase("writing a tool call: " + tc.name);
                                ojson delta = ojson{
                                    {"tool_calls", ojson::array({ojson{
                                        {"index", tool_call_index++},
                                        {"id", std::move(call_id)},
                                        {"type", "function"},
                                        {"function", ojson{{"name", tc.name}, {"arguments", std::move(arg_s)}}},
                                    }})}
                                };
                                if (!send_delta(delta)) break;
                            }
                        } else {
                            std::string raw = self.tok_.decode(tool_ids);
                            if (!emit_content_piece(raw)) break;
                        }
                        tool_ids.clear();
                    }
                    continue;
                }

                if (in_think) {
                    ++reasoning_toks;
                    self.metrics_.set_live_phase("thinking");
                } else {
                    self.metrics_.set_live_phase("answering");
                }

                std::string piece = utf8.feed(self.tok_.decode_token_bytes(tid));
                if (!piece.empty()) {
                    if (in_think) {
                        self.metrics_.monitor_append_delta(mon_id, "", piece);
                        if (!send_delta(ojson{{"reasoning_content", piece}})) break;
                    } else {
                        if (!emit_content_piece(piece)) break;
                    }
                }
            }

            // Drain authoritative engine completion stats if we stopped early due to stop string
            if (hit_stop_str) {
                GenEndStats drained;
                if (gen_stream->wait_finish(drained, 2000)) {
                    end_stats = std::move(drained);
                }
                if (end_stats.prompt_tokens <= 0) end_stats.prompt_tokens = prompt_len;
                if (end_stats.completion_tokens <= 0) end_stats.completion_tokens = streamed_toks;
                if (end_stats.cached_tokens <= 0) {
                    auto lp = gen_stream->live_prefill();
                    if (lp.ready) {
                        end_stats.cached_tokens = lp.cached_tokens;
                        if (end_stats.prefill_ms <= 0.0) end_stats.prefill_ms = lp.prefill_ms;
                    }
                }
            }

            self.metrics_.set_live_phase("");
            tracker->on_engine_finish();

            if (client_dead) {
                finalized->store(true, std::memory_order_release);
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
                self.metrics_.log("srv", "info",
                                  "path=/v1/chat/completions stream=1 prompt=" + std::to_string(prompt_len) + " CANCELLED");
                return false;
            }

            if (!hit_stop_str) {
                if (in_tool && !tool_ids.empty()) {
                    std::string raw = self.tok_.decode(tool_ids);
                    emit_content_piece(raw);
                }
                std::string tail = utf8.flush();
                if (!tail.empty()) {
                    if (in_think) {
                        self.metrics_.monitor_append_delta(mon_id, "", tail);
                        send_delta(ojson{{"reasoning_content", tail}});
                    } else {
                        emit_content_piece(tail);
                    }
                }
                std::string rem = stop_filter.flush();
                if (!rem.empty()) {
                    self.metrics_.monitor_append_delta(mon_id, rem, "");
                    send_delta(ojson{{"content", rem}});
                }
            }

            std::string fin = hit_stop_str ? "stop" : (end_stats.finish_reason.empty() ? "stop" : end_stats.finish_reason);
            if (had_tool_calls && fin == "stop") fin = "tool_calls";
            send_delta(ojson::object(), fin);

            const int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
            const int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : streamed_toks;
            const int32_t cached_toks = end_stats.cached_tokens;
            ojson usage = ojson{
                {"prompt_tokens", p_toks},
                {"completion_tokens", c_toks},
                {"total_tokens", p_toks + c_toks},
                {"prompt_tokens_details", ojson{{"cached_tokens", cached_toks}}},
                {"completion_tokens_details", ojson{{"reasoning_tokens", reasoning_toks}}},
            };
            ojson timings = build_timings_json(end_stats);

            if (include_usage) {
                ojson uchunk = ojson{
                    {"id", cid},
                    {"object", "chat.completion.chunk"},
                    {"created", created},
                    {"model", model_name},
                    {"choices", ojson::array()},
                    {"usage", usage},
                    {"timings", timings},
                };
                sse_write(sink, "data: " + json_dump_safe(uchunk) + "\n\n");
            }
            sse_write(sink, "data: [DONE]\n\n");
            sink.done();

            finalized->store(true, std::memory_order_release);
            self.metrics_.monitor_finish(mon_id, 200, usage, timings);
            tracker->record_complete(end_stats, prompt_len, fin, mon_id);
            self.metrics_.log("srv", "info",
                              format_req_log("/v1/chat/completions", true, end_stats, prompt_len, n_imgs, fin, tracker->elapsed_sec()));
            return true;
        },
        [&self, gen_stream, tracker, mon_id, finalized](bool) {
            if (!finalized->exchange(true, std::memory_order_acq_rel)) {
                gen_stream->cancel();
                self.metrics_.set_live_phase("");
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
            }
        });
}

// ============================================================================
// 2. OpenAI Legacy Completions: POST /v1/completions
// ============================================================================
void PicoHttpServer::Impl::handle_openai_completions(PicoHttpServer& self, const httplib::Request& req,
                                                     httplib::Response& res) {
    if (!check_auth(self, req, res, false)) return;
    PrepGuard prep_guard(self.runner_);

    ojson body;
    try {
        body = pico_sec::parse_json_safe(req.body);
        std::string().swap(const_cast<std::string&>(req.body));
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
        std::string().swap(const_cast<std::string&>(req.body));
        self.metrics_.record_non_inference_error("/v1/completions", "invalid_json");
        send_openai_error(res, 400, std::string("Invalid JSON: ") + e.what());
        return;
    }

    const bool stream = opt_bool(body, "stream", false);
    const bool echo = opt_bool(body, "echo", false);
    const std::string model_name = opt_str(body, "model", self.cfg_.alias);
    const std::string mon_id = self.metrics_.monitor_begin("/v1/completions", model_name, body, stream);
    auto tracker = std::make_shared<RequestTracker>(self.metrics_, "/v1/completions", "openai", stream);

    std::vector<int32_t> prompt_ids;
    std::string prompt_text;
    try {
        if (!body.contains("prompt")) throw std::invalid_argument("missing prompt");
        const auto& p = body["prompt"];
        if (p.is_string()) {
            prompt_text = p.get<std::string>();
            prompt_ids = self.tok_.tokenize_segment(prompt_text, true);
        } else if (p.is_array() && !p.empty()) {
            if (p[0].is_number_integer()) {
                if (p.size() > static_cast<size_t>(self.cfg_.max_context)) {
                    throw std::length_error("prompt token array exceeds max_context limit");
                }
                const int32_t vsz = self.tok_.vocab_size();
                prompt_ids.reserve(p.size());
                for (const auto& id : p) {
                    if (!id.is_number_integer()) throw std::invalid_argument("prompt token IDs must be integers");
                    int64_t tid = id.get<int64_t>();
                    if (tid < 0 || tid >= vsz) throw std::invalid_argument("prompt token ID out of vocab range");
                    prompt_ids.push_back(static_cast<int32_t>(tid));
                }
                if (echo) prompt_text = self.tok_.decode(prompt_ids);
            } else if (p[0].is_string()) {
                prompt_text = p[0].get<std::string>();
                prompt_ids = self.tok_.tokenize_segment(prompt_text, true);
            }
        } else {
            throw std::invalid_argument("unsupported prompt type");
        }
        validate_prompt_len(self, prompt_ids);
    } catch (const std::length_error& e) {
        tracker->record_error("context_length_exceeded");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what(), "invalid_request_error", "context_length_exceeded");
        return;
    } catch (const std::exception& e) {
        tracker->record_error("server_error");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what());
        return;
    }

    const int32_t prompt_len = static_cast<int32_t>(prompt_ids.size());
    const std::vector<std::string> stop_strs = extract_stop_strings(body, "stop");
    bool include_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                         opt_bool(body["stream_options"], "include_usage", false);

    GenRequest gr = build_gen_request(self, body, "openai", "/v1/completions",
                                      std::move(prompt_ids), {}, 256, "max_tokens", nullptr);
    body = ojson();
    const std::string cid = "cmpl-" + random_hex(16);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    auto gen_stream = std::make_shared<GenStream>();
    tracker->on_engine_start();
    self.runner_.submit(std::move(gr), gen_stream);
    prep_guard.release();

    if (!stream) {
        std::vector<int32_t> gen_ids;
        GenEndStats end_stats;
        while (true) {
            int32_t tok = -1;
            auto r = gen_stream->pop(tok, end_stats, 1000);
            if (r == GenStream::PopResult::TIMEOUT) continue;
            if (r == GenStream::PopResult::TOKEN) {
                tracker->on_token();
                gen_ids.push_back(tok);
            } else {
                break;
            }
        }
        tracker->on_engine_finish();
        std::string txt = self.tok_.decode(gen_ids, false);
        std::string matched;
        bool hit = truncate_at_stop(txt, stop_strs, matched);
        std::string fin = hit ? "stop" : end_stats.finish_reason;
        std::string full_txt = echo ? (prompt_text + txt) : txt;
        self.metrics_.monitor_append_delta(mon_id, full_txt, "");

        int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
        int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : static_cast<int32_t>(gen_ids.size());
        ojson usage = ojson{
            {"prompt_tokens", p_toks},
            {"completion_tokens", c_toks},
            {"total_tokens", p_toks + c_toks},
            {"prompt_tokens_details", ojson{{"cached_tokens", end_stats.cached_tokens}}},
        };
        ojson timings = build_timings_json(end_stats);
        ojson resp = ojson{
            {"id", cid},
            {"object", "text_completion"},
            {"created", created},
            {"model", model_name},
            {"choices", ojson::array({ojson{{"text", full_txt}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", fin}}})},
            {"usage", usage},
            {"timings", timings},
        };
        self.metrics_.monitor_set_json_response(mon_id, 200, resp);
        self.metrics_.monitor_finish(mon_id, 200, usage, timings);
        tracker->record_complete(end_stats, prompt_len, fin, mon_id);
        send_json(res, 200, resp);
        return;
    }

    add_cors_headers(res);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    auto finalized = std::make_shared<std::atomic<bool>>(false);
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [&self, gen_stream, tracker, mon_id, cid, created, model_name, prompt_len, echo,
         prompt_text, stop_strs, include_usage, finalized](size_t, httplib::DataSink& sink) -> bool {
            IncrementalUTF8Decoder utf8;
            StopStringFilter stop_filter(stop_strs);
            GenEndStats end_stats;
            bool client_dead = false, hit_stop = false;
            int32_t streamed_toks = 0;

            auto send_chunk = [&](const std::string& text, const ojson& fin) -> bool {
                ojson c = ojson{
                    {"id", cid},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", model_name},
                    {"choices", ojson::array({ojson{{"text", text}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", fin}}})},
                };
                if (!sse_write(sink, "data: " + json_dump_safe(c) + "\n\n")) {
                    client_dead = true;
                    gen_stream->cancel();
                    return false;
                }
                return true;
            };

            if (echo && !prompt_text.empty()) {
                send_chunk(prompt_text, nullptr);
            }

            while (!client_dead && !hit_stop) {
                int32_t tid = -1;
                auto r = gen_stream->pop(tid, end_stats, 4000);
                if (r == GenStream::PopResult::TIMEOUT) {
                    if (!sse_write(sink, ": keepalive\n\n")) { client_dead = true; gen_stream->cancel(); break; }
                    continue;
                }
                if (r == GenStream::PopResult::END) break;
                tracker->on_token();
                ++streamed_toks;
                std::string piece = utf8.feed(self.tok_.decode_token_bytes(tid));
                if (!piece.empty()) {
                    std::string emit, matched;
                    if (stop_filter.push(piece, emit, matched)) {
                        hit_stop = true;
                        if (!emit.empty()) { self.metrics_.monitor_append_delta(mon_id, emit, ""); send_chunk(emit, nullptr); }
                        gen_stream->cancel();
                        break;
                    }
                    if (!emit.empty()) {
                        self.metrics_.monitor_append_delta(mon_id, emit, "");
                        if (!send_chunk(emit, nullptr)) break;
                    }
                }
            }
            if (hit_stop) {
                GenEndStats drained;
                if (gen_stream->wait_finish(drained, 2000)) {
                    end_stats = std::move(drained);
                }
                if (end_stats.prompt_tokens <= 0) end_stats.prompt_tokens = prompt_len;
                if (end_stats.completion_tokens <= 0) end_stats.completion_tokens = streamed_toks;
                if (end_stats.cached_tokens <= 0) {
                    auto lp = gen_stream->live_prefill();
                    if (lp.ready) {
                        end_stats.cached_tokens = lp.cached_tokens;
                        if (end_stats.prefill_ms <= 0.0) end_stats.prefill_ms = lp.prefill_ms;
                    }
                }
            }
            tracker->on_engine_finish();
            if (client_dead) {
                finalized->store(true, std::memory_order_release);
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
                return false;
            }
            if (!hit_stop) {
                std::string tail = utf8.flush() + stop_filter.flush();
                if (!tail.empty()) { self.metrics_.monitor_append_delta(mon_id, tail, ""); send_chunk(tail, nullptr); }
            }
            std::string fin = hit_stop ? "stop" : (end_stats.finish_reason.empty() ? "stop" : end_stats.finish_reason);
            send_chunk("", fin);
            int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
            int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : streamed_toks;
            ojson usage = ojson{
                {"prompt_tokens", p_toks},
                {"completion_tokens", c_toks},
                {"total_tokens", p_toks + c_toks},
                {"prompt_tokens_details", ojson{{"cached_tokens", end_stats.cached_tokens}}},
            };
            ojson timings = build_timings_json(end_stats);
            if (include_usage) {
                ojson u = ojson{{"id", cid}, {"object", "text_completion"}, {"created", created},
                                {"model", model_name}, {"choices", ojson::array()}, {"usage", usage}};
                sse_write(sink, "data: " + json_dump_safe(u) + "\n\n");
            }
            sse_write(sink, "data: [DONE]\n\n");
            sink.done();
            finalized->store(true, std::memory_order_release);
            self.metrics_.monitor_finish(mon_id, 200, usage, timings);
            tracker->record_complete(end_stats, prompt_len, fin, mon_id);
            return true;
        },
        [&self, gen_stream, tracker, mon_id, finalized](bool) {
            if (!finalized->exchange(true, std::memory_order_acq_rel)) {
                gen_stream->cancel();
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
            }
        });
}

// ============================================================================
// 3. Anthropic Messages API: POST /v1/messages
// ============================================================================
void PicoHttpServer::Impl::handle_anthropic_messages(PicoHttpServer& self, const httplib::Request& req,
                                                     httplib::Response& res) {
    if (!check_auth(self, req, res, true)) return;
    PrepGuard prep_guard(self.runner_);

    ojson body;
    try {
        body = pico_sec::parse_json_safe(req.body);
        std::string().swap(const_cast<std::string&>(req.body));
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
        std::string().swap(const_cast<std::string&>(req.body));
        self.metrics_.record_non_inference_error("/v1/messages", "invalid_json");
        send_anthropic_error(res, 400, std::string("Invalid JSON: ") + e.what());
        return;
    }

    // Claude Code server-side auto-mode classifier review (dangerous-tool-use-* + safeguards):
    // Local Qwen4 has no Anthropic server-side safety classifier. Returning a documented 400
    // naming the beta token lets Claude Code smoothly fall back instead of denying actions
    // with "no safety verdict".
    {
        std::string dtu_beta = find_beta_token_with_prefix(req, "dangerous-tool-use-");
        bool has_safeguards = body.contains("safeguards") && !body["safeguards"].is_null();
        if (!dtu_beta.empty() || has_safeguards) {
            std::string tok = dtu_beta.empty() ? "dangerous-tool-use-2026-09-03" : dtu_beta;
            self.metrics_.record_non_inference_error("/v1/messages", "unsupported_safeguards");
            send_anthropic_error(
                res, 400,
                "Unexpected value(s) `" + tok + "` for the `anthropic-beta` header; "
                "server-side `safeguards` classifier is not supported by local model "
                "(capability_rejected: beta_header:" + tok + ")");
            return;
        }
    }

    const bool stream = opt_bool(body, "stream", false);
    const std::string model_name = opt_str(body, "model", self.cfg_.alias);
    const std::string mon_id = self.metrics_.monitor_begin("/v1/messages", model_name, body, stream);
    auto tracker = std::make_shared<RequestTracker>(self.metrics_, "/v1/messages", "anthropic", stream);

    RenderedPrompt rp;
    try {
        auto [messages, tools] = anthropic_to_openai_messages(body);
        if (body.contains("tool_choice")) {
            std::tie(messages, tools) = apply_tool_choice(messages, tools, body["tool_choice"]);
        }
        if (body.contains("output_config") && body["output_config"].is_object() &&
            body["output_config"].contains("format") && body["output_config"]["format"].is_object()) {
            messages = apply_response_format(messages, body["output_config"]["format"]);
        }
        rp = render_chat_prompt(self, messages, tools, body);
        if (!rp.images.empty()) {
            tracker->record_vision_preprocess(static_cast<int32_t>(rp.images.size()),
                                              rp.total_image_tokens, rp.vision_prep_sec);
        }
        validate_prompt_len(self, rp.prompt_ids);
    } catch (const std::length_error& e) {
        tracker->record_error("context_length_exceeded");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_anthropic_error(res, 400, e.what());
        return;
    } catch (const VisionOverloadedError& e) {
        tracker->record_error("rate_limit_error");
        self.metrics_.monitor_finish(mon_id, 429, {}, {}, e.what());
        res.set_header("Retry-After", "5");
        send_anthropic_error(res, 429, e.what(), "rate_limit_error");
        return;
    } catch (const VisionInputError& e) {
        tracker->record_error("invalid_image");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_anthropic_error(res, 400, e.what());
        return;
    } catch (const std::exception& e) {
        tracker->record_error("server_error");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_anthropic_error(res, 400, e.what());
        return;
    }

    const size_t n_imgs = rp.images.size();
    const int32_t prompt_len = static_cast<int32_t>(rp.prompt_ids.size());
    const bool starts_in_think = (!rp.prompt_ids.empty() && rp.prompt_ids.back() == TOK_THINK_O);
    const std::vector<std::string> stop_seqs = extract_stop_strings(body, "stop_sequences");

    GenRequest gr = build_gen_request(self, body, "anthropic", "/v1/messages",
                                      std::move(rp.prompt_ids), std::move(rp.images),
                                      4096, "max_tokens", nullptr);
    body = ojson();
    const std::string mid = "msg_" + random_hex(16);
    auto gen_stream = std::make_shared<GenStream>();
    tracker->on_engine_start();
    self.runner_.submit(std::move(gr), gen_stream);
    prep_guard.release();

    if (!stream) {
        std::vector<int32_t> gen_ids;
        GenEndStats end_stats;
        while (true) {
            int32_t tok = -1;
            auto r = gen_stream->pop(tok, end_stats, 1000);
            if (r == GenStream::PopResult::TIMEOUT) continue;
            if (r == GenStream::PopResult::TOKEN) {
                tracker->on_token();
                gen_ids.push_back(tok);
            } else {
                break;
            }
        }
        tracker->on_engine_finish();

        if (!end_stats.error_msg.empty()) {
            tracker->record_error("engine_error");
            self.metrics_.monitor_finish(mon_id, 500, {}, {}, end_stats.error_msg);
            send_anthropic_error(res, 500, end_stats.error_msg, "api_error");
            return;
        }

        std::vector<int32_t> parse_ids;
        if (starts_in_think) {
            parse_ids.reserve(gen_ids.size() + 1);
            parse_ids.push_back(TOK_THINK_O);
            parse_ids.insert(parse_ids.end(), gen_ids.begin(), gen_ids.end());
        } else {
            parse_ids = gen_ids;
        }
        auto parsed = safe_parse_assistant_output(parse_ids, self.tok_);

        ojson content_blocks = ojson::array();
        if (parsed.reasoning_content.has_value() && !parsed.reasoning_content->empty()) {
            content_blocks.push_back(ojson{{"type", "thinking"}, {"thinking", *parsed.reasoning_content}});
        }
        std::string content_str = parsed.content.value_or("");
        std::string matched_stop;
        bool hit_stop_seq = truncate_at_stop(content_str, stop_seqs, matched_stop);
        if (!content_str.empty()) {
            content_blocks.push_back(ojson{{"type", "text"}, {"text", content_str}});
        }
        self.metrics_.monitor_append_delta(mon_id, content_str, parsed.reasoning_content.value_or(""));

        std::string stop_reason = hit_stop_seq
            ? "stop_sequence"
            : (end_stats.finish_reason == "stop" ? "end_turn" : "max_tokens");
        if (!parsed.tool_calls.empty()) {
            for (const auto& tc : parsed.tool_calls) {
                std::string tid = "toolu_" + random_hex(12);
                self.metrics_.monitor_record_tool_call(mon_id, tid, tc.name, json_dump_safe(tc.arguments));
                content_blocks.push_back(ojson{
                    {"type", "tool_use"},
                    {"id", std::move(tid)},
                    {"name", tc.name},
                    {"input", tc.arguments},
                });
            }
            stop_reason = "tool_use";
        }
        if (content_blocks.empty()) {
            content_blocks.push_back(ojson{{"type", "text"}, {"text", ""}});
        }

        const int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
        const int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : static_cast<int32_t>(gen_ids.size());
        const int32_t cached_toks = end_stats.cached_tokens;
        ojson usage = ojson{
            {"input_tokens", std::max(0, p_toks - cached_toks)},
            {"cache_read_input_tokens", cached_toks},
            {"cache_creation_input_tokens", 0},
            {"output_tokens", c_toks},
        };
        ojson timings = build_timings_json(end_stats);
        ojson resp = ojson{
            {"id", mid},
            {"type", "message"},
            {"role", "assistant"},
            {"model", model_name},
            {"content", std::move(content_blocks)},
            {"stop_reason", stop_reason},
            {"stop_sequence", hit_stop_seq ? ojson(matched_stop) : ojson(nullptr)},
            {"usage", usage},
        };
        self.metrics_.monitor_set_json_response(mon_id, 200, resp);
        self.metrics_.monitor_finish(mon_id, 200, usage, timings);
        tracker->record_complete(end_stats, prompt_len, stop_reason, mon_id);
        self.metrics_.log("srv", "info",
                          format_req_log("/v1/messages", false, end_stats, prompt_len, n_imgs, stop_reason, tracker->elapsed_sec()));
        send_json(res, 200, resp);
        return;
    }

    // ---- Streaming Anthropic Messages SSE ----
    add_cors_headers(res);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    auto finalized = std::make_shared<std::atomic<bool>>(false);
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [&self, gen_stream, tracker, mon_id, mid, model_name, prompt_len, n_imgs,
         starts_in_think, stop_seqs, finalized](size_t, httplib::DataSink& sink) -> bool {
            bool client_dead = false;
            bool hit_stop_seq = false;
            int32_t streamed_toks = 0;
            std::string matched_stop;

            auto send_ev = [&](const char* name, const ojson& data) -> bool {
                std::string wire = std::string("event: ") + name + "\ndata: " + json_dump_safe(data) + "\n\n";
                if (!sse_write(sink, wire)) {
                    client_dead = true;
                    gen_stream->cancel();
                    return false;
                }
                return true;
            };

            if (!send_ev("message_start", ojson{
                    {"type", "message_start"},
                    {"message", ojson{
                        {"id", mid},
                        {"type", "message"},
                        {"role", "assistant"},
                        {"model", model_name},
                        {"content", ojson::array()},
                        {"stop_reason", nullptr},
                        {"stop_sequence", nullptr},
                        {"usage", ojson{
                            {"input_tokens", prompt_len},
                            {"cache_creation_input_tokens", 0},
                            {"cache_read_input_tokens", 0},
                            {"output_tokens", 0},
                        }},
                    }},
                })) {
                finalized->store(true, std::memory_order_release);
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
                return false;
            }

            int blk_idx = -1;
            int cur_type = 0;  // 0=none, 1=thinking, 2=text
            bool in_think = starts_in_think;
            bool in_tool = false;
            bool had_tool = false;
            std::vector<int32_t> tool_ids;
            IncrementalUTF8Decoder utf8;
            StopStringFilter stop_filter(stop_seqs);
            GenEndStats end_stats;

            auto close_block = [&]() -> bool {
                if (cur_type == 0) return true;
                bool ok = send_ev("content_block_stop", ojson{{"type", "content_block_stop"}, {"index", blk_idx}});
                cur_type = 0;
                return ok;
            };

            auto open_block = [&](int btype) -> bool {
                if (cur_type == btype) return true;
                if (!close_block()) return false;
                ++blk_idx;
                cur_type = btype;
                ojson blk = (btype == 1)
                    ? ojson{{"type", "thinking"}, {"thinking", ""}}
                    : ojson{{"type", "text"}, {"text", ""}};
                return send_ev("content_block_start", ojson{
                    {"type", "content_block_start"},
                    {"index", blk_idx},
                    {"content_block", std::move(blk)},
                });
            };

            auto emit_text = [&](std::string_view txt) -> bool {
                if (txt.empty()) return true;
                std::string emit, m;
                if (stop_filter.push(txt, emit, m)) {
                    hit_stop_seq = true;
                    matched_stop = std::move(m);
                    if (!emit.empty()) {
                        self.metrics_.monitor_append_delta(mon_id, emit, "");
                        if (!open_block(2)) return false;
                        if (!send_ev("content_block_delta", ojson{
                                {"type", "content_block_delta"},
                                {"index", blk_idx},
                                {"delta", ojson{{"type", "text_delta"}, {"text", emit}}},
                            })) return false;
                    }
                    gen_stream->cancel();
                    return false;
                }
                if (!emit.empty()) {
                    self.metrics_.monitor_append_delta(mon_id, emit, "");
                    if (!open_block(2)) return false;
                    if (!send_ev("content_block_delta", ojson{
                            {"type", "content_block_delta"},
                            {"index", blk_idx},
                            {"delta", ojson{{"type", "text_delta"}, {"text", emit}}},
                        })) return false;
                }
                return true;
            };

            while (!client_dead && !hit_stop_seq) {
                int32_t tid = -1;
                auto r = gen_stream->pop(tid, end_stats, 4000);
                if (r == GenStream::PopResult::TIMEOUT) {
                    if (!send_ev("ping", ojson{{"type", "ping"}})) break;
                    continue;
                }
                if (r == GenStream::PopResult::END) break;

                tracker->on_token();
                ++streamed_toks;
                if (tid == TOK_THINK_O) {
                    in_think = true;
                    self.metrics_.set_live_phase("thinking");
                    continue;
                }
                if (tid == TOK_THINK_C) {
                    std::string s = utf8.flush();
                    if (!s.empty()) {
                        self.metrics_.monitor_append_delta(mon_id, "", s);
                        if (!open_block(1)) break;
                        if (!send_ev("content_block_delta", ojson{
                                {"type", "content_block_delta"},
                                {"index", blk_idx},
                                {"delta", ojson{{"type", "thinking_delta"}, {"thinking", s}}},
                            })) break;
                    }
                    if (!close_block()) break;
                    in_think = false;
                    self.metrics_.set_live_phase("answering");
                    continue;
                }
                if (tid == TOK_TOOL_CALL_O) {
                    std::string s = utf8.flush();
                    if (!s.empty()) {
                        if (in_think) {
                            self.metrics_.monitor_append_delta(mon_id, "", s);
                            if (!open_block(1)) break;
                            if (!send_ev("content_block_delta", ojson{
                                    {"type", "content_block_delta"},
                                    {"index", blk_idx},
                                    {"delta", ojson{{"type", "thinking_delta"}, {"thinking", s}}},
                                })) break;
                        } else {
                            if (!emit_text(s)) break;
                        }
                    }
                    std::string rem = stop_filter.flush();
                    if (!rem.empty()) {
                        self.metrics_.monitor_append_delta(mon_id, rem, "");
                        if (!open_block(2)) break;
                        if (!send_ev("content_block_delta", ojson{
                                {"type", "content_block_delta"},
                                {"index", blk_idx},
                                {"delta", ojson{{"type", "text_delta"}, {"text", rem}}},
                            })) break;
                    }
                    if (!close_block()) break;
                    in_think = false;
                    in_tool = true;
                    tool_ids.clear();
                    tool_ids.push_back(TOK_TOOL_CALL_O);
                    self.metrics_.set_live_phase("writing a tool call");
                    continue;
                }
                if (in_tool) {
                    tool_ids.push_back(tid);
                    if (tid == TOK_TOOL_CALL_C) {
                        in_tool = false;
                        auto parsed = safe_parse_assistant_output(tool_ids, self.tok_);
                        if (!parsed.tool_calls.empty()) {
                            for (const auto& tc : parsed.tool_calls) {
                                had_tool = true;
                                ++blk_idx;
                                std::string tuid = "toolu_" + random_hex(12);
                                std::string arg_s = json_dump_safe(tc.arguments);
                                self.metrics_.monitor_record_tool_call(mon_id, tuid, tc.name, arg_s);
                                self.metrics_.set_live_phase("writing a tool call: " + tc.name);
                                if (!send_ev("content_block_start", ojson{
                                        {"type", "content_block_start"},
                                        {"index", blk_idx},
                                        {"content_block", ojson{
                                            {"type", "tool_use"},
                                            {"id", std::move(tuid)},
                                            {"name", tc.name},
                                            {"input", ojson::object()},
                                        }},
                                    })) break;
                                if (!send_ev("content_block_delta", ojson{
                                        {"type", "content_block_delta"},
                                        {"index", blk_idx},
                                        {"delta", ojson{{"type", "input_json_delta"}, {"partial_json", std::move(arg_s)}}},
                                    })) break;
                                if (!send_ev("content_block_stop", ojson{{"type", "content_block_stop"}, {"index", blk_idx}})) break;
                            }
                        } else {
                            std::string raw = self.tok_.decode(tool_ids);
                            if (!emit_text(raw)) break;
                        }
                        tool_ids.clear();
                    }
                    continue;
                }

                self.metrics_.set_live_phase(in_think ? "thinking" : "answering");
                std::string piece = utf8.feed(self.tok_.decode_token_bytes(tid));
                if (!piece.empty()) {
                    if (in_think) {
                        self.metrics_.monitor_append_delta(mon_id, "", piece);
                        if (!open_block(1)) break;
                        if (!send_ev("content_block_delta", ojson{
                                {"type", "content_block_delta"},
                                {"index", blk_idx},
                                {"delta", ojson{{"type", "thinking_delta"}, {"thinking", piece}}},
                            })) break;
                    } else {
                        if (!emit_text(piece)) break;
                    }
                }
            }

            if (hit_stop_seq) {
                GenEndStats drained;
                if (gen_stream->wait_finish(drained, 2000)) {
                    end_stats = std::move(drained);
                }
                if (end_stats.prompt_tokens <= 0) end_stats.prompt_tokens = prompt_len;
                if (end_stats.completion_tokens <= 0) end_stats.completion_tokens = streamed_toks;
                if (end_stats.cached_tokens <= 0) {
                    auto lp = gen_stream->live_prefill();
                    if (lp.ready) {
                        end_stats.cached_tokens = lp.cached_tokens;
                        if (end_stats.prefill_ms <= 0.0) end_stats.prefill_ms = lp.prefill_ms;
                    }
                }
            }

            self.metrics_.set_live_phase("");
            tracker->on_engine_finish();

            if (client_dead) {
                finalized->store(true, std::memory_order_release);
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
                self.metrics_.log("srv", "info",
                                  "path=/v1/messages stream=1 prompt=" + std::to_string(prompt_len) + " CANCELLED");
                return false;
            }

            if (!hit_stop_seq) {
                if (in_tool && !tool_ids.empty()) {
                    emit_text(self.tok_.decode(tool_ids));
                }
                std::string tail = utf8.flush();
                if (!tail.empty()) {
                    if (in_think) {
                        self.metrics_.monitor_append_delta(mon_id, "", tail);
                        if (open_block(1)) {
                            send_ev("content_block_delta", ojson{
                                {"type", "content_block_delta"},
                                {"index", blk_idx},
                                {"delta", ojson{{"type", "thinking_delta"}, {"thinking", tail}}},
                            });
                        }
                    } else {
                        emit_text(tail);
                    }
                }
                std::string rem = stop_filter.flush();
                if (!rem.empty()) {
                    self.metrics_.monitor_append_delta(mon_id, rem, "");
                    if (open_block(2)) {
                        send_ev("content_block_delta", ojson{
                            {"type", "content_block_delta"},
                            {"index", blk_idx},
                            {"delta", ojson{{"type", "text_delta"}, {"text", rem}}},
                        });
                    }
                }
            }
            close_block();

            std::string stop_reason = had_tool
                ? "tool_use"
                : (hit_stop_seq ? "stop_sequence"
                                : (end_stats.finish_reason == "stop" ? "end_turn" : "max_tokens"));
            const int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
            const int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : streamed_toks;
            const int32_t cached_toks = end_stats.cached_tokens;
            ojson usage = ojson{
                {"input_tokens", std::max(0, p_toks - cached_toks)},
                {"cache_read_input_tokens", cached_toks},
                {"cache_creation_input_tokens", 0},
                {"output_tokens", c_toks},
            };
            ojson timings = build_timings_json(end_stats);

            send_ev("message_delta", ojson{
                {"type", "message_delta"},
                {"delta", ojson{
                    {"stop_reason", stop_reason},
                    {"stop_sequence", hit_stop_seq ? ojson(matched_stop) : ojson(nullptr)},
                }},
                {"usage", usage},
            });
            send_ev("message_stop", ojson{{"type", "message_stop"}});
            sink.done();

            finalized->store(true, std::memory_order_release);
            self.metrics_.monitor_finish(mon_id, 200, usage, timings);
            tracker->record_complete(end_stats, prompt_len, stop_reason, mon_id);
            self.metrics_.log("srv", "info",
                              format_req_log("/v1/messages", true, end_stats, prompt_len, n_imgs, stop_reason, tracker->elapsed_sec()));
            return true;
        },
        [&self, gen_stream, tracker, mon_id, finalized](bool) {
            if (!finalized->exchange(true, std::memory_order_acq_rel)) {
                gen_stream->cancel();
                self.metrics_.set_live_phase("");
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
            }
        });
}

// ============================================================================
// 4. OpenAI Responses API: POST /v1/responses
// ============================================================================
void PicoHttpServer::Impl::handle_openai_responses(PicoHttpServer& self, const httplib::Request& req,
                                                   httplib::Response& res) {
    if (!check_auth(self, req, res, false)) return;
    PrepGuard prep_guard(self.runner_);

    ojson body;
    try {
        body = pico_sec::parse_json_safe(req.body);
        std::string().swap(const_cast<std::string&>(req.body));
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
        std::string().swap(const_cast<std::string&>(req.body));
        self.metrics_.record_non_inference_error("/v1/responses", "invalid_json");
        send_openai_error(res, 400, std::string("Invalid JSON: ") + e.what());
        return;
    }

    const bool stream = opt_bool(body, "stream", false);
    const std::string model_name = opt_str(body, "model", self.cfg_.alias);
    const std::string mon_id = self.metrics_.monitor_begin("/v1/responses", model_name, body, stream);
    auto tracker = std::make_shared<RequestTracker>(self.metrics_, "/v1/responses", "openai", stream);

    RenderedPrompt rp;
    try {
        auto [messages, tools] = responses_input_to_openai_messages(body);
        if (body.contains("tool_choice")) {
            std::tie(messages, tools) = apply_tool_choice(messages, tools, body["tool_choice"]);
        }
        ojson fmt;
        if (body.contains("text") && body["text"].is_object() && body["text"].contains("format")) {
            fmt = body["text"]["format"];
        } else if (body.contains("response_format")) {
            fmt = body["response_format"];
        }
        if (fmt.is_object()) {
            messages = apply_response_format(messages, fmt);
        }
        rp = render_chat_prompt(self, messages, tools, body);
        if (!rp.images.empty()) {
            tracker->record_vision_preprocess(static_cast<int32_t>(rp.images.size()),
                                              rp.total_image_tokens, rp.vision_prep_sec);
        }
        validate_prompt_len(self, rp.prompt_ids);
    } catch (const std::length_error& e) {
        tracker->record_error("context_length_exceeded");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what(), "invalid_request_error", "context_length_exceeded");
        return;
    } catch (const VisionOverloadedError& e) {
        tracker->record_error("rate_limit_error");
        self.metrics_.monitor_finish(mon_id, 429, {}, {}, e.what());
        res.set_header("Retry-After", "5");
        send_openai_error(res, 429, e.what(), "rate_limit_error", "vision_busy");
        return;
    } catch (const VisionInputError& e) {
        tracker->record_error("invalid_image");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what(), "invalid_request_error", "invalid_image");
        return;
    } catch (const std::exception& e) {
        tracker->record_error("server_error");
        self.metrics_.monitor_finish(mon_id, 400, {}, {}, e.what());
        send_openai_error(res, 400, e.what());
        return;
    }

    const size_t n_imgs = rp.images.size();
    const int32_t prompt_len = static_cast<int32_t>(rp.prompt_ids.size());
    const bool starts_in_think = (!rp.prompt_ids.empty() && rp.prompt_ids.back() == TOK_THINK_O);

    GenRequest gr = build_gen_request(self, body, "openai", "/v1/responses",
                                      std::move(rp.prompt_ids), std::move(rp.images),
                                      4096, "max_output_tokens", "max_tokens");
    body = ojson();
    const std::string resp_id = "resp_" + random_hex(16);
    const int64_t created_at = static_cast<int64_t>(std::time(nullptr));
    auto gen_stream = std::make_shared<GenStream>();
    tracker->on_engine_start();
    self.runner_.submit(std::move(gr), gen_stream);
    prep_guard.release();

    if (!stream) {
        std::vector<int32_t> gen_ids;
        GenEndStats end_stats;
        while (true) {
            int32_t tok = -1;
            auto r = gen_stream->pop(tok, end_stats, 1000);
            if (r == GenStream::PopResult::TIMEOUT) continue;
            if (r == GenStream::PopResult::TOKEN) {
                tracker->on_token();
                gen_ids.push_back(tok);
            } else {
                break;
            }
        }
        tracker->on_engine_finish();

        if (!end_stats.error_msg.empty()) {
            tracker->record_error("engine_error");
            self.metrics_.monitor_finish(mon_id, 500, {}, {}, end_stats.error_msg);
            send_openai_error(res, 500, end_stats.error_msg, "server_error");
            return;
        }

        std::vector<int32_t> parse_ids;
        if (starts_in_think) {
            parse_ids.reserve(gen_ids.size() + 1);
            parse_ids.push_back(TOK_THINK_O);
            parse_ids.insert(parse_ids.end(), gen_ids.begin(), gen_ids.end());
        } else {
            parse_ids = gen_ids;
        }
        auto parsed = safe_parse_assistant_output(parse_ids, self.tok_);

        ojson output_items = ojson::array();
        int32_t reasoning_toks = 0;
        if (parsed.reasoning_content.has_value() && !parsed.reasoning_content->empty()) {
            reasoning_toks = static_cast<int32_t>(self.tok_.tokenize_segment(*parsed.reasoning_content, false).size());
            output_items.push_back(ojson{
                {"id", "rs_" + random_hex(12)},
                {"type", "reasoning"},
                {"status", "completed"},
                {"summary", ojson::array({ojson{{"type", "summary_text"}, {"text", *parsed.reasoning_content}}})},
            });
        }
        std::string out_text = parsed.content.value_or("");
        self.metrics_.monitor_append_delta(mon_id, out_text, parsed.reasoning_content.value_or(""));
        if (!out_text.empty() || parsed.tool_calls.empty()) {
            output_items.push_back(ojson{
                {"id", "msg_" + random_hex(12)},
                {"type", "message"},
                {"status", "completed"},
                {"role", "assistant"},
                {"content", ojson::array({ojson{{"type", "output_text"}, {"text", out_text}, {"annotations", ojson::array()}}})},
            });
        }
        for (const auto& tc : parsed.tool_calls) {
            std::string call_id = "call_" + random_hex(8);
            std::string arg_s = json_dump_safe(tc.arguments);
            self.metrics_.monitor_record_tool_call(mon_id, call_id, tc.name, arg_s);
            output_items.push_back(ojson{
                {"id", "fc_" + random_hex(12)},
                {"type", "function_call"},
                {"status", "completed"},
                {"call_id", std::move(call_id)},
                {"name", tc.name},
                {"arguments", std::move(arg_s)},
            });
        }

        const std::string status = (end_stats.finish_reason == "length") ? "incomplete" : "completed";
        const int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
        const int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : static_cast<int32_t>(gen_ids.size());
        ojson usage = ojson{
            {"input_tokens", p_toks},
            {"input_tokens_details", ojson{{"cached_tokens", end_stats.cached_tokens}}},
            {"output_tokens", c_toks},
            {"output_tokens_details", ojson{{"reasoning_tokens", reasoning_toks}}},
            {"total_tokens", p_toks + c_toks},
        };
        ojson timings = build_timings_json(end_stats);
        ojson resp = ojson{
            {"id", resp_id},
            {"object", "response"},
            {"created_at", created_at},
            {"status", status},
            {"model", model_name},
            {"output", std::move(output_items)},
            {"output_text", out_text},
            {"usage", usage},
        };
        if (status == "incomplete") resp["incomplete_details"] = ojson{{"reason", "max_output_tokens"}};

        std::string eff_fin = (!parsed.tool_calls.empty() && end_stats.finish_reason == "stop")
                                  ? "tool_calls" : end_stats.finish_reason;
        self.metrics_.monitor_set_json_response(mon_id, 200, resp);
        self.metrics_.monitor_finish(mon_id, 200, usage, timings);
        tracker->record_complete(end_stats, prompt_len, eff_fin, mon_id);
        self.metrics_.log("srv", "info",
                          format_req_log("/v1/responses", false, end_stats, prompt_len, n_imgs, status, tracker->elapsed_sec()));
        res.set_header("x-reasoning-included", "1");
        send_json(res, 200, resp);
        return;
    }

    // ---- Streaming OpenAI Responses SSE ----
    add_cors_headers(res);
    res.set_header("x-reasoning-included", "1");
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    auto finalized = std::make_shared<std::atomic<bool>>(false);
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [&self, gen_stream, tracker, mon_id, resp_id, created_at, model_name, prompt_len, n_imgs,
         starts_in_think, finalized](size_t, httplib::DataSink& sink) -> bool {
            bool client_dead = false;
            int seq = 0;
            int32_t streamed_toks = 0;

            auto send_ev = [&](const char* ev_type, ojson data) -> bool {
                data["type"] = ev_type;
                data["sequence_number"] = seq++;
                std::string wire = std::string("event: ") + ev_type + "\ndata: " + json_dump_safe(data) + "\n\n";
                if (!sse_write(sink, wire)) {
                    client_dead = true;
                    gen_stream->cancel();
                    return false;
                }
                return true;
            };

            ojson base_resp = ojson{
                {"id", resp_id},
                {"object", "response"},
                {"created_at", created_at},
                {"status", "in_progress"},
                {"model", model_name},
                {"output", ojson::array()},
            };
            if (!send_ev("response.created", ojson{{"response", base_resp}}) ||
                !send_ev("response.in_progress", ojson{{"response", base_resp}})) {
                finalized->store(true, std::memory_order_release);
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
                return false;
            }

            ojson output_items = ojson::array();
            int out_idx = -1;
            int cur_kind = 0;  // 0=none, 1=reasoning, 2=message
            std::string cur_item_id;
            std::string cur_acc;
            std::string all_text;
            bool in_think = starts_in_think;
            bool in_tool = false;
            bool had_fc = false;
            int32_t reasoning_toks = 0;
            std::vector<int32_t> tool_ids;
            IncrementalUTF8Decoder utf8;
            GenEndStats end_stats;

            auto close_cur = [&]() -> bool {
                if (cur_kind == 0) return true;
                bool ok = true;
                if (cur_kind == 1) {
                    ok = send_ev("response.reasoning_summary_text.done", ojson{
                        {"item_id", cur_item_id}, {"output_index", out_idx}, {"summary_index", 0}, {"text", cur_acc},
                    });
                    ojson done_item = ojson{
                        {"id", cur_item_id}, {"type", "reasoning"}, {"status", "completed"},
                        {"summary", ojson::array({ojson{{"type", "summary_text"}, {"text", cur_acc}}})},
                    };
                    output_items.push_back(done_item);
                    if (ok) ok = send_ev("response.output_item.done", ojson{{"output_index", out_idx}, {"item", std::move(done_item)}});
                } else if (cur_kind == 2) {
                    all_text.append(cur_acc);
                    ok = send_ev("response.output_text.done", ojson{
                        {"item_id", cur_item_id}, {"output_index", out_idx}, {"content_index", 0}, {"text", cur_acc},
                    });
                    ojson done_part = ojson{{"type", "output_text"}, {"text", cur_acc}, {"annotations", ojson::array()}};
                    if (ok) ok = send_ev("response.content_part.done", ojson{
                        {"item_id", cur_item_id}, {"output_index", out_idx}, {"content_index", 0}, {"part", done_part},
                    });
                    ojson done_item = ojson{
                        {"id", cur_item_id}, {"type", "message"}, {"status", "completed"},
                        {"role", "assistant"}, {"content", ojson::array({std::move(done_part)})},
                    };
                    output_items.push_back(done_item);
                    if (ok) ok = send_ev("response.output_item.done", ojson{{"output_index", out_idx}, {"item", std::move(done_item)}});
                }
                cur_kind = 0;
                cur_item_id.clear();
                cur_acc.clear();
                return ok;
            };

            auto ensure_item = [&](int kind) -> bool {
                if (cur_kind == kind) return true;
                if (!close_cur()) return false;
                ++out_idx;
                cur_kind = kind;
                cur_acc.clear();
                if (kind == 1) {
                    cur_item_id = "rs_" + random_hex(12);
                    return send_ev("response.output_item.added", ojson{
                        {"output_index", out_idx},
                        {"item", ojson{{"id", cur_item_id}, {"type", "reasoning"}, {"status", "in_progress"}, {"summary", ojson::array()}}},
                    });
                }
                cur_item_id = "msg_" + random_hex(12);
                if (!send_ev("response.output_item.added", ojson{
                        {"output_index", out_idx},
                        {"item", ojson{{"id", cur_item_id}, {"type", "message"}, {"status", "in_progress"}, {"role", "assistant"}, {"content", ojson::array()}}},
                    })) return false;
                return send_ev("response.content_part.added", ojson{
                    {"item_id", cur_item_id}, {"output_index", out_idx}, {"content_index", 0},
                    {"part", ojson{{"type", "output_text"}, {"text", ""}, {"annotations", ojson::array()}}},
                });
            };

            auto emit_piece = [&](std::string_view piece, bool is_think) -> bool {
                if (piece.empty()) return true;
                if (!ensure_item(is_think ? 1 : 2)) return false;
                cur_acc.append(piece.data(), piece.size());
                if (is_think) {
                    self.metrics_.monitor_append_delta(mon_id, "", piece);
                    return send_ev("response.reasoning_summary_text.delta", ojson{
                        {"item_id", cur_item_id}, {"output_index", out_idx}, {"summary_index", 0}, {"delta", std::string(piece)},
                    });
                }
                self.metrics_.monitor_append_delta(mon_id, piece, "");
                return send_ev("response.output_text.delta", ojson{
                    {"item_id", cur_item_id}, {"output_index", out_idx}, {"content_index", 0}, {"delta", std::string(piece)},
                });
            };

            while (!client_dead) {
                int32_t tid = -1;
                auto r = gen_stream->pop(tid, end_stats, 4000);
                if (r == GenStream::PopResult::TIMEOUT) {
                    if (!sse_write(sink, ": keepalive\n\n")) { client_dead = true; gen_stream->cancel(); break; }
                    continue;
                }
                if (r == GenStream::PopResult::END) break;

                tracker->on_token();
                ++streamed_toks;
                if (tid == TOK_THINK_O) { in_think = true; self.metrics_.set_live_phase("thinking"); continue; }
                if (tid == TOK_THINK_C) {
                    if (!emit_piece(utf8.flush(), true)) break;
                    if (!close_cur()) break;
                    in_think = false;
                    self.metrics_.set_live_phase("answering");
                    continue;
                }
                if (tid == TOK_TOOL_CALL_O) {
                    if (!emit_piece(utf8.flush(), in_think)) break;
                    if (!close_cur()) break;
                    in_think = false;
                    in_tool = true;
                    tool_ids.clear();
                    tool_ids.push_back(TOK_TOOL_CALL_O);
                    self.metrics_.set_live_phase("writing a tool call");
                    continue;
                }
                if (in_tool) {
                    tool_ids.push_back(tid);
                    if (tid == TOK_TOOL_CALL_C) {
                        in_tool = false;
                        auto parsed = safe_parse_assistant_output(tool_ids, self.tok_);
                        if (!parsed.tool_calls.empty()) {
                            for (const auto& tc : parsed.tool_calls) {
                                had_fc = true;
                                ++out_idx;
                                std::string fc_id = "fc_" + random_hex(12);
                                std::string call_id = "call_" + random_hex(8);
                                std::string arg_s = json_dump_safe(tc.arguments);
                                self.metrics_.monitor_record_tool_call(mon_id, call_id, tc.name, arg_s);
                                self.metrics_.set_live_phase("writing a tool call: " + tc.name);
                                if (!send_ev("response.output_item.added", ojson{
                                        {"output_index", out_idx},
                                        {"item", ojson{{"id", fc_id}, {"type", "function_call"}, {"status", "in_progress"},
                                                       {"call_id", call_id}, {"name", tc.name}, {"arguments", ""}}},
                                    })) break;
                                if (!send_ev("response.function_call_arguments.delta", ojson{
                                        {"item_id", fc_id}, {"output_index", out_idx}, {"delta", arg_s},
                                    })) break;
                                if (!send_ev("response.function_call_arguments.done", ojson{
                                        {"item_id", fc_id}, {"output_index", out_idx}, {"arguments", arg_s},
                                    })) break;
                                ojson done_fc = ojson{
                                    {"id", fc_id}, {"type", "function_call"}, {"status", "completed"},
                                    {"call_id", std::move(call_id)}, {"name", tc.name}, {"arguments", std::move(arg_s)},
                                };
                                output_items.push_back(done_fc);
                                if (!send_ev("response.output_item.done", ojson{{"output_index", out_idx}, {"item", std::move(done_fc)}})) break;
                            }
                        } else {
                            if (!emit_piece(self.tok_.decode(tool_ids), false)) break;
                        }
                        tool_ids.clear();
                    }
                    continue;
                }

                if (in_think) { ++reasoning_toks; self.metrics_.set_live_phase("thinking"); }
                else { self.metrics_.set_live_phase("answering"); }
                std::string piece = utf8.feed(self.tok_.decode_token_bytes(tid));
                if (!emit_piece(piece, in_think)) break;
            }

            self.metrics_.set_live_phase("");
            tracker->on_engine_finish();

            if (client_dead) {
                finalized->store(true, std::memory_order_release);
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
                return false;
            }

            if (in_tool && !tool_ids.empty()) emit_piece(self.tok_.decode(tool_ids), false);
            emit_piece(utf8.flush(), in_think);
            close_cur();

            const std::string status = (end_stats.finish_reason == "length") ? "incomplete" : "completed";
            const int32_t p_toks = end_stats.prompt_tokens > 0 ? end_stats.prompt_tokens : prompt_len;
            const int32_t c_toks = end_stats.completion_tokens > 0 ? end_stats.completion_tokens : streamed_toks;
            ojson usage = ojson{
                {"input_tokens", p_toks},
                {"input_tokens_details", ojson{{"cached_tokens", end_stats.cached_tokens}}},
                {"output_tokens", c_toks},
                {"output_tokens_details", ojson{{"reasoning_tokens", reasoning_toks}}},
                {"total_tokens", p_toks + c_toks},
            };
            ojson timings = build_timings_json(end_stats);
            ojson final_resp = ojson{
                {"id", resp_id},
                {"object", "response"},
                {"created_at", created_at},
                {"status", status},
                {"model", model_name},
                {"output", std::move(output_items)},
                {"output_text", all_text},
                {"usage", usage},
            };
            if (status == "incomplete") final_resp["incomplete_details"] = ojson{{"reason", "max_output_tokens"}};
            send_ev(status == "incomplete" ? "response.incomplete" : "response.completed",
                    ojson{{"response", std::move(final_resp)}});
            sink.done();

            std::string eff_fin = (had_fc && end_stats.finish_reason == "stop") ? "tool_calls" : end_stats.finish_reason;
            finalized->store(true, std::memory_order_release);
            self.metrics_.monitor_finish(mon_id, 200, usage, timings);
            tracker->record_complete(end_stats, prompt_len, eff_fin, mon_id);
            self.metrics_.log("srv", "info",
                              format_req_log("/v1/responses", true, end_stats, prompt_len, n_imgs, status, tracker->elapsed_sec()));
            return true;
        },
        [&self, gen_stream, tracker, mon_id, finalized](bool) {
            if (!finalized->exchange(true, std::memory_order_acq_rel)) {
                gen_stream->cancel();
                self.metrics_.set_live_phase("");
                tracker->record_cancelled();
                self.metrics_.monitor_finish(mon_id, 499, {}, {}, "client_disconnected");
            }
        });
}

// ============================================================================
// 5. Server-Side True-Concurrency Benchmark Runner: POST /api/bench (SSE)
//    Runs in-process directly against EngineRunner::submit() over 1 HTTP SSE
//    stream, bypassing browser HTTP/1.1 per-origin connection caps and cleanly
//    pre-warming KV slots before concurrent decode sweeps when start_ctx > 0.
// ============================================================================
namespace {

constexpr const char* kBenchCodeTail =
    "Output only Python source. No comments, no docstrings, no markdown fences. "
    "Then add tests and the helpers this needs. Keep writing code.";

struct BenchCodeTask {
    const char* name;
    const char* spec;
};

constexpr BenchCodeTask kBenchCodeTasks[16] = {
    {"binary_search", "def binary_search(nums, target) -> int: index of target in a sorted list, or -1."},
    {"merge_sort", "def merge_sort(nums) -> list: stable sort of a list of ints, returning a new list."},
    {"lru_cache", "class LRUCache: get(key) and put(key, value) with a fixed capacity, evicting least recently used."},
    {"token_bucket", "class TokenBucket: allow(n) consumes n tokens refilled at a fixed rate, else returns False."},
    {"ring_buffer", "class RingBuffer: push and pop over a fixed-capacity array, raising on overflow and underflow."},
    {"dijkstra", "def dijkstra(graph, src) -> dict: shortest path weights from src on a non-negative weighted graph."},
    {"edit_distance", "def edit_distance(a, b) -> int: Levenshtein distance between two strings."},
    {"semver_cmp", "def semver_cmp(a, b) -> int: compare dotted numeric versions, negative if a < b."},
    {"url_parse", "def url_parse(url) -> dict: scheme, host, port, path, and query pairs. No extra libraries."},
    {"json_pointer", "def json_pointer(doc, pointer) -> object: follow an RFC 6901 pointer, or None if missing."},
    {"glob_match", "def glob_match(pattern, text) -> bool: * and ? wildcards, no character classes."},
    {"csv_parse", "def csv_parse(text) -> list: rows of fields, honoring double-quoted commas and escaped quotes."},
    {"rle", "def rle_encode(s) -> str and rle_decode(s) -> str: run-length encoding of single-byte runs."},
    {"top_k", "def top_k(nums, k) -> list: the k largest ints, unordered, using a bounded heap."},
    {"interval_merge", "def merge_intervals(spans) -> list: merge overlapping [start, end] pairs."},
    {"topo_sort", "def topo_sort(nodes, edges) -> list: a valid order, or None if the graph has a cycle."},
};

constexpr const char* kBenchStructuredPrompt =
    "Count from 1 to 200. Output only the numbers, separated by spaces. No other text.";
constexpr const char* kBenchProsePrompt =
    "Write a detailed step-by-step explanation of how a hash map works, "
    "including collision handling, resizing, and time complexity. Be thorough.";
constexpr const char* kBenchJsonPrompt =
    "Emit only a JSON array of fake GPU metrics rows. Each object needs host, gpuIndex, utilPct, tempC, memUsedMb. "
    "Invent many rows. No markdown. Keep expanding the array.";
constexpr const char* kBenchFillerUnit =
    "Unified memory bandwidth and sparse attention indexing determine long-context throughput on modern Blackwell GPUs. "
    "Each chunk updates recurrent state and selects top-k sparse blocks deterministically without losing precision. ";

std::string bench_fmt_size(int32_t n) {
    if (n <= 0) return "0";
    if (n >= 1048576) {
        double m = static_cast<double>(n) / 1048576.0;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f", m);
        std::string s(buf);
        if (s.size() >= 2 && s.substr(s.size() - 2) == ".0") s.resize(s.size() - 2);
        return s + "M";
    }
    if (n >= 1024) return std::to_string((n + 512) / 1024) + "K";
    return std::to_string(n);
}

std::string bench_decode_prompt(const std::string& type, int stream_idx, const std::string& tag) {
    if (type == "code") {
        const auto& task = kBenchCodeTasks[static_cast<size_t>(stream_idx % 16)];
        return std::string(task.name) + "\n" + task.spec + "\n" + kBenchCodeTail;
    }
    const char* base = (type == "structured") ? kBenchStructuredPrompt
                     : (type == "prose")      ? kBenchProsePrompt
                                              : kBenchJsonPrompt;
    if (stream_idx == 0) return std::string(base);
    return "[stream-" + tag + "-" + std::to_string(stream_idx + 1) + "]\n" + base;
}

struct BenchLease {
    std::atomic<bool>& flag;
    std::atomic<bool> released{false};
    explicit BenchLease(std::atomic<bool>& f) : flag(f) {}
    void release() {
        if (!released.exchange(true, std::memory_order_acq_rel)) {
            flag.store(false, std::memory_order_release);
        }
    }
    ~BenchLease() { release(); }
};

bool bench_sse_event(httplib::DataSink& sink, const char* ev_name, const ojson& payload) {
    std::string wire;
    wire.reserve(256);
    wire += "event: ";
    wire += ev_name;
    wire += "\ndata: ";
    wire += json_dump_safe(payload);
    wire += "\n\n";
    return sse_write(sink, wire);
}

}  // namespace

void PicoHttpServer::Impl::handle_api_bench(PicoHttpServer& self, const httplib::Request& req,
                                            httplib::Response& res) {
    if (!pico_sec::check_control_post(key_mgr_, req, res, self.cfg_.cors_allow_origin)) return;

    ojson body;
    try {
        body = req.body.empty() ? ojson::object() : pico_sec::parse_json_safe(req.body);
        std::string().swap(const_cast<std::string&>(req.body));
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
        std::string().swap(const_cast<std::string&>(req.body));
        pico_sec::send_sec_error(res, 400, std::string("Invalid JSON: ") + e.what(),
                                 self.cfg_.cors_allow_origin);
        return;
    }

    const std::string mode = opt_str(body, "mode", "decode");
    if (mode != "decode" && mode != "prefill" && mode != "pi") {
        pico_sec::send_sec_error(res, 400, "mode must be 'decode', 'prefill', or 'pi'",
                                 self.cfg_.cors_allow_origin);
        return;
    }

    const auto info = self.runner_.info();
    const int32_t max_ctx = info.max_context;
    const int32_t max_slots = std::max<int32_t>(1, info.max_slots);

    struct PiSessionInput {
        std::string user_prompt;
        ojson messages;  // optional explicit messages array
    };
    struct BenchSpec {
        std::string mode;
        std::vector<int32_t> concurrency;
        std::string prompt_type = "code";
        int32_t max_tokens = 256;
        float temperature = 0.0f;
        float presence_penalty = 0.0f;
        bool thinking = false;
        std::string thinking_level = "off";  // "off" | "low" | "high" | "xhigh"
        int32_t start_ctx = 0;
        bool flush_cache = true;
        std::vector<int32_t> sizes;
        // Pi Agent real multi-session burst fields
        std::string pi_system_prompt;
        std::string pi_reasoning_effort = "low";
        bool pi_no_tools = true;
        bool pi_warmup = false;
        std::vector<PiSessionInput> pi_sessions;
    } spec;
    spec.mode = mode;

    if (mode == "decode") {
        if (body.contains("concurrency") && body["concurrency"].is_array()) {
            for (const auto& x : body["concurrency"]) {
                if (x.is_number()) {
                    int32_t c = std::clamp<int32_t>(static_cast<int32_t>(x.get<int64_t>()), 1, 16);
                    spec.concurrency.push_back(c);
                }
            }
        }
        std::sort(spec.concurrency.begin(), spec.concurrency.end());
        spec.concurrency.erase(std::unique(spec.concurrency.begin(), spec.concurrency.end()), spec.concurrency.end());
        if (spec.concurrency.empty()) {
            pico_sec::send_sec_error(res, 400, "concurrency array must contain at least one level (1..16)",
                                     self.cfg_.cors_allow_origin);
            return;
        }
        spec.prompt_type = opt_str(body, "prompt_type", "code");
        if (spec.prompt_type != "code" && spec.prompt_type != "structured" &&
            spec.prompt_type != "prose" && spec.prompt_type != "json") {
            spec.prompt_type = "code";
        }
        spec.max_tokens = std::clamp<int32_t>(opt_int(body, "max_tokens", 256), 32, 4096);
        spec.temperature = std::clamp(opt_float(body, "temperature", 0.0f), 0.0f, 2.0f);
        const float def_pres = (spec.temperature > 0.0f) ? static_cast<float>(default_presence_penalty()) : 0.0f;
        spec.presence_penalty = opt_float(body, "presence_penalty", def_pres);
        spec.thinking_level = opt_str(body, "thinking_level", "");
        for (char& ch : spec.thinking_level) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (spec.thinking_level == "off" || spec.thinking_level == "low" ||
            spec.thinking_level == "high" || spec.thinking_level == "xhigh") {
            spec.thinking = (spec.thinking_level != "off");
        } else {
            spec.thinking = opt_bool(body, "thinking", false);
            spec.thinking_level = spec.thinking ? "high" : "off";
        }
        int32_t raw_ctx = opt_int(body, "start_ctx", 0);
        spec.start_ctx = (raw_ctx > 0) ? std::clamp<int32_t>(raw_ctx, 256, std::max<int32_t>(256, max_ctx - 1024)) : 0;
        spec.flush_cache = opt_bool(body, "flush_cache", true);
    } else if (mode == "prefill") {
        if (body.contains("sizes") && body["sizes"].is_array()) {
            for (const auto& x : body["sizes"]) {
                if (x.is_number()) {
                    int32_t sz = static_cast<int32_t>(x.get<int64_t>());
                    if (sz >= 256 && sz <= max_ctx) spec.sizes.push_back(sz);
                }
            }
        }
        std::sort(spec.sizes.begin(), spec.sizes.end());
        spec.sizes.erase(std::unique(spec.sizes.begin(), spec.sizes.end()), spec.sizes.end());
        if (spec.sizes.empty()) {
            pico_sec::send_sec_error(res, 400, "sizes array must contain at least one valid context size",
                                     self.cfg_.cors_allow_origin);
            return;
        }
    } else {
        // mode == "pi": server-side true-concurrent Pi Agent multi-session burst over 1 SSE stream
        spec.pi_system_prompt = opt_str(body, "system_prompt", "");
        spec.pi_reasoning_effort = opt_str(body, "reasoning_effort", "low");
        if (spec.pi_reasoning_effort != "off" && spec.pi_reasoning_effort != "low" &&
            spec.pi_reasoning_effort != "medium" && spec.pi_reasoning_effort != "high" &&
            spec.pi_reasoning_effort != "xhigh") {
            spec.pi_reasoning_effort = "low";
        }
        spec.max_tokens = std::clamp<int32_t>(opt_int(body, "max_tokens", 16384), 1, 32768);
        spec.temperature = std::clamp(opt_float(body, "temperature", static_cast<float>(default_temperature())), 0.0f, 2.0f);
        spec.pi_no_tools = opt_bool(body, "no_tools", true);
        spec.flush_cache = opt_bool(body, "flush_cache", false);
        spec.pi_warmup = opt_bool(body, "warmup", false);
        if (body.contains("sessions") && body["sessions"].is_array()) {
            for (const auto& item : body["sessions"]) {
                if (spec.pi_sessions.size() >= 16) break;
                if (!item.is_object()) continue;
                PiSessionInput inp;
                if (item.contains("messages") && item["messages"].is_array() && !item["messages"].empty()) {
                    inp.messages = item["messages"];
                } else {
                    inp.user_prompt = opt_str(item, "user_prompt", "");
                }
                if (!inp.messages.is_null() || !inp.user_prompt.empty()) {
                    spec.pi_sessions.push_back(std::move(inp));
                }
            }
        }
        if (spec.pi_sessions.empty()) {
            pico_sec::send_sec_error(res, 400, "sessions array must contain 1..16 valid session entries",
                                     self.cfg_.cors_allow_origin);
            return;
        }
    }

    bool expected = false;
    if (!bench_busy_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        pico_sec::send_sec_error(res, 409, "Another benchmark run is already active",
                                 self.cfg_.cors_allow_origin, "conflict_error", "bench_busy");
        return;
    }
    auto lease = std::make_shared<BenchLease>(bench_busy_);

    pico_sec::add_security_headers(res, self.cfg_.cors_allow_origin);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [this, &self, spec = std::move(spec), max_ctx, max_slots, lease](size_t, httplib::DataSink& sink) -> bool {
            using Clock = std::chrono::steady_clock;
            const std::string run_id = random_hex(6);
            bool cancelled = false;

            auto is_aborted = [&]() -> bool {
                return cancelled || self.stopping_.load(std::memory_order_acquire) || !sink.is_writable();
            };

            auto encode_chat = [&](const std::string& content, bool thinking) -> std::vector<int32_t> {
                ChatEncodeOptions opts;
                opts.add_generation_prompt = true;
                opts.enable_thinking = thinking;
                opts.reasoning_effort = thinking ? (spec.thinking_level != "off" ? spec.thinking_level : "high") : "off";
                opts.preserve_thinking = true;
                Qwen4ChatEncoder enc(self.tok_);
                ojson msgs = ojson::array({ojson{{"role", "user"}, {"content", content}}});
                std::vector<int32_t> ids = enc.render_tokens(msgs, ojson(), opts);
                if (static_cast<int32_t>(ids.size()) > max_ctx - 16) {
                    ids.resize(static_cast<size_t>(max_ctx - 16));
                }
                return ids;
            };

            const int32_t filler_unit_toks = std::max<int32_t>(
                1, static_cast<int32_t>(self.tok_.tokenize_segment(kBenchFillerUnit, false).size()));
            const size_t filler_unit_bytes = std::strlen(kBenchFillerUnit);

            auto build_calibrated_ids = [&](int32_t target_tokens, const std::string& nonce_tag,
                                            const std::string& tail_instruction, bool thinking) -> std::vector<int32_t> {
                const int32_t eff_target = std::min(target_tokens, std::max<int32_t>(256, max_ctx - 256));
                const std::string head = "[bench-" + nonce_tag + "] ";
                const int32_t overhead = static_cast<int32_t>(encode_chat(head + "\n" + tail_instruction, thinking).size());
                const int32_t need = std::max<int32_t>(1, eff_target - overhead);
                const int32_t reps = std::max<int32_t>(1, need / filler_unit_toks);

                std::string content;
                content.reserve(head.size() + static_cast<size_t>(reps) * filler_unit_bytes + tail_instruction.size() + 2);
                content += head;
                for (int32_t r = 0; r < reps; ++r) content += kBenchFillerUnit;
                content += '\n';
                content += tail_instruction;
                return encode_chat(content, thinking);
            };

            struct StreamOutcome {
                Clock::time_point t_submit;
                Clock::time_point t_first;
                Clock::time_point t_end;
                bool has_first = false;
                bool ok = false;
                int32_t streamed_toks = 0;
                GenEndStats stats;
            };

            auto run_concurrent_batch = [&](std::vector<GenRequest> reqs,
                                            const std::function<bool(int64_t live_toks, double live_rate, double elapsed_s)>& on_tick)
                -> std::vector<StreamOutcome> {
                const size_t n = reqs.size();
                std::vector<std::shared_ptr<GenStream>> streams(n);
                std::vector<StreamOutcome> out(n);
                std::vector<bool> finished(n, false);
                size_t remaining = n;

                const auto t_batch0 = Clock::now();
                for (size_t i = 0; i < n; ++i) {
                    streams[i] = std::make_shared<GenStream>();
                    out[i].t_submit = Clock::now();
                    self.runner_.submit(std::move(reqs[i]), streams[i]);
                }

                int64_t live_toks = 0;
                bool any_first = false;
                Clock::time_point first_tok_ts = t_batch0;
                auto last_tick = t_batch0;

                auto cancel_and_drain = [&]() {
                    for (size_t i = 0; i < n; ++i) {
                        if (!finished[i]) streams[i]->cancel();
                    }
                    const auto deadline = Clock::now() + std::chrono::milliseconds(2000);
                    while (remaining > 0 && Clock::now() < deadline) {
                        bool progress = false;
                        for (size_t i = 0; i < n; ++i) {
                            if (finished[i]) continue;
                            int32_t tok = -1;
                            GenEndStats es;
                            auto r = streams[i]->try_pop(tok, es);
                            while (r == GenStream::PopResult::TOKEN) {
                                progress = true;
                                r = streams[i]->try_pop(tok, es);
                            }
                            if (r == GenStream::PopResult::END) {
                                finished[i] = true;
                                --remaining;
                                progress = true;
                            }
                        }
                        if (!progress && remaining > 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        }
                    }
                };

                while (remaining > 0) {
                    if (is_aborted()) {
                        cancelled = true;
                        cancel_and_drain();
                        break;
                    }

                    bool any_activity = false;
                    size_t first_active = n;
                    for (size_t i = 0; i < n; ++i) {
                        if (finished[i]) continue;
                        if (first_active == n) first_active = i;
                        int32_t tok = -1;
                        GenEndStats es;
                        while (true) {
                            auto r = streams[i]->try_pop(tok, es);
                            if (r == GenStream::PopResult::TOKEN) {
                                any_activity = true;
                                auto now = Clock::now();
                                if (!out[i].has_first) {
                                    out[i].has_first = true;
                                    out[i].t_first = now;
                                }
                                if (!any_first) {
                                    any_first = true;
                                    first_tok_ts = now;
                                }
                                out[i].streamed_toks += 1;
                                live_toks += 1;
                            } else if (r == GenStream::PopResult::END) {
                                any_activity = true;
                                auto now = Clock::now();
                                out[i].t_end = now;
                                if (!out[i].has_first) out[i].t_first = now;
                                out[i].stats = std::move(es);
                                out[i].ok = out[i].stats.error_msg.empty() &&
                                            out[i].stats.finish_reason != "cancelled" &&
                                            (out[i].stats.completion_tokens > 0 || out[i].streamed_toks > 0);
                                finished[i] = true;
                                --remaining;
                                break;
                            } else {
                                break;
                            }
                        }
                    }

                    auto now = Clock::now();
                    if (std::chrono::duration<double>(now - last_tick).count() >= 0.20) {
                        last_tick = now;
                        double elapsed_s = std::chrono::duration<double>(now - t_batch0).count();
                        double live_rate = 0.0;
                        if (any_first && live_toks > 0) {
                            double dec_s = std::max(0.05, std::chrono::duration<double>(now - first_tok_ts).count());
                            live_rate = static_cast<double>(live_toks) / dec_s;
                        }
                        if (!on_tick(live_toks, live_rate, elapsed_s)) {
                            cancelled = true;
                            cancel_and_drain();
                            break;
                        }
                    }

                    if (!any_activity && remaining > 0 && first_active < n) {
                        int32_t tok = -1;
                        GenEndStats es;
                        auto r = streams[first_active]->pop(tok, es, 15);
                        if (r == GenStream::PopResult::TOKEN) {
                            auto tnow = Clock::now();
                            if (!out[first_active].has_first) {
                                out[first_active].has_first = true;
                                out[first_active].t_first = tnow;
                            }
                            if (!any_first) {
                                any_first = true;
                                first_tok_ts = tnow;
                            }
                            out[first_active].streamed_toks += 1;
                            live_toks += 1;
                        } else if (r == GenStream::PopResult::END) {
                            auto tnow = Clock::now();
                            out[first_active].t_end = tnow;
                            if (!out[first_active].has_first) out[first_active].t_first = tnow;
                            out[first_active].stats = std::move(es);
                            out[first_active].ok = out[first_active].stats.error_msg.empty() &&
                                                   out[first_active].stats.finish_reason != "cancelled" &&
                                                   (out[first_active].stats.completion_tokens > 0 || out[first_active].streamed_toks > 0);
                            finished[first_active] = true;
                            --remaining;
                        }
                    }
                }
                return out;
            };

            if (spec.mode == "decode") {
                const size_t total_waves = spec.concurrency.size();
                self.metrics_.log("bench", "info",
                                  "Server-side decode bench started: waves=" + std::to_string(total_waves) +
                                  " type=" + spec.prompt_type + " max_tokens=" + std::to_string(spec.max_tokens) +
                                  " start_ctx=" + std::to_string(spec.start_ctx));

                for (size_t wi = 0; wi < total_waves && !is_aborted(); ++wi) {
                    const int32_t c = spec.concurrency[wi];
                    const std::string wave_lbl = "\xC3\x97" + std::to_string(c);  // ×c
                    const int base_pct = static_cast<int>((wi * 100) / total_waves);

                    if (spec.flush_cache) {
                        if (!bench_sse_event(sink, "status", ojson{
                                {"phase", "flushing"},
                                {"label", wave_lbl},
                                {"index", static_cast<int>(wi)},
                                {"total", static_cast<int>(total_waves)},
                                {"progressPct", base_pct},
                            })) {
                            cancelled = true;
                            break;
                        }
                        self.runner_.flush_cache();
                    }
                    if (is_aborted()) { cancelled = true; break; }

                    // Build distinct prompts for all c streams
                    const std::string ctx_lbl = spec.start_ctx > 0
                        ? (wave_lbl + " (" + bench_fmt_size(spec.start_ctx) + ")")
                        : wave_lbl;
                    if (spec.start_ctx > 0) {
                        if (!bench_sse_event(sink, "status", ojson{
                                {"phase", "sizing"},
                                {"label", ctx_lbl},
                                {"index", static_cast<int>(wi)},
                                {"total", static_cast<int>(total_waves)},
                                {"progressPct", base_pct},
                            })) {
                            cancelled = true;
                            break;
                        }
                    }

                    std::vector<std::vector<int32_t>> eval_prompts(static_cast<size_t>(c));
                    for (int32_t s = 0; s < c; ++s) {
                        std::string task = bench_decode_prompt(spec.prompt_type, s, run_id + "-" + std::to_string(c));
                        if (spec.start_ctx > 0) {
                            eval_prompts[static_cast<size_t>(s)] = build_calibrated_ids(
                                spec.start_ctx, run_id + "-" + std::to_string(c) + "-" + std::to_string(s),
                                task, spec.thinking);
                        } else {
                            eval_prompts[static_cast<size_t>(s)] = encode_chat(task, spec.thinking);
                        }
                    }
                    if (is_aborted()) { cancelled = true; break; }

                    // Phase 1: Pre-warm all c KV slots concurrently when start_ctx > 0 and c <= max_slots.
                    // Each warm prompt is the exact [0 .. L-32) prefix with max_tokens=1, leaving a Tip
                    // checkpoint at L-32 so Phase 2 hits ~99%+ prefix cache and starts decoding synchronously!
                    bool warmed = false;
                    if (spec.start_ctx > 0 && c <= max_slots) {
                        if (!bench_sse_event(sink, "status", ojson{
                                {"phase", "warming"},
                                {"label", ctx_lbl},
                                {"index", static_cast<int>(wi)},
                                {"total", static_cast<int>(total_waves)},
                                {"progressPct", base_pct},
                            })) {
                            cancelled = true;
                            break;
                        }

                        std::vector<GenRequest> warm_reqs;
                        warm_reqs.reserve(static_cast<size_t>(c));
                        bool can_warm = true;
                        for (int32_t s = 0; s < c; ++s) {
                            const auto& ep = eval_prompts[static_cast<size_t>(s)];
                            if (ep.size() <= 64) { can_warm = false; break; }
                            GenRequest wr;
                            wr.req_id = "bw_" + run_id + "_" + std::to_string(c) + "_" + std::to_string(s);
                            wr.api = "bench";
                            wr.path = "/api/bench:warm";
                            wr.prompt_ids.assign(ep.begin(), ep.end() - 32);
                            wr.max_tokens = 1;
                            wr.temperature = 0.0f;
                            wr.top_p = 0.95f;
                            wr.top_k = 20;
                            wr.seed = 42;
                            wr.stop_token_ids = {TOK_IM_END, TOK_ENDOFTEXT};
                            warm_reqs.push_back(std::move(wr));
                        }
                        if (can_warm) {
                            auto warm_out = run_concurrent_batch(std::move(warm_reqs), [&](int64_t, double, double el) {
                                return bench_sse_event(sink, "status", ojson{
                                    {"phase", "warming"},
                                    {"label", ctx_lbl},
                                    {"index", static_cast<int>(wi)},
                                    {"total", static_cast<int>(total_waves)},
                                    {"progressPct", base_pct},
                                    {"elapsedSec", std::round(el * 10.0) / 10.0},
                                });
                            });
                            if (cancelled) break;
                            warmed = true;
                            for (const auto& wo : warm_out) {
                                if (!wo.ok) { warmed = false; break; }
                            }
                        }
                    }
                    if (is_aborted()) { cancelled = true; break; }

                    // Phase 2: Submit all c eval streams simultaneously in-process
                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "running"},
                            {"label", wave_lbl},
                            {"index", static_cast<int>(wi)},
                            {"total", static_cast<int>(total_waves)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }

                    std::vector<GenRequest> eval_reqs;
                    eval_reqs.reserve(static_cast<size_t>(c));
                    for (int32_t s = 0; s < c; ++s) {
                        GenRequest gr;
                        gr.req_id = "bd_" + run_id + "_" + std::to_string(c) + "_" + std::to_string(s);
                        gr.api = "bench";
                        gr.path = "/api/bench";
                        gr.prompt_ids = std::move(eval_prompts[static_cast<size_t>(s)]);
                        const int32_t avail = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(gr.prompt_ids.size()) - 1);
                        gr.max_tokens = std::min(spec.max_tokens, avail);
                        gr.temperature = spec.temperature;
                        gr.top_p = 0.95f;
                        gr.top_k = 20;
                        gr.presence_penalty = spec.presence_penalty;
                        gr.frequency_penalty = 0.0f;
                        gr.repetition_penalty = 1.0f;
                        gr.seed = (spec.temperature == 0.0f) ? 42ULL : (1000ULL + static_cast<uint64_t>(wi * 100 + s));
                        gr.stop_token_ids = {TOK_IM_END, TOK_ENDOFTEXT};
                        eval_reqs.push_back(std::move(gr));
                    }

                    auto outcomes = run_concurrent_batch(std::move(eval_reqs), [&](int64_t toks, double rate, double el) {
                        return bench_sse_event(sink, "status", ojson{
                            {"phase", "running"},
                            {"label", wave_lbl},
                            {"index", static_cast<int>(wi)},
                            {"total", static_cast<int>(total_waves)},
                            {"progressPct", base_pct},
                            {"liveRate", std::round(rate * 10.0) / 10.0},
                            {"liveToks", toks},
                            {"elapsedSec", std::round(el * 10.0) / 10.0},
                        });
                    });
                    if (cancelled) break;

                    // Aggregate exact decode metrics for wave c
                    int ok_cnt = 0;
                    int fail_cnt = 0;
                    int64_t total_comp = 0;
                    int64_t total_dec_toks = 0;
                    int64_t total_steps = 0;
                    double sum_dec_s = 0.0;
                    double sum_ttft_ms = 0.0;
                    double sum_prompt = 0.0;
                    double sum_cached = 0.0;
                    bool have_bounds = false;
                    Clock::time_point min_first{};
                    Clock::time_point max_end{};
                    std::string first_err;

                    for (const auto& o : outcomes) {
                        if (o.ok) {
                            const int32_t comp = o.stats.completion_tokens > 0 ? o.stats.completion_tokens : o.streamed_toks;
                            const int32_t dec_toks = std::max<int32_t>(0, comp - 1);
                            const double ttft_ms = std::chrono::duration<double, std::milli>(o.t_first - o.t_submit).count();
                            const double dec_ms = (o.stats.decode_ms > 0.0)
                                ? o.stats.decode_ms
                                : std::max(1.0, std::chrono::duration<double, std::milli>(o.t_end - o.t_first).count());
                            const double ds = dec_ms / 1000.0;

                            ok_cnt += 1;
                            total_comp += comp;
                            total_dec_toks += dec_toks;
                            total_steps += o.stats.verify_steps;
                            if (ds > 0.0 && dec_toks > 0) sum_dec_s += ds;
                            sum_ttft_ms += ttft_ms;
                            sum_prompt += static_cast<double>(o.stats.prompt_tokens);
                            sum_cached += static_cast<double>(o.stats.cached_tokens);
                            if (!have_bounds) {
                                min_first = o.t_first;
                                max_end = o.t_end;
                                have_bounds = true;
                            } else {
                                if (o.t_first < min_first) min_first = o.t_first;
                                if (o.t_end > max_end) max_end = o.t_end;
                            }
                        } else {
                            fail_cnt += 1;
                            if (first_err.empty()) {
                                first_err = !o.stats.error_msg.empty() ? o.stats.error_msg : o.stats.finish_reason;
                            }
                        }
                    }

                    const int next_pct = static_cast<int>(((wi + 1) * 100) / total_waves);
                    ojson res_obj;
                    if (ok_cnt > 0) {
                        const double wall_dec_s = std::max(0.001, std::chrono::duration<double>(max_end - min_first).count());
                        const double mean_tps = (sum_dec_s > 0.001 && total_dec_toks > 0)
                            ? (static_cast<double>(total_dec_toks) / sum_dec_s)
                            : 0.0;
                        const double agg_tps = (c == 1 && ok_cnt == 1)
                            ? mean_tps
                            : ((wall_dec_s > 0.001 && total_dec_toks > 0) ? (static_cast<double>(total_dec_toks) / wall_dec_s) : 0.0);
                        const double mean_ttft = sum_ttft_ms / ok_cnt;
                        const double al = (total_steps > 0) ? (static_cast<double>(total_comp) / static_cast<double>(total_steps)) : 0.0;
                        const int32_t ctx_toks = static_cast<int32_t>(std::llround(sum_prompt / ok_cnt));
                        const int32_t cached_toks = static_cast<int32_t>(std::llround(sum_cached / ok_cnt));

                        res_obj = ojson{
                            {"concurrency", c},
                            {"streamsOk", ok_cnt},
                            {"streamsFailed", fail_cnt},
                            {"aggregateDecodeTps", std::round(agg_tps * 10.0) / 10.0},
                            {"meanDecodeTps", std::round(mean_tps * 10.0) / 10.0},
                            {"meanTtftMs", std::round(mean_ttft * 10.0) / 10.0},
                            {"totalCompletionTokens", total_comp},
                            {"contextTokens", spec.start_ctx > 0 ? ctx_toks : 0},
                            {"cachedTokens", cached_toks},
                            {"warmed", warmed},
                            {"al", std::round(al * 100.0) / 100.0},
                            {"progressPct", next_pct},
                            {"error", fail_cnt > 0 ? ojson(first_err) : ojson(nullptr)},
                        };
                        char lbuf[256];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench decode x%d (ctx=%d cached=%d%s): agg=%.1f tok/s, per_stream=%.1f tok/s, TTFT=%.0fms, AL=%.2f",
                                      c, ctx_toks, cached_toks, warmed ? " warmed" : "", agg_tps, mean_tps, mean_ttft, al);
                        self.metrics_.log("bench", "info", lbuf);
                    } else {
                        res_obj = ojson{
                            {"concurrency", c},
                            {"streamsOk", 0},
                            {"streamsFailed", fail_cnt},
                            {"aggregateDecodeTps", 0.0},
                            {"meanDecodeTps", 0.0},
                            {"meanTtftMs", 0.0},
                            {"totalCompletionTokens", 0},
                            {"contextTokens", 0},
                            {"cachedTokens", 0},
                            {"warmed", false},
                            {"al", 0.0},
                            {"progressPct", next_pct},
                            {"error", first_err.empty() ? "failed" : first_err},
                        };
                    }
                    if (!bench_sse_event(sink, "result", res_obj)) {
                        cancelled = true;
                        break;
                    }
                }
            } else if (spec.mode == "prefill") {
                // Prefill sweep mode
                const size_t total_sz = spec.sizes.size();
                self.metrics_.log("bench", "info",
                                  "Server-side prefill bench started: points=" + std::to_string(total_sz));

                for (size_t i = 0; i < total_sz && !is_aborted(); ++i) {
                    const int32_t sz = spec.sizes[i];
                    const std::string lbl = bench_fmt_size(sz);
                    const int base_pct = static_cast<int>((i * 100) / total_sz);

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "flushing"},
                            {"label", lbl},
                            {"index", static_cast<int>(i)},
                            {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }
                    self.runner_.flush_cache();
                    if (is_aborted()) { cancelled = true; break; }

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "sizing"},
                            {"label", lbl},
                            {"index", static_cast<int>(i)},
                            {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }
                    std::vector<int32_t> pids = build_calibrated_ids(
                        sz, run_id + "-" + std::to_string(sz), "Reply with just OK.", false);
                    if (is_aborted()) { cancelled = true; break; }

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "running"},
                            {"label", lbl},
                            {"index", static_cast<int>(i)},
                            {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }

                    GenRequest gr;
                    gr.req_id = "bp_" + run_id + "_" + std::to_string(sz);
                    gr.api = "bench";
                    gr.path = "/api/bench:prefill";
                    gr.prompt_ids = std::move(pids);
                    gr.max_tokens = 1;
                    gr.temperature = 0.0f;
                    gr.top_p = 0.95f;
                    gr.top_k = 20;
                    gr.presence_penalty = 0.0f;
                    gr.seed = 42;
                    gr.stop_token_ids = {TOK_IM_END, TOK_ENDOFTEXT};

                    std::vector<GenRequest> batch;
                    batch.push_back(std::move(gr));
                    auto out = run_concurrent_batch(std::move(batch), [&](int64_t, double, double el) {
                        return bench_sse_event(sink, "status", ojson{
                            {"phase", "running"},
                            {"label", lbl},
                            {"index", static_cast<int>(i)},
                            {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct},
                            {"elapsedSec", std::round(el * 10.0) / 10.0},
                        });
                    });
                    if (cancelled) break;

                    const int next_pct = static_cast<int>(((i + 1) * 100) / total_sz);
                    const auto& o = out[0];
                    ojson res_obj;
                    if (o.ok) {
                        const int32_t pt = o.stats.prompt_tokens;
                        const int32_t ct = o.stats.cached_tokens;
                        const int32_t computed = std::max<int32_t>(0, pt - ct);
                        const double ttft_ms = std::chrono::duration<double, std::milli>(o.t_first - o.t_submit).count();
                        const double pf_tps = (computed > 0 && ttft_ms > 0.0) ? (static_cast<double>(computed) / (ttft_ms / 1000.0)) : 0.0;
                        res_obj = ojson{
                            {"targetTokens", sz},
                            {"promptTokens", pt},
                            {"cachedTokens", ct},
                            {"ttftMs", std::round(ttft_ms * 10.0) / 10.0},
                            {"promptMs", std::round(ttft_ms * 10.0) / 10.0},
                            {"prefillTps", std::round(pf_tps * 10.0) / 10.0},
                            {"progressPct", next_pct},
                            {"error", nullptr},
                        };
                        char lbuf[192];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench prefill %s (%d tok, cached=%d): %.1f tok/s, TTFT=%.0fms",
                                      lbl.c_str(), pt, ct, pf_tps, ttft_ms);
                        self.metrics_.log("bench", "info", lbuf);
                    } else {
                        res_obj = ojson{
                            {"targetTokens", sz},
                            {"promptTokens", 0},
                            {"cachedTokens", 0},
                            {"ttftMs", 0.0},
                            {"promptMs", 0.0},
                            {"prefillTps", 0.0},
                            {"progressPct", next_pct},
                            {"error", o.stats.error_msg.empty() ? o.stats.finish_reason : o.stats.error_msg},
                        };
                    }
                    if (!bench_sse_event(sink, "result", res_obj)) {
                        cancelled = true;
                        break;
                    }
                }
            } else {
                // Pi Agent true-concurrent multi-session burst over 1 SSE connection
                // (bypasses browser HTTP/1.1 6-connection-per-origin limit for x6/x8+ bursts)
                const size_t n_sess = spec.pi_sessions.size();
                self.metrics_.log("bench", "info",
                                  "Server-side Pi Agent bench started: concurrency=" + std::to_string(n_sess) +
                                  " effort=" + spec.pi_reasoning_effort +
                                  " max_tokens=" + std::to_string(spec.max_tokens) +
                                  " flush=" + (spec.flush_cache ? "1" : "0") +
                                  " warmup=" + (spec.pi_warmup ? "1" : "0"));

                std::string pi_err;
                if (spec.flush_cache && !is_aborted()) {
                    if (!bench_sse_event(sink, "status", ojson{{"phase", "flushing"}})) {
                        cancelled = true;
                    } else {
                        self.runner_.flush_cache();
                    }
                }

                ojson base_req_body = ojson{
                    {"max_tokens", spec.max_tokens},
                    {"temperature", spec.temperature},
                    {"reasoning_effort", spec.pi_reasoning_effort},
                };
                if (spec.pi_reasoning_effort == "off") {
                    base_req_body["enable_thinking"] = false;
                }

                auto build_pi_session_req = [&](const ojson& raw_msgs, const ojson& rbody,
                                                const std::string& path, bool& starts_in_think_out) -> GenRequest {
                    ojson msgs = raw_msgs;
                    ojson tools;
                    if (spec.pi_no_tools) {
                        std::tie(msgs, tools) = apply_tool_choice(msgs, tools, ojson("none"));
                    }
                    RenderedPrompt rp = this->render_chat_prompt(self, msgs, tools, rbody);
                    this->validate_prompt_len(self, rp.prompt_ids);
                    starts_in_think_out = (!rp.prompt_ids.empty() && rp.prompt_ids.back() == TOK_THINK_O);
                    return this->build_gen_request(self, rbody, "bench", path,
                                                   std::move(rp.prompt_ids), std::move(rp.images),
                                                   spec.max_tokens, "max_tokens", nullptr);
                };

                // Optional shared-prefix warmup before the concurrent burst
                if (!cancelled && !is_aborted() && spec.pi_warmup && !spec.pi_system_prompt.empty()) {
                    if (!bench_sse_event(sink, "status", ojson{{"phase", "warming"}})) {
                        cancelled = true;
                    } else {
                        try {
                            ojson wmsgs = ojson::array({
                                ojson{{"role", "system"}, {"content", spec.pi_system_prompt}},
                                ojson{{"role", "user"}, {"content", "Reply with OK only."}},
                            });
                            ojson wbody = base_req_body;
                            wbody["max_tokens"] = 1;
                            wbody["temperature"] = 0.0f;
                            bool dummy_think = false;
                            GenRequest wr = build_pi_session_req(wmsgs, wbody, "/api/bench:pi_warm", dummy_think);
                            wr.req_id = "bpw_" + run_id;
                            const int32_t w_plen = static_cast<int32_t>(wr.prompt_ids.size());
                            auto wtracker = std::make_shared<RequestTracker>(self.metrics_, "/api/bench:pi_warm", "bench", false);
                            wtracker->on_engine_start();
                            std::vector<GenRequest> wbatch;
                            wbatch.push_back(std::move(wr));
                            auto wout = run_concurrent_batch(std::move(wbatch), [&](int64_t, double, double el) {
                                return bench_sse_event(sink, "status", ojson{
                                    {"phase", "warming"},
                                    {"elapsedSec", std::round(el * 10.0) / 10.0},
                                });
                            });
                            wtracker->on_engine_finish();
                            if (!wout.empty()) {
                                if (wout[0].ok) {
                                    wtracker->record_complete(wout[0].stats, w_plen,
                                                              wout[0].stats.finish_reason.empty() ? "stop" : wout[0].stats.finish_reason,
                                                              "bpw_" + run_id);
                                } else if (cancelled || wout[0].stats.finish_reason == "cancelled") {
                                    wtracker->record_cancelled();
                                } else {
                                    wtracker->record_error("engine_error");
                                }
                            }
                        } catch (const std::exception& e) {
                            pi_err = std::string("warmup failed: ") + e.what();
                        }
                    }
                }

                std::vector<GenRequest> eval_reqs;
                std::vector<bool> starts_in_think(n_sess, false);
                std::vector<int32_t> prompt_lens(n_sess, 0);
                if (!cancelled && !is_aborted() && pi_err.empty()) {
                    eval_reqs.reserve(n_sess);
                    try {
                        for (size_t i = 0; i < n_sess; ++i) {
                            ojson msgs;
                            if (!spec.pi_sessions[i].messages.is_null()) {
                                msgs = spec.pi_sessions[i].messages;
                            } else {
                                msgs = ojson::array();
                                if (!spec.pi_system_prompt.empty()) {
                                    msgs.push_back(ojson{{"role", "system"}, {"content", spec.pi_system_prompt}});
                                }
                                msgs.push_back(ojson{{"role", "user"}, {"content", spec.pi_sessions[i].user_prompt}});
                            }
                            bool sit = false;
                            GenRequest gr = build_pi_session_req(msgs, base_req_body, "/api/bench:pi", sit);
                            gr.req_id = "bpi_" + run_id + "_" + std::to_string(i);
                            starts_in_think[i] = sit;
                            prompt_lens[i] = static_cast<int32_t>(gr.prompt_ids.size());
                            eval_reqs.push_back(std::move(gr));
                        }
                    } catch (const std::exception& e) {
                        pi_err = e.what();
                    }
                }

                if (!cancelled && !is_aborted() && pi_err.empty()) {
                    ojson p_arr = ojson::array();
                    for (int32_t pl : prompt_lens) p_arr.push_back(pl);
                    if (!bench_sse_event(sink, "pi_start", ojson{
                            {"concurrency", static_cast<int>(n_sess)},
                            {"promptTokens", std::move(p_arr)},
                        })) {
                        cancelled = true;
                    }
                }

                if (!cancelled && !is_aborted() && pi_err.empty()) {
                    struct PiSlotTrack {
                        std::string req_id;
                        std::shared_ptr<RequestTracker> tracker;
                        bool in_think = false;
                        bool has_first = false;
                        bool has_first_content = false;
                        bool finished = false;
                        bool ok = false;
                        Clock::time_point t_submit;
                        Clock::time_point t_first;
                        Clock::time_point t_first_content;
                        Clock::time_point t_end;
                        int32_t prompt_tokens = 0;
                        int32_t est_think = 0;
                        int32_t est_content = 0;
                        int32_t code_lines = 0;
                        std::string tail_buf;
                        IncrementalUTF8Decoder utf8;
                        GenEndStats stats;
                    };

                    auto append_tail = [](std::string& buf, std::string_view piece) {
                        if (piece.empty()) return;
                        buf.append(piece.data(), piece.size());
                        constexpr size_t kMaxTailBytes = 420;
                        if (buf.size() > kMaxTailBytes) {
                            size_t drop = buf.size() - kMaxTailBytes;
                            while (drop < buf.size() && (static_cast<unsigned char>(buf[drop]) & 0xC0u) == 0x80u) {
                                ++drop;
                            }
                            buf.erase(0, drop);
                        }
                    };

                    auto format_tail = [](const std::string& buf) -> std::string {
                        size_t end = buf.size();
                        while (end > 0 && (buf[end - 1] == '\n' || buf[end - 1] == '\r' ||
                                           buf[end - 1] == ' ' || buf[end - 1] == '\t')) {
                            --end;
                        }
                        if (end == 0) return "";
                        size_t pos = end;
                        int lines = 0;
                        while (pos > 0) {
                            if (buf[pos - 1] == '\n') {
                                ++lines;
                                if (lines >= 2) break;
                            }
                            --pos;
                        }
                        return buf.substr(pos, end - pos);
                    };

                    auto on_pi_token = [&](PiSlotTrack& st, int32_t tid, Clock::time_point now) {
                        if (st.tracker) st.tracker->on_token();
                        if (tid == TOK_THINK_O) {
                            st.in_think = true;
                            return;
                        }
                        if (tid == TOK_THINK_C) {
                            std::string fl = st.utf8.flush();
                            if (!fl.empty()) append_tail(st.tail_buf, fl);
                            st.in_think = false;
                            return;
                        }
                        if (!st.has_first) {
                            st.has_first = true;
                            st.t_first = now;
                        }
                        std::string piece = st.utf8.feed(self.tok_.decode_token_bytes(tid));
                        if (st.in_think) {
                            st.est_think += 1;
                            append_tail(st.tail_buf, piece);
                        } else {
                            if (!st.has_first_content) {
                                st.has_first_content = true;
                                st.t_first_content = now;
                            }
                            st.est_content += 1;
                            for (char ch : piece) {
                                if (ch == '\n') st.code_lines += 1;
                            }
                            append_tail(st.tail_buf, piece);
                        }
                    };

                    auto on_pi_end = [&](PiSlotTrack& st, GenEndStats&& es, Clock::time_point now) {
                        std::string fl = st.utf8.flush();
                        if (!fl.empty()) {
                            if (!st.in_think) {
                                for (char ch : fl) {
                                    if (ch == '\n') st.code_lines += 1;
                                }
                            }
                            append_tail(st.tail_buf, fl);
                        }
                        st.t_end = now;
                        if (!st.has_first) st.t_first = now;
                        st.stats = std::move(es);
                        const int32_t total_est = st.est_think + st.est_content;
                        st.ok = st.stats.error_msg.empty() &&
                                st.stats.finish_reason != "cancelled" &&
                                (st.stats.completion_tokens > 0 || total_est > 0);
                        st.finished = true;
                        if (st.tracker) {
                            st.tracker->on_engine_finish();
                            if (st.ok) {
                                const std::string fin = st.stats.finish_reason.empty() ? "stop" : st.stats.finish_reason;
                                st.tracker->record_complete(st.stats, st.prompt_tokens, fin, st.req_id);
                            } else if (st.stats.finish_reason == "cancelled") {
                                st.tracker->record_cancelled();
                            } else {
                                st.tracker->record_error("engine_error");
                            }
                        }
                    };

                    std::vector<std::shared_ptr<GenStream>> streams(n_sess);
                    std::vector<PiSlotTrack> slots(n_sess);
                    size_t remaining = n_sess;
                    const auto t_burst0 = Clock::now();
                    for (size_t i = 0; i < n_sess; ++i) {
                        streams[i] = std::make_shared<GenStream>();
                        slots[i].req_id = eval_reqs[i].req_id;
                        slots[i].tracker = std::make_shared<RequestTracker>(self.metrics_, "/api/bench:pi", "bench", true);
                        slots[i].in_think = starts_in_think[i];
                        slots[i].prompt_tokens = prompt_lens[i];
                        slots[i].t_submit = Clock::now();
                        slots[i].tracker->on_engine_start();
                        self.runner_.submit(std::move(eval_reqs[i]), streams[i]);
                    }

                    auto cancel_and_drain_pi = [&]() {
                        for (size_t i = 0; i < n_sess; ++i) {
                            if (!slots[i].finished) streams[i]->cancel();
                        }
                        const auto deadline = Clock::now() + std::chrono::milliseconds(2000);
                        while (remaining > 0 && Clock::now() < deadline) {
                            bool prog = false;
                            for (size_t i = 0; i < n_sess; ++i) {
                                if (slots[i].finished) continue;
                                int32_t tok = -1;
                                GenEndStats es;
                                auto r = streams[i]->try_pop(tok, es);
                                while (r == GenStream::PopResult::TOKEN) {
                                    prog = true;
                                    r = streams[i]->try_pop(tok, es);
                                }
                                if (r == GenStream::PopResult::END) {
                                    on_pi_end(slots[i], std::move(es), Clock::now());
                                    --remaining;
                                    prog = true;
                                }
                            }
                            if (!prog && remaining > 0) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                            }
                        }
                    };

                    auto emit_pi_state = [&](Clock::time_point now) -> bool {
                        ojson arr = ojson::array();
                        size_t done_cnt = 0;
                        for (size_t i = 0; i < n_sess; ++i) {
                            const auto& st = slots[i];
                            if (st.finished) ++done_cnt;
                            const auto live_pf = streams[i]->live_prefill();
                            std::string phase;
                            if (st.finished) {
                                phase = st.ok ? "done" : "fail";
                            } else if (!st.has_first) {
                                phase = live_pf.ready ? "prefill" : "wait";
                            } else {
                                phase = st.in_think ? "think" : "write";
                            }

                            const double ttft_ms = st.has_first
                                ? std::chrono::duration<double, std::milli>(st.t_first - st.t_submit).count()
                                : 0.0;
                            const double ttfc_ms = st.has_first_content
                                ? std::chrono::duration<double, std::milli>(st.t_first_content - st.t_submit).count()
                                : 0.0;
                            const double wall_s = std::chrono::duration<double>(
                                (st.finished ? st.t_end : now) - st.t_submit).count();

                            const int32_t est_tot = st.est_think + st.est_content;
                            const int32_t comp_toks = (st.finished && st.stats.completion_tokens > 0)
                                ? st.stats.completion_tokens
                                : est_tot;
                            const int32_t reas_toks = st.est_think;
                            const int32_t cont_toks = st.finished
                                ? std::max<int32_t>(0, comp_toks - reas_toks)
                                : st.est_content;
                            const int32_t p_toks = (st.finished && st.stats.prompt_tokens > 0)
                                ? st.stats.prompt_tokens
                                : st.prompt_tokens;
                            const int32_t c_toks = st.finished
                                ? st.stats.cached_tokens
                                : (live_pf.ready ? live_pf.cached_tokens : 0);
                            const int32_t pf_done = st.finished
                                ? p_toks
                                : (live_pf.ready ? std::min(p_toks, live_pf.prefill_done) : 0);
                            const double pf_ms = (st.finished && st.stats.prefill_ms > 0.0)
                                ? st.stats.prefill_ms
                                : (live_pf.ready ? live_pf.prefill_ms : 0.0);
                            const int32_t pf_computed = std::max<int32_t>(0, pf_done - c_toks);
                            const double pf_tps = (pf_computed > 0 && pf_ms > 10.0)
                                ? (static_cast<double>(pf_computed) / (pf_ms / 1000.0))
                                : 0.0;

                            double srv_dec_tps = 0.0;
                            if (st.finished && comp_toks > 1 && st.stats.decode_ms > 0.0) {
                                srv_dec_tps = static_cast<double>(comp_toks - 1) / (st.stats.decode_ms / 1000.0);
                            }
                            double dec_tps = 0.0;
                            if (srv_dec_tps > 0.0) {
                                dec_tps = srv_dec_tps;
                            } else if (st.has_first && comp_toks > 0) {
                                const double dec_s = std::max(
                                    st.finished ? 0.05 : 0.02,
                                    std::chrono::duration<double>((st.finished ? st.t_end : now) - st.t_first).count());
                                dec_tps = static_cast<double>(comp_toks) / dec_s;
                            }

                            std::string err_str;
                            if (st.finished && !st.ok) {
                                err_str = !st.stats.error_msg.empty()
                                    ? st.stats.error_msg
                                    : (st.stats.finish_reason.empty() ? "failed" : st.stats.finish_reason);
                            }

                            arr.push_back(ojson{
                                {"idx", static_cast<int>(i)},
                                {"phase", phase},
                                {"ttftMs", std::round(ttft_ms * 10.0) / 10.0},
                                {"ttfcMs", std::round(ttfc_ms * 10.0) / 10.0},
                                {"promptTokens", p_toks},
                                {"cachedTokens", c_toks},
                                {"prefillDone", pf_done},
                                {"prefillTps", std::round(pf_tps * 10.0) / 10.0},
                                {"completionTokens", comp_toks},
                                {"estTokens", est_tot},
                                {"reasoningTokens", reas_toks},
                                {"contentTokens", cont_toks},
                                {"codeLines", st.code_lines + (cont_toks > 0 ? 1 : 0)},
                                {"decodeTps", std::round(dec_tps * 10.0) / 10.0},
                                {"serverPromptMs", std::round(pf_ms * 10.0) / 10.0},
                                {"serverDecodeMs", st.finished ? std::round(st.stats.decode_ms * 10.0) / 10.0 : 0.0},
                                {"serverDecodeTps", std::round(srv_dec_tps * 10.0) / 10.0},
                                {"wallSec", std::round(wall_s * 100.0) / 100.0},
                                {"finishReason", st.finished ? st.stats.finish_reason : std::string()},
                                {"tail", format_tail(st.tail_buf)},
                                {"error", err_str},
                            });
                        }
                        const double burst_s = std::chrono::duration<double>(now - t_burst0).count();
                        return bench_sse_event(sink, "pi_state", ojson{
                            {"wallSec", std::round(burst_s * 100.0) / 100.0},
                            {"done", static_cast<int>(done_cnt)},
                            {"slots", std::move(arr)},
                        });
                    };

                    auto last_tick = t_burst0;
                    while (remaining > 0) {
                        if (is_aborted()) {
                            cancelled = true;
                            cancel_and_drain_pi();
                            break;
                        }

                        bool any_activity = false;
                        bool any_finished = false;
                        size_t first_active = n_sess;
                        for (size_t i = 0; i < n_sess; ++i) {
                            if (slots[i].finished) continue;
                            if (first_active == n_sess) first_active = i;
                            int32_t tok = -1;
                            GenEndStats es;
                            while (true) {
                                auto r = streams[i]->try_pop(tok, es);
                                if (r == GenStream::PopResult::TOKEN) {
                                    any_activity = true;
                                    on_pi_token(slots[i], tok, Clock::now());
                                } else if (r == GenStream::PopResult::END) {
                                    any_activity = true;
                                    any_finished = true;
                                    on_pi_end(slots[i], std::move(es), Clock::now());
                                    --remaining;
                                    break;
                                } else {
                                    break;
                                }
                            }
                        }

                        auto now = Clock::now();
                        if (any_finished || std::chrono::duration<double>(now - last_tick).count() >= 0.15) {
                            last_tick = now;
                            if (!emit_pi_state(now)) {
                                cancelled = true;
                                cancel_and_drain_pi();
                                break;
                            }
                        }

                        if (!any_activity && remaining > 0 && first_active < n_sess) {
                            int32_t tok = -1;
                            GenEndStats es;
                            auto r = streams[first_active]->pop(tok, es, 15);
                            if (r == GenStream::PopResult::TOKEN) {
                                on_pi_token(slots[first_active], tok, Clock::now());
                            } else if (r == GenStream::PopResult::END) {
                                on_pi_end(slots[first_active], std::move(es), Clock::now());
                                --remaining;
                                if (!emit_pi_state(Clock::now())) {
                                    cancelled = true;
                                    cancel_and_drain_pi();
                                    break;
                                }
                                last_tick = Clock::now();
                            }
                        }
                    }

                    if (!cancelled) {
                        const auto t_done = Clock::now();
                        emit_pi_state(t_done);

                        int ok_cnt = 0;
                        int64_t tot_comp = 0, tot_prompt = 0, tot_cached = 0;
                        double max_ttft = 0.0, min_ttft = 1e18;
                        for (const auto& st : slots) {
                            if (st.ok) ++ok_cnt;
                            tot_comp += (st.stats.completion_tokens > 0 ? st.stats.completion_tokens : (st.est_think + st.est_content));
                            tot_prompt += (st.stats.prompt_tokens > 0 ? st.stats.prompt_tokens : st.prompt_tokens);
                            tot_cached += st.stats.cached_tokens;
                            if (st.has_first) {
                                double tm = std::chrono::duration<double, std::milli>(st.t_first - st.t_submit).count();
                                if (tm > max_ttft) max_ttft = tm;
                                if (tm < min_ttft) min_ttft = tm;
                            }
                        }
                        const double wall_s = std::max(0.05, std::chrono::duration<double>(t_done - t_burst0).count());
                        const double dec_s = std::max(0.05, wall_s - (min_ttft < 1e17 ? min_ttft / 1000.0 : 0.0));
                        const double agg_tps = static_cast<double>(tot_comp) / dec_s;
                        const double hit_pct = tot_prompt > 0 ? (100.0 * static_cast<double>(tot_cached) / static_cast<double>(tot_prompt)) : 0.0;
                        char lbuf[256];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench Pi Agent x%zu (%d/%zu ok): agg=%.1f tok/s, max_TTFT=%.0fms, cache=%.1f%%, wall=%.1fs",
                                      n_sess, ok_cnt, n_sess, agg_tps, max_ttft, hit_pct, wall_s);
                        self.metrics_.log("bench", "info", lbuf);
                    }
                }

                if (!cancelled && !pi_err.empty()) {
                    bench_sse_event(sink, "done", ojson{{"status", "failed"}, {"error", pi_err}});
                    sink.done();
                    lease->release();
                    return true;
                }
            }

            if (!cancelled) {
                bench_sse_event(sink, "done", ojson{{"status", "completed"}, {"error", nullptr}});
            }
            sink.done();
            lease->release();
            return true;
        },
        [lease](bool) {
            lease->release();
        });
}

// ============================================================================
// Route Registration
// ============================================================================
void PicoHttpServer::Impl::setup_routes(PicoHttpServer& self) {
    svr.set_payload_max_length(pico_sec::configured_max_body_bytes());
    svr.set_read_timeout(60, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_max_count(100);
    svr.new_task_queue = [&self]() {
        int threads = std::max(16, self.cfg_.max_slots * 4 + 12);
        return new httplib::ThreadPool(static_cast<size_t>(threads), 256);
    };

    // Early pre-routing guard (runs BEFORE httplib allocates/reads req.body):
    // 1) Enforces per-route Content-Length caps immediately with 413 + Connection: close.
    // 2) Enforces API-key auth on non-public body-bearing requests (POST/PUT/PATCH) before
    //    accepting up to 64 MiB of chunked or streaming request payload.
    // Preserves public GET/HEAD (/health, /api/health, WebUI static assets, 404s), OPTIONS,
    // /v1/models auth semantics, and /api/event_logging/batch.
    svr.set_pre_routing_handler([this, &self](const httplib::Request& req, httplib::Response& res) {
        if (req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        const bool may_have_body = (req.method == "POST" || req.method == "PUT" || req.method == "PATCH");
        if (may_have_body) {
            size_t route_cap = pico_sec::configured_max_body_bytes();
            if (req.path.rfind("/api/admin/", 0) == 0 || req.path == "/flush_cache") {
                route_cap = pico_sec::kMaxAdminBodyBytes;
            } else if (req.path == "/api/monitor/clear" || req.path == "/api/pricing" ||
                       req.path == "/api/totals-reset" || req.path == "/api/bench" ||
                       req.path == "/api/event_logging/batch") {
                route_cap = pico_sec::kMaxControlBodyBytes;
            }
            const bool is_anth = (req.path == "/v1/messages" || req.path == "/messages" ||
                                  req.path == "/v1/messages/count_tokens" || req.path == "/messages/count_tokens");
            const bool is_agent = pico_sec::is_agent_cors_route(req.path);

            if (req.has_header("Content-Length")) {
                uint64_t cl = req.get_header_value_u64("Content-Length", 0, 0);
                if (cl > route_cap) {
                    res.set_header("Connection", "close");
                    if (is_anth) {
                        send_anthropic_error(res, 413, "Request payload exceeds route limit", "invalid_request_error");
                    } else if (is_agent) {
                        send_openai_error(res, 413, "Request payload exceeds route limit",
                                          "invalid_request_error", "payload_too_large");
                    } else {
                        pico_sec::send_sec_error(res, 413, "Request payload exceeds route limit",
                                                 self.cfg_.cors_allow_origin,
                                                 "invalid_request_error", "payload_too_large");
                    }
                    return httplib::Server::HandlerResponse::Handled;
                }
            }

            if (req.path != "/api/event_logging/batch") {
                if (!check_auth(self, req, res, is_anth, is_agent)) {
                    res.set_header("Connection", "close");
                    return httplib::Server::HandlerResponse::Handled;
                }
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    const int eff_max_sse = std::clamp(self.cfg_.max_sse_clients > 0
                                           ? self.cfg_.max_sse_clients
                                           : pico_sec::configured_max_sse_clients(),
                                       2, 128);

    // Scoped CORS preflight: agent SDK routes allow cross-origin; WebUI/admin/transcripts stay same-origin.
    svr.Options(R"(.*)", [&self](const httplib::Request& req, httplib::Response& res) {
        if (pico_sec::is_agent_cors_route(req.path)) {
            pico_sec::add_agent_cors_headers(res);
        } else {
            pico_sec::add_security_headers(res, self.cfg_.cors_allow_origin);
        }
        res.status = 204;
    });

    // ---- Confinement-Hardened Static WebUI ----
    svr.Get("/", [this, &self](const httplib::Request&, httplib::Response& res) {
        pico_sec::serve_static_asset_safe(web_root, "index.html", res, self.cfg_.cors_allow_origin);
    });
    svr.Get("/favicon.ico", [this, &self](const httplib::Request&, httplib::Response& res) {
        std::error_code ec;
        if (!web_root.empty() && std::filesystem::exists(web_root / "favicon-32.png", ec)) {
            pico_sec::serve_static_asset_safe(web_root, "favicon-32.png", res, self.cfg_.cors_allow_origin);
        } else {
            pico_sec::serve_static_asset_safe(web_root, "favicon.svg", res, self.cfg_.cors_allow_origin);
        }
    });
    svr.Get("/api-monitor", [this, &self](const httplib::Request&, httplib::Response& res) {
        pico_sec::serve_static_asset_safe(web_root, "monitor.html", res, self.cfg_.cors_allow_origin);
    });
    svr.Get("/monitor", [this, &self](const httplib::Request&, httplib::Response& res) {
        pico_sec::serve_static_asset_safe(web_root, "monitor.html", res, self.cfg_.cors_allow_origin);
    });
    svr.Get(R"(/web/(.+))", [this, &self](const httplib::Request& req, httplib::Response& res) {
        pico_sec::serve_static_asset_safe(web_root, std::filesystem::path(req.matches[1].str()),
                                          res, self.cfg_.cors_allow_origin);
    });
    svr.Get(R"(/fonts/(.+))", [this, &self](const httplib::Request& req, httplib::Response& res) {
        pico_sec::serve_static_asset_safe(web_root, std::filesystem::path("fonts") / req.matches[1].str(),
                                          res, self.cfg_.cors_allow_origin);
    });

    // ---- Health & SGLang / Sparking-Parity Status & Ops ----
    auto handle_health = [this, &self](const httplib::Request&, httplib::Response& res) {
        bool ok = self.runner_.is_alive();
        auto info = self.runner_.info();
        pico_sec::send_sec_json(res, ok ? 200 : 503, ojson{
            {"status", ok ? "ok" : "unavailable"},
            {"engine", "pico-thor"},
            {"version", info.version},
            {"model", self.cfg_.alias},
            {"pp_stage", info.pp_stage},
            {"orthogonal_subspace", info.has_subspace},
            {"subspace_rank", info.subspace_rank},
            {"subspace_layers", info.subspace_layers},
            {"subspace_alpha", info.subspace_alpha},
            {"api_key", key_mgr_.enabled()},
        }, self.cfg_.cors_allow_origin);
    };
    svr.Get("/health", handle_health);
    svr.Get("/api/health", handle_health);

    svr.Get("/health_generate", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        GenRequest gr;
        gr.req_id = "hg_" + random_hex(8);
        gr.api = "internal";
        gr.path = "/health_generate";
        gr.prompt_ids = self.tok_.tokenize_segment("hi", false);
        gr.max_tokens = 1;
        gr.temperature = 0.0f;
        gr.seed = 42;
        auto st = std::make_shared<GenStream>();
        self.runner_.submit(std::move(gr), st);
        int32_t tok = -1;
        GenEndStats end_stats;
        while (st->pop(tok, end_stats, 5000) == GenStream::PopResult::TOKEN) {}
        bool ok = end_stats.error_msg.empty() && end_stats.completion_tokens >= 1;
        send_json(res, ok ? 200 : 503, ojson{
            {"status", ok ? "ok" : "error"},
            {"tokens_generated", end_stats.completion_tokens},
            {"prefill_ms", end_stats.prefill_ms},
        });
    });

    svr.Get("/get_model_info", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        auto info = self.runner_.info();
        send_json(res, 200, ojson{
            {"model_path", self.cfg_.alias},
            {"tokenizer_path", self.cfg_.alias},
            {"served_model_name", self.cfg_.alias},
            {"is_generation", true},
            {"is_multimodal", info.enable_vision},
            {"max_context_length", info.max_context},
            {"max_slots", info.max_slots},
            {"vocab_size", self.tok_.vocab_size()},
            {"dflash2", info.enable_dflash},
            {"orthogonal_subspace", info.has_subspace},
            {"subspace_rank", info.subspace_rank},
            {"subspace_layers", info.subspace_layers},
            {"subspace_alpha", info.subspace_alpha},
            {"kv_dtype", info.kv_dtype},
            {"dense_dtype", info.dense_dtype},
            {"pp_stage", info.pp_stage},
            {"pp_split", info.pp_split},
        });
    });

    svr.Get("/get_server_info", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        auto info = self.runner_.info();
        auto tel = self.runner_.telemetry();
        pico_sec::send_sec_json(res, 200, ojson{
            {"version", info.version},
            {"model_path", self.cfg_.alias},
            {"served_model_name", self.cfg_.alias},
            {"host", self.cfg_.host},
            {"port", self.cfg_.port},
            {"max_slots", info.max_slots},
            {"max_context", info.max_context},
            {"kv_dtype", info.kv_dtype},
            {"dense_dtype", info.dense_dtype},
            {"enable_dflash", info.enable_dflash},
            {"enable_vision", info.enable_vision},
            {"orthogonal_subspace", info.has_subspace},
            {"subspace_rank", info.subspace_rank},
            {"subspace_layers", info.subspace_layers},
            {"subspace_alpha", info.subspace_alpha},
            {"pp_stage", info.pp_stage},
            {"pp_split", info.pp_split},
            {"gpu_name", info.gpu_name},
            {"cuda_version", info.cuda_version},
            {"live_state", tel.live_state},
            {"queued", static_cast<int>(tel.queue.size())},
            {"default_temperature", default_temperature()},
            {"default_presence_penalty", default_presence_penalty()},
            {"default_dry_multiplier", default_dry_multiplier()},
            {"default_dry_base", default_dry_base()},
            {"default_dry_allowed_length", default_dry_allowed_length()},
            {"default_dry_last_n", default_dry_last_n()},
            {"default_reasoning_budget", default_reasoning_budget()},
            {"default_effort_budget_low", default_effort_budget_low()},
            {"default_effort_budget_high", default_effort_budget_high()},
            {"default_effort_budget_xhigh", default_effort_budget_xhigh()},
            {"default_think_loop_guard", default_think_loop_guard()},
        }, self.cfg_.cors_allow_origin);
    });

    svr.Post("/tokenize", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        try {
            ojson body = pico_sec::parse_json_safe(req.body);
            std::string().swap(const_cast<std::string&>(req.body));
            std::vector<int32_t> ids;
            if (body.contains("messages") && body["messages"].is_array()) {
                ojson tools = body.contains("tools") ? body["tools"] : ojson();
                auto rp = render_chat_prompt(self, body["messages"], tools, body);
                ids = std::move(rp.prompt_ids);
            } else {
                std::string text = body.contains("prompt") ? opt_str(body, "prompt") : opt_str(body, "text");
                bool add_sp = opt_bool(body, "add_special_tokens", true);
                ids = self.tok_.tokenize_segment(text, add_sp);
            }
            send_json(res, 200, ojson{
                {"tokens", ids},
                {"count", static_cast<int>(ids.size())},
                {"max_model_len", self.cfg_.max_context},
            });
        } catch (const VisionOverloadedError& e) {
            res.set_header("Retry-After", "5");
            send_openai_error(res, 429, e.what(), "rate_limit_error", "vision_busy");
        } catch (const std::exception& e) {
            send_openai_error(res, 400, e.what());
        }
    });

    svr.Post("/detokenize", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        try {
            ojson body = pico_sec::parse_json_safe(req.body);
            std::string().swap(const_cast<std::string&>(req.body));
            const ojson* arr = nullptr;
            if (body.contains("tokens") && body["tokens"].is_array()) arr = &body["tokens"];
            else if (body.contains("token_ids") && body["token_ids"].is_array()) arr = &body["token_ids"];
            if (!arr) throw std::invalid_argument("missing tokens array");
            if (arr->size() > static_cast<size_t>(self.cfg_.max_context)) {
                throw std::invalid_argument("tokens array exceeds max_context limit");
            }
            const int32_t vsz = self.tok_.vocab_size();
            std::vector<int32_t> ids;
            ids.reserve(arr->size());
            for (const auto& x : *arr) {
                if (!x.is_number_integer()) throw std::invalid_argument("token IDs must be integers");
                int64_t tid = x.get<int64_t>();
                if (tid < 0 || tid >= vsz) throw std::invalid_argument("token ID out of vocab range");
                ids.push_back(static_cast<int32_t>(tid));
            }
            bool skip_sp = opt_bool(body, "skip_special_tokens", false);
            send_json(res, 200, ojson{{"text", self.tok_.decode(ids, skip_sp)}});
        } catch (const std::exception& e) {
            send_openai_error(res, 400, e.what());
        }
    });

    svr.Post("/flush_cache", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!pico_sec::check_flush_cache_post(key_mgr_, req, res, self.cfg_.cors_allow_origin)) return;
        self.runner_.flush_cache();
        self.metrics_.log("srv", "info", "Prefix cache flushed via /flush_cache");
        pico_sec::send_sec_json(res, 200, ojson{{"status", "ok"}, {"flushed", true}},
                                self.cfg_.cors_allow_origin);
    });

    // ---- Metrics (Prometheus text default; Basalt JSON when Accept: application/json or ?format=json) ----
    auto handle_metrics = [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        bool want_json = (req.has_param("format") && req.get_param_value("format") == "json");
        if (!want_json && req.has_header("Accept")) {
            std::string acc = req.get_header_value("Accept");
            if (acc.find("application/json") != std::string::npos &&
                acc.find("text/plain") == std::string::npos) {
                want_json = true;
            }
        }
        if (want_json) {
            pico_sec::send_sec_json(res, 200, self.metrics_.build_basalt_state(self.runner_.telemetry()),
                                    self.cfg_.cors_allow_origin);
            return;
        }
        pico_sec::add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-store");
        res.status = 200;
        res.set_content(self.metrics_.render_prometheus(self.runner_.is_alive()), kPromContentType);
    };
    svr.Get("/metrics", handle_metrics);

    // ---- Web UI State / Slots / Logs / Monitor / Pricing / Admin ----
    auto handle_status = [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        pico_sec::send_sec_json(res, 200, self.metrics_.build_basalt_state(self.runner_.telemetry()),
                                self.cfg_.cors_allow_origin);
    };
    svr.Get("/status", handle_status);
    svr.Get("/v1/status", handle_status);
    svr.Get("/api/state", handle_status);

    svr.Get("/slots", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        pico_sec::send_sec_json(res, 200, self.metrics_.build_slots_json(self.runner_.telemetry()),
                                self.cfg_.cors_allow_origin);
    });

    svr.Get("/api/extra/version", [&self](const httplib::Request&, httplib::Response& res) {
        auto info = self.runner_.info();
        pico_sec::send_sec_json(res, 200,
                                ojson{{"version", info.version}, {"commit", info.commit}, {"engine", "pico-thor"}},
                                self.cfg_.cors_allow_origin);
    });

    svr.Get("/api/state/stream", [this, &self, eff_max_sse](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        auto lease = std::make_shared<pico_sec::SseLease>(active_sse_, eff_max_sse);
        if (!lease->acquired) {
            res.set_header("Retry-After", "2");
            pico_sec::send_sec_error(res, 429, "Too many concurrent SSE streams",
                                     self.cfg_.cors_allow_origin, "rate_limit_error", "sse_limit");
            return;
        }
        pico_sec::add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&self, lease](size_t, httplib::DataSink& sink) -> bool {
                uint64_t seq = 0;
                while (!self.stopping_.load(std::memory_order_acquire)) {
                    ojson st = self.metrics_.build_basalt_state(self.runner_.telemetry());
                    std::string wire = "data: " + json_dump_safe(st) + "\n\n";
                    if (!sse_write(sink, wire)) return false;
                    self.metrics_.wait_state_tick(seq, 1000, self.stopping_);
                }
                sink.done();
                return true;
            },
            [lease](bool) mutable {
                lease.reset();
            });
    });

    svr.Get("/api/logs", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        int64_t after = 0;
        if (req.has_param("after")) {
            after = std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10));
        }
        std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
        pico_sec::send_sec_json(res, 200, self.metrics_.logs_snapshot(after, inst),
                                self.cfg_.cors_allow_origin);
    });

    svr.Get("/api/logs/stream", [this, &self, eff_max_sse](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        auto lease = std::make_shared<pico_sec::SseLease>(active_sse_, eff_max_sse);
        if (!lease->acquired) {
            res.set_header("Retry-After", "2");
            pico_sec::send_sec_error(res, 429, "Too many concurrent SSE streams",
                                     self.cfg_.cors_allow_origin, "rate_limit_error", "sse_limit");
            return;
        }
        int64_t after = 0;
        if (req.has_param("after")) {
            after = std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10));
        }
        std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
        pico_sec::add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&self, lease, after, inst](size_t, httplib::DataSink& sink) mutable -> bool {
                ojson init = self.metrics_.logs_snapshot(after, inst);
                if (!sse_write(sink, "data: " + json_dump_safe(init) + "\n\n")) return false;
                after = init["next"].get<int64_t>();
                inst = init["instance_id"].get<std::string>();
                while (!self.stopping_.load(std::memory_order_acquire)) {
                    ojson batch = self.metrics_.logs_wait_next(after, inst, 2000, self.stopping_);
                    if (self.stopping_.load(std::memory_order_acquire)) break;
                    if (!batch["lines"].empty() || batch["reset"].get<bool>() || batch["dropped"].get<bool>()) {
                        if (!sse_write(sink, "data: " + json_dump_safe(batch) + "\n\n")) return false;
                        after = batch["next"].get<int64_t>();
                    } else {
                        if (!sse_write(sink, ": keepalive\n\n")) return false;
                    }
                }
                sink.done();
                return true;
            },
            [lease](bool) mutable {
                lease.reset();
            });
    });

    svr.Get("/api/monitor", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, false)) return;
        std::string id = req.has_param("id") ? req.get_param_value("id").substr(0, 64) : "";
        ojson snap = self.metrics_.monitor_snapshot(id);
        if (!id.empty() && snap.is_null()) {
            pico_sec::send_sec_error(res, 404, "Request record not found",
                                     self.cfg_.cors_allow_origin, "not_found");
            return;
        }
        pico_sec::send_sec_json(res, 200, snap, self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/monitor/clear", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!pico_sec::check_control_post(key_mgr_, req, res, self.cfg_.cors_allow_origin)) return;
        int remaining = self.metrics_.monitor_clear();
        pico_sec::send_sec_json(res, 200, ojson{{"cleared", true}, {"remaining", remaining}},
                                self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/pricing", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!pico_sec::check_control_post(key_mgr_, req, res, self.cfg_.cors_allow_origin)) return;
        try {
            ojson body = pico_sec::parse_json_safe(req.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            auto read_num = [&](const char* k, double def) -> double {
                auto it = body.find(k);
                if (it == body.end() || it->is_null()) return def;
                if (!it->is_number()) throw std::invalid_argument(std::string("field must be numeric: ") + k);
                double v = it->get<double>();
                if (!std::isfinite(v) || v < 0.0 || v > 1e6) {
                    throw std::invalid_argument(std::string("field out of range [0, 1e6]: ") + k);
                }
                return v;
            };
            double pin = read_num("cost_input_per_million", 0.0);
            double pout = read_num("cost_output_per_million", 0.0);
            std::optional<double> cw, ch;
            if (body.contains("cost_cache_write_per_million") && !body["cost_cache_write_per_million"].is_null()) {
                cw = read_num("cost_cache_write_per_million", pin);
            }
            if (body.contains("cost_cache_hit_per_million") && !body["cost_cache_hit_per_million"].is_null()) {
                ch = read_num("cost_cache_hit_per_million", pin);
            }
            self.metrics_.set_pricing(pin, pout, cw, ch);
            pico_sec::send_sec_json(res, 200, ojson{{"ok", true}}, self.cfg_.cors_allow_origin);
        } catch (const std::exception& e) {
            pico_sec::send_sec_error(res, 400, e.what(), self.cfg_.cors_allow_origin);
        }
    });

    svr.Post("/api/totals-reset", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!pico_sec::check_control_post(key_mgr_, req, res, self.cfg_.cors_allow_origin)) return;
        self.metrics_.reset_totals();
        pico_sec::send_sec_json(res, 200, ojson{{"ok", true}}, self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/bench", [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_api_bench(self, req, res);
    });

    // ---- Live Zero-Restart API Endpoint & Password Management (Sparking Parity) ----
    svr.Get("/api/admin/api-info", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!pico_sec::check_admin_req(key_mgr_, req, res, self.cfg_.cors_allow_origin, false)) return;
        auto info = self.runner_.info();
        const std::string cur_key = key_mgr_.current_key();
        pico_sec::send_sec_json(res, 200, ojson{
            {"engine", "pico-thor"},
            {"version", info.version},
            {"model", self.cfg_.alias},
            {"api_key", cur_key},
            {"api_key_enabled", !cur_key.empty()},
            {"editable", key_mgr_.editable()},
            {"pd_policy", ojson{{"supported", false}, {"editable", false}}},
            {"protocols", ojson::array({"openai_chat", "openai_completions", "openai_responses",
                                        "anthropic_messages", "sglang_ops"})},
        }, self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/admin/api-key", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!pico_sec::check_admin_req(key_mgr_, req, res, self.cfg_.cors_allow_origin, true)) return;
        try {
            ojson body = pico_sec::parse_json_safe(req.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            std::string next_key;
            if (body.value("action", "") == "rotate") {
                next_key = "sk-pico-" + pico_sec::sec_random_hex(32);
            } else if (body.contains("api_key") && body["api_key"].is_string()) {
                next_key = pico_sec::trim_ascii(body["api_key"].get<std::string>());
            } else {
                throw std::invalid_argument("provide {\"api_key\":\"...\"} or {\"action\":\"rotate\"}");
            }
            std::string err;
            if (!key_mgr_.update_live_and_persist(next_key, err)) {
                pico_sec::send_sec_error(res, 400, err, self.cfg_.cors_allow_origin);
                return;
            }
            self.metrics_.set_api_key_enabled(!next_key.empty());
            self.metrics_.log("srv", "info", "API key updated atomically and hot-reloaded live");
            pico_sec::send_sec_json(res, 200, ojson{
                {"ok", true},
                {"api_key", next_key},
                {"api_key_enabled", true},
            }, self.cfg_.cors_allow_origin);
        } catch (const std::exception& e) {
            pico_sec::send_sec_error(res, 400, e.what(), self.cfg_.cors_allow_origin);
        }
    });

    // ---- Claude Code Connection-Warming & Telemetry Probes ----
    // cpp-httplib automatically routes HEAD requests to Get handlers (stripping response body).
    svr.Get("/api/hello", [](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, ojson{{"status", "ok"}});
    });
    svr.Post("/api/event_logging/batch", [](const httplib::Request&, httplib::Response& res) {
        add_cors_headers(res);
        res.status = 200;
    });

    // ---- OpenAI / Anthropic Models ----
    auto make_model_obj = [&self](const std::string& id) {
        auto info = self.runner_.info();
        return ojson{
            {"id", id},
            {"display_name", id},
            {"description", "Qwen4-35B-A3B-NVFP4 on NVIDIA DRIVE Thor (pico-thor, 262K ctx, tools, vision, reasoning)"},
            {"object", "model"},
            {"created", 1740000000},
            {"owned_by", "pico-thor"},
            {"max_model_len", info.max_context},
            {"root", self.cfg_.alias},
            {"capabilities", ojson{
                {"vision", info.enable_vision},
                {"tools", true},
                {"reasoning", true},
            }},
        };
    };

    auto handle_models_list = [this, &self, make_model_obj](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        send_json(res, 200, ojson{
            {"object", "list"},
            {"data", ojson::array({make_model_obj(self.cfg_.alias)})},
        });
    };
    auto handle_model_one = [this, &self, make_model_obj](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        std::string id = req.matches[1].str();
        send_json(res, 200, make_model_obj(id.empty() ? self.cfg_.alias : id));
    };
    svr.Get("/v1/models", handle_models_list);
    svr.Get("/models", handle_models_list);
    svr.Get(R"(/v1/models/(.+))", handle_model_one);
    svr.Get(R"(/models/(.+))", handle_model_one);

    // ---- Token Counting Endpoints ----
    auto handle_anth_count = [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, true, true)) return;
        try {
            ojson body = pico_sec::parse_json_safe(req.body);
            std::string().swap(const_cast<std::string&>(req.body));
            auto [msgs, tools] = anthropic_to_openai_messages(body);
            int32_t n = count_chat_tokens(self, msgs, tools, body);
            self.metrics_.record_token_count_request("/v1/messages/count_tokens");
            send_json(res, 200, ojson{{"input_tokens", n}});
        } catch (const VisionOverloadedError& e) {
            self.metrics_.record_non_inference_error("/v1/messages/count_tokens", "rate_limit_error");
            res.set_header("Retry-After", "5");
            send_anthropic_error(res, 429, e.what(), "rate_limit_error");
        } catch (const VisionInputError& e) {
            self.metrics_.record_non_inference_error("/v1/messages/count_tokens", "invalid_image");
            send_anthropic_error(res, 400, e.what());
        } catch (const std::exception& e) {
            self.metrics_.record_non_inference_error("/v1/messages/count_tokens", "invalid_json");
            send_anthropic_error(res, 400, e.what());
        }
    };
    svr.Post("/v1/messages/count_tokens", handle_anth_count);
    svr.Post("/messages/count_tokens", handle_anth_count);

    auto handle_resp_count = [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res, false, true)) return;
        try {
            ojson body = pico_sec::parse_json_safe(req.body);
            std::string().swap(const_cast<std::string&>(req.body));
            auto [msgs, tools] = responses_input_to_openai_messages(body);
            int32_t n = count_chat_tokens(self, msgs, tools, body);
            self.metrics_.record_token_count_request("/v1/responses/input_tokens");
            send_json(res, 200, ojson{{"object", "response.input_tokens"}, {"input_tokens", n}});
        } catch (const VisionOverloadedError& e) {
            self.metrics_.record_non_inference_error("/v1/responses/input_tokens", "rate_limit_error");
            res.set_header("Retry-After", "5");
            send_openai_error(res, 429, e.what(), "rate_limit_error", "vision_busy");
        } catch (const VisionInputError& e) {
            self.metrics_.record_non_inference_error("/v1/responses/input_tokens", "invalid_image");
            send_openai_error(res, 400, e.what(), "invalid_request_error", "invalid_image");
        } catch (const std::exception& e) {
            self.metrics_.record_non_inference_error("/v1/responses/input_tokens", "invalid_json");
            send_openai_error(res, 400, e.what());
        }
    };
    svr.Post("/v1/responses/input_tokens", handle_resp_count);
    svr.Post("/responses/input_tokens", handle_resp_count);

    // ---- Inference Endpoints (both /v1/* and rootless SDK aliases) ----
    auto on_chat = [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_openai_chat(self, req, res);
    };
    auto on_cmpl = [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_openai_completions(self, req, res);
    };
    auto on_anth = [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_anthropic_messages(self, req, res);
    };
    auto on_resp = [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_openai_responses(self, req, res);
    };
    svr.Post("/v1/chat/completions", on_chat);
    svr.Post("/chat/completions", on_chat);
    svr.Post("/v1/completions", on_cmpl);
    svr.Post("/completions", on_cmpl);
    svr.Post("/v1/messages", on_anth);
    svr.Post("/messages", on_anth);
    svr.Post("/v1/responses", on_resp);
    svr.Post("/responses", on_resp);
}

// ============================================================================
// PicoHttpServer Lifecycle
// ============================================================================
PicoHttpServer::PicoHttpServer(EngineRunner& runner, HttpServerConfig cfg)
    : runner_(runner),
      cfg_(std::move(cfg)),
      metrics_(runner.info(), !cfg_.api_key.empty() || !cfg_.api_key_file.empty()),
      impl_(std::make_unique<Impl>()) {
    impl_->key_mgr_.configure(cfg_.api_key, cfg_.api_key_file);
    metrics_.set_api_key_enabled(impl_->key_mgr_.enabled());
    tok_.load(cfg_.model_dir);
    tok_class_tbl_.init(tok_.vocab_size());
    for (int32_t tid = 0; tid < tok_.vocab_size(); ++tid) {
        tok_class_tbl_.classify_token(tid, tok_.decode_token_bytes(tid), tok_.is_special_id(tid));
    }
    runner_.set_token_class_table(&tok_class_tbl_);

    // Resolve web_dir: try explicit path, then ./web, then binary-adjacent ../web
    std::error_code ec;
    std::filesystem::path wd(cfg_.web_dir);
    if (!std::filesystem::exists(wd / "index.html", ec) && std::filesystem::exists("web/index.html", ec)) {
        wd = "web";
    }
    if (std::filesystem::exists(wd / "index.html", ec)) {
        impl_->web_root = std::filesystem::weakly_canonical(wd, ec);
    } else {
        impl_->web_root = wd;
    }
    impl_->setup_routes(*this);
}

PicoHttpServer::~PicoHttpServer() {
    stop();
}

int PicoHttpServer::run() {
    metrics_.start_sampler(&runner_);
    metrics_.log("srv", "info",
                 "Serving '" + cfg_.alias + "' on http://" + cfg_.host + ":" + std::to_string(cfg_.port) +
                 " (pure C++20 in-process, max_slots=" + std::to_string(cfg_.max_slots) +
                 ", max_context=" + std::to_string(cfg_.max_context) +
                 ", auth=" + (impl_->key_mgr_.enabled() ? "enabled" : "open") + ")");
    bool ok = impl_->svr.listen(cfg_.host, cfg_.port);
    metrics_.stop_sampler();
    return ok ? 0 : 1;
}

int PicoHttpServer::start_async() {
    metrics_.start_sampler(&runner_);
    int bound_port = cfg_.port;
    if (cfg_.port == 0) {
        bound_port = impl_->svr.bind_to_any_port(cfg_.host);
        if (bound_port <= 0) return -1;
        impl_->srv_thread = std::thread([this]() { impl_->svr.listen_after_bind(); });
    } else {
        if (!impl_->svr.bind_to_port(cfg_.host, cfg_.port)) return -1;
        impl_->srv_thread = std::thread([this]() { impl_->svr.listen_after_bind(); });
    }
    while (!impl_->svr.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return bound_port;
}

void PicoHttpServer::stop() {
    std::lock_guard<std::mutex> lk(stop_mu_);
    stopping_.store(true, std::memory_order_release);
    if (impl_) {
        impl_->svr.stop();
        if (impl_->srv_thread.joinable()) impl_->srv_thread.join();
    }
    metrics_.stop_sampler();
}

}  // namespace pico_http
