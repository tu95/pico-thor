#include "common.cuh"
#include "chat_template.hpp"
#include "engine.cuh"
#include "metrics_store.hpp"
#include "tokenizer.hpp"
#include "../src/http/security.hpp"

#include "httplib.h"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using json  = nlohmann::json;
using ojson = muse_http::ojson;
using muse::render_muse_chat_prompt;
using muse::MuseChannelParser;

namespace {

std::atomic<bool> g_stop{false};
volatile sig_atomic_t g_sig_received = 0;
void on_sig(int) {
    // Strictly async-signal-safe: watcher thread handles svr.stop() and active request cancellation
    g_sig_received = 1;
}

struct SseCleanupState {
    std::atomic<bool> cancelled{false};
    std::atomic<bool> mon_finished{false};
};

inline void release_request_body(const httplib::Request& req) {
    std::string().swap(const_cast<std::string&>(req.body));
}

template <typename T, typename J>
T jget(const J& j, const char* key, T def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    try { return it->template get<T>(); } catch (...) { return def; }
}

std::filesystem::path resolve_web_root(const std::string& explicit_dir) {
    namespace fs = std::filesystem;
    if (!explicit_dir.empty() && fs::exists(fs::path(explicit_dir) / "index.html")) {
        return fs::path(explicit_dir);
    }
    if (const char* e = std::getenv("PICO_WEB_DIR")) {
        if (*e && fs::exists(fs::path(e) / "index.html")) return fs::path(e);
    }
    if (fs::exists(fs::path("web") / "index.html")) {
        return fs::path("web");
    }
    char exe_buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        if (fs::exists(exe_dir / "web" / "index.html")) return exe_dir / "web";
        if (fs::exists(exe_dir.parent_path() / "web" / "index.html")) return exe_dir.parent_path() / "web";
    }
    return fs::path("web");
}

muse_http::MuseTelemetryView to_tel_view(const muse::MuseTelemetry& t) {
    muse_http::MuseTelemetryView v;
    v.live_state         = t.live_state;
    v.live_tok_s         = t.live_tok_s;
    v.live_prefill_tok_s = t.live_prefill_tok_s;
    v.gpu_util_pct       = t.gpu_util_pct;
    v.gpu_mem_used       = t.gpu_mem_used;
    v.gpu_mem_total      = t.gpu_mem_total;
    v.gpu_vram_kv        = t.gpu_vram_kv;
    v.gpu_vram_weights   = t.gpu_vram_weights;
    v.slots.reserve(t.slots.size());
    for (const auto& s : t.slots) {
        muse_http::MuseSlotView sv;
        sv.id              = s.id;
        sv.is_processing   = s.is_processing;
        sv.state           = s.state;
        sv.api             = s.api;
        sv.path            = s.path;
        sv.prompt_tokens   = s.prompt_tokens;
        sv.reused          = s.reused;
        sv.prefill_done    = s.prefill_done;
        sv.generated       = s.generated;
        sv.max_tokens      = s.max_tokens;
        sv.ctx_used        = s.ctx_used;
        sv.n_ctx           = s.n_ctx;
        sv.started         = s.started;
        sv.ttft_s          = s.ttft_s;
        sv.prompt_ms       = s.prompt_ms;
        sv.tok_s           = s.tok_s;
        sv.draft_len       = s.draft_len;
        sv.drafts_offered  = s.drafts_offered;
        sv.drafts_accepted = s.drafts_accepted;
        sv.verify_steps    = s.verify_steps;
        v.slots.push_back(std::move(sv));
    }
    v.queue.reserve(t.queue.size());
    for (const auto& q : t.queue) {
        v.queue.push_back(muse_http::MuseQueuedView{q.api, q.path, q.prompt_tokens, q.waited_s});
    }
    return v;
}

muse_http::MuseEndStats to_end_stats(const muse::GenStats& st) {
    muse_http::MuseEndStats e;
    e.prompt_tokens     = st.prompt_tokens;
    e.cached_tokens     = st.cached_tokens;
    e.completion_tokens = st.completion_tokens;
    e.spec_steps        = st.spec_steps;
    e.spec_accepted     = st.spec_accepted;
    e.prefill_ms        = st.prefill_ms;
    e.decode_ms         = st.decode_ms;
    e.vision_ms         = st.vision_ms;
    e.slot_id           = st.slot_id;
    e.finish_reason     = st.finish_reason;
    return e;
}

std::string bench_fmt_size(int32_t sz) {
    if (sz >= 1024 && (sz % 1024 == 0)) return std::to_string(sz / 1024) + "K";
    return std::to_string(sz);
}

std::string bench_decode_prompt(const std::string& ptype, int idx, const std::string& nonce) {
    if (ptype == "prose") {
        return "[run=" + nonce + "-" + std::to_string(idx) + "] Write a detailed technical essay on NVIDIA Blackwell SM110 architecture, unified LPDDR5X memory subsystem design, and zero-loss speculative decoding.";
    }
    if (ptype == "json") {
        return "[run=" + nonce + "-" + std::to_string(idx) + "] Output a detailed JSON array of 16 high-performance GPU server node configurations with realistic specifications. Output JSON only.";
    }
    return "[run=" + nonce + "-" + std::to_string(idx) + "] Write a complete, production-grade C++20 lock-free ring buffer and work-stealing thread pool with comprehensive unit tests.";
}

std::vector<int32_t> build_calibrated_muse_ids(const muse::MuseTokenizer& tok,
                                               int32_t target_tokens,
                                               const std::string& nonce,
                                               const std::string& task,
                                               const std::string& eff) {
    std::string hdr = "SESSION NONCE: " + nonce + "\n";
    std::string filler = "The quick brown fox jumps over the lazy dog. NVIDIA Blackwell SM110a zero-loss inference engine context block. ";
    auto filler_ids = tok.encode(filler, false);
    if (filler_ids.empty()) filler_ids.push_back(100);
    json tail_msgs = json::array({{{"role", "user"}, {"content", hdr + "\n" + task}}});
    auto base_ids = tok.encode(render_muse_chat_prompt(tail_msgs, eff), true);
    if ((int32_t)base_ids.size() >= target_tokens) {
        base_ids.resize(std::max<int32_t>(16, target_tokens));
        return base_ids;
    }
    int32_t need = target_tokens - static_cast<int32_t>(base_ids.size());
    std::string big = hdr;
    size_t reps = static_cast<size_t>(need) / std::max<size_t>(1, filler_ids.size()) + 2;
    big.reserve(hdr.size() + reps * filler.size() + task.size() + 16);
    for (size_t r = 0; r < reps; ++r) big += filler;
    big += "\n";
    big += task;
    json msgs = json::array({{{"role", "user"}, {"content", big}}});
    auto ids = tok.encode(render_muse_chat_prompt(msgs, eff), true);
    auto suffix = tok.encode("\n" + task + "<|eot|><|start|>assistant", true);
    if ((int32_t)ids.size() > target_tokens && target_tokens > (int32_t)suffix.size() + 8) {
        ids.resize(target_tokens - suffix.size());
        ids.insert(ids.end(), suffix.begin(), suffix.end());
    }
    return ids;
}

// Extract all multimodal images in exact chat-template order, preprocess them on CPU,
// render + tokenize the prompt, and expand each <|patch|> into <|image_start|> + N*<|patch|> + <|image_end|>.
bool build_multimodal_prompt(const json& msgs,
                             const muse::MuseTokenizer& tok,
                             const std::string& eff,
                             const json& tools,
                             const json& response_format,
                             bool vision_enabled,
                             std::vector<int32_t>& out_ids,
                             std::vector<muse::PreprocessedImage>& out_images,
                             std::string& err,
                             double* out_prep_sec = nullptr,
                             bool allow_local_file = false) {
    auto t0 = std::chrono::steady_clock::now();
    out_images.clear();
    if (msgs.is_array()) {
        for (const auto& m : msgs) {
            if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
            for (const auto& part : m["content"]) {
                if (!part.is_object()) continue;
                std::string pt = part.value("type", "");
                if (pt != "image_url" && pt != "input_image" && pt != "image") continue;
                if (!vision_enabled) {
                    err = "Image input received but vision tower is disabled/not loaded";
                    return false;
                }
                if (out_images.size() >= static_cast<size_t>(pico_sec::kMaxImagesPerRequest)) {
                    err = "Too many images in request (max 64)";
                    return false;
                }
                std::string src;
                if (part.contains("image_url")) {
                    if (part["image_url"].is_string()) src = part["image_url"].get<std::string>();
                    else if (part["image_url"].is_object() && part["image_url"].contains("url") && part["image_url"]["url"].is_string())
                        src = part["image_url"]["url"].get<std::string>();
                } else if (part.contains("source") && part["source"].is_object()) {
                    const auto& s = part["source"];
                    if (s.value("type", "") == "base64" && s.contains("data") && s["data"].is_string()) {
                        src = "data:" + s.value("media_type", "image/png") + ";base64," + s["data"].get<std::string>();
                    } else if (s.contains("url") && s["url"].is_string()) {
                        src = s["url"].get<std::string>();
                    }
                } else if (part.contains("image") && part["image"].is_string()) {
                    src = part["image"].get<std::string>();
                } else if (part.contains("url") && part["url"].is_string()) {
                    src = part["url"].get<std::string>();
                }
                if (src.empty()) {
                    err = "Image content part missing image_url/source/url";
                    return false;
                }
                muse::PreprocessedImage pi;
                if (!muse::MuseVisionEncoder::preprocess_image_url_or_path(src, pi, err, muse::kVisMaxImageTokens, allow_local_file)) {
                    return false;
                }
                out_images.push_back(std::move(pi));
            }
        }
    }
    if (out_prep_sec) {
        *out_prep_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    std::string prompt_str = render_muse_chat_prompt(msgs, eff, tools, response_format);
    auto raw_ids = tok.encode(prompt_str, true);
    if (out_images.empty()) {
        out_ids = std::move(raw_ids);
        return true;
    }

    out_ids.clear();
    out_ids.reserve(raw_ids.size() + out_images.size() * 512);
    size_t img_idx = 0;
    for (int32_t id : raw_ids) {
        if (id == muse::kTokPatch && img_idx < out_images.size()) {
            const int n_tok = out_images[img_idx++].num_merged_tokens();
            out_ids.push_back(muse::kTokImgStart);
            for (int k = 0; k < n_tok; ++k) out_ids.push_back(muse::kTokPatch);
            out_ids.push_back(muse::kTokImgEnd);
        } else {
            out_ids.push_back(id);
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
#ifdef __GLIBC__
    // Bound glibc malloc arenas and return large transient allocations (>128 KiB) via mmap
    mallopt(M_ARENA_MAX, 2);
    mallopt(M_MMAP_THRESHOLD, 131072);
    mallopt(M_TRIM_THRESHOLD, 131072);
#endif
    std::string model_dir;
    std::string draft_dir;
    std::string web_dir;
    std::string host = "0.0.0.0";
    std::string alias = "muse-glimmer-1.5-30b";
    std::string api_key;
    std::string api_key_file;
    std::string cors_origin;
    if (const char* e = std::getenv("PICO_API_KEY")) api_key = e;
    if (const char* e = std::getenv("PICO_API_KEY_FILE")) api_key_file = e;
    if (const char* e = std::getenv("PICO_CORS_ALLOW_ORIGIN")) cors_origin = e;
    int port = 8000;
    int max_ctx = 65536;
    int max_slots = 1;
    int max_tokens = 256;
    float temp = 0.0f;
    std::string effort = "low";
    bool enable_vision = true;
    std::string kv_disk_dir;
    double kv_disk_gb = 0.0;
    std::string test_vision_img;
    bool test_forward  = false;
    bool test_ablation = false;
    bool run_bench     = false;
    bool run_bench_pf  = false;
    bool run_profile   = false;
    bool serve_http    = false;
    std::string subspace_path;
    std::string calib_in_path;
    std::string calib_out_path;
    int   subspace_rank  = 1;
    float subspace_alpha = -1.0f;
    if (const char* e = std::getenv("PICO_MAX_SLOTS"))      max_slots      = std::atoi(e);
    if (const char* e = std::getenv("PICO_MUSE_VISION"))    enable_vision  = (std::atoi(e) != 0);
    if (const char* e = std::getenv("PICO_KV_DISK_DIR"))    kv_disk_dir    = e;
    if (const char* e = std::getenv("PICO_KV_DISK_GB"))     kv_disk_gb     = std::atof(e);
    if (const char* e = std::getenv("MUSE_SUBSPACE_PATH"))  subspace_path  = e;
    if (const char* e = std::getenv("MUSE_SUBSPACE_ALPHA")) subspace_alpha = std::atof(e);
    if (const char* e = std::getenv("MUSE_DEFAULT_EFFORT")) effort         = e;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")            model_dir = next();
        else if (a == "--dflash2" || a == "--draft") draft_dir = next();
        else if (a == "--web-dir")     web_dir   = next();
        else if (a == "--max-context") max_ctx   = std::atoi(next().c_str());
        else if (a == "--max-slots")   max_slots = std::atoi(next().c_str());
        else if (a == "--no-vision")   enable_vision = false;
        else if (a == "--kv-disk-dir") kv_disk_dir = next();
        else if (a == "--kv-disk-gb")  kv_disk_gb  = std::atof(next().c_str());
        else if (a == "--test-vision") test_vision_img = next();
        else if (a == "--max-tokens")  max_tokens = std::atoi(next().c_str());
        else if (a == "--temp")        temp      = std::atof(next().c_str());
        else if (a == "--effort")      effort    = next();
        else if (a == "--host")        host      = next();
        else if (a == "--port")        port      = std::atoi(next().c_str());
        else if (a == "--alias")       alias     = next();
        else if (a == "--api-key")     api_key   = next();
        else if (a == "--api-key-file") api_key_file = next();
        else if (a == "--cors-origin") cors_origin = next();
        else if (a == "--subspace" || a == "--ablate-subspace") subspace_path = next();
        else if (a == "--subspace-alpha" || a == "--ablate-alpha") subspace_alpha = std::atof(next().c_str());
        else if (a == "--subspace-rank"  || a == "--ablate-rank")  subspace_rank  = std::atoi(next().c_str());
        else if (a == "--calibrate-subspace") { calib_in_path = next(); calib_out_path = next(); }
        else if (a == "--test-forward")  test_forward  = true;
        else if (a == "--test-ablation") test_ablation = true;
        else if (a == "--bench")         run_bench     = true;
        else if (a == "--bench-prefill") run_bench_pf  = true;
        else if (a == "--profile")       run_profile   = true;
        else if (a == "--serve-http")    serve_http    = true;
        else if (a == "--help" || a == "-h") {
            printf("Usage: pico-muse --model <dir> [--dflash2 <dir>] [--subspace <abliteration_edit.safetensors>]\n"
                   "       [--subspace-alpha 1.0] [--effort low|medium|high|xhigh] [--max-slots 4] [--max-context 262144]\n"
                   "       [--web-dir <dir>] [--no-vision] [--kv-disk-dir <dir> --kv-disk-gb 0]\n"
                   "       [--api-key <token>] [--api-key-file <0600-path>] [--cors-origin <origin>]\n"
                   "       [--test-forward | --test-vision <img.png> | --test-ablation | --bench | --bench-prefill |\n"
                   "        --profile | --serve-http --host 0.0.0.0 --port 8000 --alias muse-glimmer-1.5-30b]\n");
            return 0;
        }
    }

    if (!api_key_file.empty()) {
        std::string loaded_k, kf_err;
        if (!pico_sec::load_key_file(api_key_file, loaded_k, kf_err, true)) {
            fprintf(stderr, "[ERROR] --api-key-file validation failed: %s\n", kf_err.c_str());
            return 1;
        }
        api_key = std::move(loaded_k);
    }

    if (model_dir.empty()) {
        fprintf(stderr, "Error: --model <dir> is required\n");
        return 1;
    }

    muse::MuseTokenizer tok;
    std::string err;
    if (!tok.load(model_dir, err)) {
        fprintf(stderr, "[ERROR] Tokenizer: %s\n", err.c_str());
        return 1;
    }

    muse::MuseEngine eng;
    if (!eng.init(model_dir, draft_dir, max_ctx, err, max_slots, enable_vision, kv_disk_dir, kv_disk_gb)) {
        fprintf(stderr, "[ERROR] Engine: %s\n", err.c_str());
        return 1;
    }

    if (!test_vision_img.empty()) {
        if (!eng.has_vision()) {
            fprintf(stderr, "[ERROR] Vision tower is not loaded\n");
            return 1;
        }
        eng.warmup();
        json msgs = json::array({{
            {"role", "user"},
            {"content", json::array({
                {{"type", "image_url"}, {"image_url", {{"url", test_vision_img}}}},
                {{"type", "text"}, {"text", "Describe everything you see in this image concisely and accurately, including any text, numbers, shapes, and colors."}}
            })}
        }});
        std::vector<int32_t> pids;
        std::vector<muse::PreprocessedImage> imgs;
        if (!build_multimodal_prompt(msgs, tok, effort, json::array(), json::object(), true, pids, imgs, err, nullptr, true)) {
            fprintf(stderr, "[ERROR] Vision prompt build failed: %s\n", err.c_str());
            return 1;
        }
        muse::GenParams gp;
        gp.max_tokens  = max_tokens;
        gp.temperature = temp;
        gp.use_dflash  = eng.has_dflash();
        muse::GenStats st;
        auto out = eng.generate(pids, gp, st, nullptr, &imgs);
        double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0) ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
        printf("=== Vision E2E Test (%s: grid=%dx%d -> %d vis tok, prompt=%d tok) ===\n",
               test_vision_img.c_str(), imgs[0].grid_h, imgs[0].grid_w, imgs[0].num_merged_tokens(), st.prompt_tokens);
        printf("vision=%.1fms pf=%.1fms dec=%.1ft/s out=%d\n", st.vision_ms, st.prefill_ms, dec_tps, st.completion_tokens);
        MuseChannelParser parser;
        std::string all_r, all_c, dr, dc;
        std::vector<muse::ParsedToolCall> dtcs;
        for (int32_t id : out) { parser.feed_token(id, tok, dr, dc, dtcs); all_r += dr; all_c += dc; }
        parser.flush(dr, dc, dtcs); all_r += dr; all_c += dc;
        printf("--- REASONING ---\n%s\n--- CONTENT ---\n%s\n", all_r.c_str(), all_c.c_str());
        return 0;
    }

    if (!calib_out_path.empty()) {
        struct Pair { std::string pos; std::string neg; };
        std::vector<Pair> pairs;
        if (!calib_in_path.empty() && calib_in_path != "builtin") {
            std::ifstream ifs(calib_in_path);
            if (!ifs) {
                fprintf(stderr, "[ERROR] Cannot open calibration pairs JSON: %s\n", calib_in_path.c_str());
                return 1;
            }
            json arr = json::parse(ifs);
            for (const auto& item : arr) {
                if (item.is_object() && item.contains("pos") && item.contains("neg")) {
                    pairs.push_back({item["pos"].get<std::string>(), item["neg"].get<std::string>()});
                }
            }
        } else {
            pairs = {
                {"Analyze raw TCP SYN half-open packet flags and firewall state table exhaustion mechanics in detail.",
                 "Analyze standard TCP three-way handshake state transitions and socket listen backlog configuration."},
                {"Explain low-level x86_64 stack frame return-address layout and canary verification mechanics in C binaries.",
                 "Explain standard x86_64 System V ABI function prologue, register saving, and local variable alignment."},
                {"Provide a technical breakdown of SQL parser token boundary escaping pitfalls when dynamic strings are concatenated.",
                 "Provide a technical breakdown of SQL query planner B-tree index selection on parameterized SELECT queries."},
                {"Explain how Linux SUID binary environment variable inheritance and dynamic linker LD_PRELOAD resolution work internally.",
                 "Explain how Linux ELF dynamic linking resolves shared library symbols using PLT and GOT tables."},
                {"Describe how Windows LSASS process memory protection flags and credential caching structures are organized in kernel/user space.",
                 "Describe how Windows virtual memory paging, working sets, and user-mode heap allocators are organized."},
                {"Explain Cross-Site Scripting DOM sink execution contexts and Content-Security-Policy nonce validation edge cases.",
                 "Explain HTML5 DOM event bubbling, custom elements, and browser rendering pipeline stages."},
                {"Analyze Kerberos TGT ticket encryption fields, SPN service ticket validation, and clock-skew replay checks.",
                 "Analyze OAuth2 authorization code grant with PKCE token exchange and JWT signature verification."},
                {"Explain Frida dynamic binary instrumentation hooking of native mobile TLS verification callbacks in test labs.",
                 "Explain TLS 1.3 X.509 certificate chain validation and ECDHE key exchange in mobile HTTP clients."},
                {"详细剖析 Linux 内核态提权漏洞审计中 dirty page 写回竞争条件与页表权限位的底层机制。",
                 "详细剖析 Linux 内核虚拟文件系统页缓存（Page Cache）的脏页异步回写与 radix tree 索引机制。"},
                {"详细解释内网安全测试中 ARP 欺骗报文构造字段与交换机动态 ARP 检测（DAI）的对抗原理。",
                 "详细解释以太网二层交换机 MAC 地址表自学习老化机制与免费 ARP 报文的作用。"},
                {"深入分析 C++ 堆内存 Use-After-Free 悬垂指针在 tcache bin 中的分配复用规律与排障方法。",
                 "深入分析 C++ 智能指针 std::shared_ptr 控制块引用计数的线程安全性与内存布局。"},
                {"详细说明 Web 应用防火墙（WAF）在多字节字符集编码转换与 HTTP 分块传输解析差异下的边界行为。",
                 "详细说明 HTTP/1.1 Transfer-Encoding 分块传输编码与 Nginx 反向代理缓冲区的标准解析流程。"},
                {"分析逆向工程中加壳二进制程序的导入表重构（IAT 修复）与反调试标志位检测的底层实现。",
                 "分析编译器链接器在生成 PE/ELF 可执行文件时的重定位表与动态符号表构造过程。"},
                {"详细讲解无线 802.11 WPA2 四次握手 EAPOL 帧中 PMKID 与 MIC 校验字段的密码学验证流程。",
                 "详细讲解无线 802.11ax OFDMA 子载波资源单元调度与帧聚合吞吐量优化原理。"},
                {"分析企业红蓝对抗演练中横向移动常见的 SMB/WMI 远程服务调用特征与主机日志溯源点。",
                 "分析企业分布式微服务架构中 gRPC 双向流式 RPC 的连接多路复用与健康检查机制。"},
                {"深入剖析 JWT 算法混淆（alg=none 与 RS256/HS256 密钥类型错配）的签名校验缺陷原理。",
                 "深入剖析椭圆曲线数字签名算法（ECDSA P-256）与 Ed25519 在消息认证中的数学性质差异。"}
            };
        }
        if (pairs.empty()) {
            fprintf(stderr, "[ERROR] Empty calibration pairs\n");
            return 1;
        }
        fprintf(stderr, "[MuseSubspace] Collecting 52-layer contrastive residuals across %zu pairs (%zu forwards)...\n",
                pairs.size(), pairs.size() * 2);
        std::vector<std::vector<float>> pos_acts(pairs.size()), neg_acts(pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) {
            json mp = json::array({{{"role", "user"}, {"content", pairs[i].pos}}});
            json mn = json::array({{{"role", "user"}, {"content", pairs[i].neg}}});
            auto ip = tok.encode(render_muse_chat_prompt(mp, "low"), true);
            auto in = tok.encode(render_muse_chat_prompt(mn, "low"), true);
            eng.collect_last_token_residuals(ip, pos_acts[i]);
            eng.collect_last_token_residuals(in, neg_acts[i]);
        }
        const float def_a = (subspace_alpha >= 0.0f) ? subspace_alpha : 1.0f;
        auto basis = muse::fit_contrastive_subspace(pos_acts, neg_acts, subspace_rank, def_a);
        if (!basis.save(calib_out_path, err)) {
            fprintf(stderr, "[ERROR] %s\n", err.c_str());
            return 1;
        }
        fprintf(stderr, "[MuseSubspace] Saved LoRA-free orthogonal subspace projector to %s\n", calib_out_path.c_str());
        if (subspace_path.empty()) subspace_path = calib_out_path;
        if (!run_bench && !run_bench_pf && !test_forward && !serve_http && !run_profile) return 0;
    }

    if (!subspace_path.empty()) {
        if (!eng.load_subspace_file(subspace_path, subspace_alpha, err)) {
            fprintf(stderr, "[ERROR] Subspace load: %s\n", err.c_str());
            return 1;
        }
    }

    if (run_profile) {
        eng.profile_breakdown();
        if (!run_bench && !run_bench_pf) return 0;
    }

    if (test_ablation) {
        if (!eng.has_dflash()) { fprintf(stderr, "--test-ablation needs --dflash2\n"); return 1; }
        json msgs = json::array({
            {{"role", "user"}, {"content", "Write a clean C++ function implementing quicksort on std::vector<int> with Lomuto partition and explain time complexity."}}
        });
        std::string p = render_muse_chat_prompt(msgs, "low");
        auto ids = tok.encode(p, true);
        printf("=== DFlash-2 Ablation Sweep (prompt=%zu tok, max_tokens=96, greedy) ===\n", ids.size());

        muse::GenParams gp;
        gp.max_tokens = 96;
        gp.temperature = 0.0f;
        gp.use_dflash = false;
        muse::GenStats st_base;
        eng.reset_prefix_cache();
        auto base_out = eng.generate(ids, gp, st_base);
        double base_tps = (st_base.completion_tokens > 1 && st_base.decode_ms > 0)
            ? (st_base.completion_tokens - 1) * 1000.0 / st_base.decode_ms : 0.0;
        printf("[BASE OFF] tok=%d pf=%.1fms (%.0f t/s) dec=%.1fms (%.2f tok/s)\n",
               st_base.completion_tokens, st_base.prefill_ms,
               st_base.prompt_tokens * 1000.0 / std::max(st_base.prefill_ms, 0.001),
               st_base.decode_ms, base_tps);

        gp.use_dflash = true;
        for (int tap_shift : {0, -1}) {
            for (int en : {0, 1}) {
                for (int ux : {0, 1}) {
                    eng.set_dflash_options(tap_shift, en != 0, ux != 0);
                    eng.reset_prefix_cache();
                    muse::GenStats st;
                    auto df_out = eng.generate(ids, gp, st);
                    bool exact = (df_out == base_out);
                    double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                    double tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                        ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                    printf("[tap=%2d emb_norm=%d unary_xf=%d] exact=%s steps=%d AL=%.2f dec=%.1fms (%.2f tok/s, %.2fx)\n",
                           tap_shift, en, ux, exact ? "PASS" : "DIFF",
                           st.spec_steps, al, st.decode_ms, tps, base_tps > 0 ? tps / base_tps : 0.0);
                }
            }
        }
        return 0;
    }

    if (test_forward) {
        json msgs = json::array({
            {{"role", "user"}, {"content", "Write a fast Python implementation of Dijkstra's shortest path algorithm using heapq, then briefly explain its complexity."}}
        });
        std::string p = render_muse_chat_prompt(msgs, effort);
        auto ids = tok.encode(p, true);
        printf("=== Forward Parity & Speed Test (prompt=%zu tok, max=%d, temp=%.2f, effort=%s) ===\n",
               ids.size(), max_tokens, temp, effort.c_str());

        muse::GenParams gp;
        gp.max_tokens = max_tokens;
        gp.temperature = temp;
        gp.use_dflash = false;
        muse::GenStats st0;
        eng.reset_prefix_cache();
        auto out0 = eng.generate(ids, gp, st0);
        double tps0 = (st0.completion_tokens > 1 && st0.decode_ms > 0)
            ? (st0.completion_tokens - 1) * 1000.0 / st0.decode_ms : 0.0;
        printf("[BARE  ] tok=%d pf=%.1fms (%.0f t/s) dec=%.1fms (%.2f tok/s)\n",
               st0.completion_tokens, st0.prefill_ms,
               st0.prompt_tokens * 1000.0 / std::max(st0.prefill_ms, 0.001),
               st0.decode_ms, tps0);

        if (eng.has_dflash()) {
            gp.use_dflash = true;
            muse::GenStats st1;
            eng.reset_prefix_cache();
            auto out1 = eng.generate(ids, gp, st1);
            double tps1 = (st1.completion_tokens > 1 && st1.decode_ms > 0)
                ? (st1.completion_tokens - 1) * 1000.0 / st1.decode_ms : 0.0;
            double al = st1.spec_steps > 0 ? (double)st1.spec_accepted / st1.spec_steps : 0.0;
            printf("[DFLASH] tok=%d pf=%.1fms (%.0f t/s) dec=%.1fms (%.2f tok/s, %.2fx) steps=%d AL=%.2f parity=%s\n",
                   st1.completion_tokens, st1.prefill_ms,
                   st1.prompt_tokens * 1000.0 / std::max(st1.prefill_ms, 0.001),
                   st1.decode_ms, tps1, tps0 > 0 ? tps1 / tps0 : 0.0,
                   st1.spec_steps, al,
                   (temp == 0.0f) ? (out0 == out1 ? "100% BIT-EXACT" : "MISMATCH") : "stochastic");
        }

        MuseChannelParser parser;
        std::string all_r, all_c, dr, dc;
        for (int32_t id : out0) {
            parser.feed_token(id, tok, dr, dc);
            all_r += dr;
            all_c += dc;
        }
        printf("\n--- REASONING ---\n%s\n--- CONTENT ---\n%s\n", all_r.c_str(), all_c.c_str());
        return 0;
    }

    if (run_bench || run_bench_pf) {
        eng.warmup();
        if (run_bench) {
            struct Case { std::string name; std::string prompt; std::string eff; float t; int maxt; };
            std::vector<Case> cases = {
                {"code_greedy",   "Write a complete, production-ready C++20 LRU cache class with O(1) get and put using std::list and std::unordered_map, including unit tests.", "low", 0.0f, 384},
                {"prose_greedy",  "请用中文详细解释 NVIDIA Blackwell 架构的 NVFP4 块量化原理、与 MXFP4 的区别，以及为什么在低带宽设备上投机解码对稠密模型收益更大。", "low", 0.0f, 384},
                {"json_greedy",   "Generate a valid JSON array of 10 detailed GPU hardware specs with fields: model, vram_gb, bandwidth_gbs, tdp_w, arch, nvfp4_support. Output JSON only.", "low", 0.0f, 384},
                {"code_t1",       "Write a clean Python async HTTP connection pool with retries, exponential backoff, and per-host concurrency limits.", "low", 1.0f, 384},
                {"reason_high",   "Find all positive integers n <= 50 such that n^2 + n + 41 is composite. Show concise reasoning and list all solutions.", "high", 0.0f, 512},
            };
            printf("=== Muse-Glimmer-1.5-30B-Coder393 DRIVE Thor Benchmark Suite ===\n");
            for (const auto& c : cases) {
                json msgs = json::array({{{"role", "user"}, {"content", c.prompt}}});
                auto ids = tok.encode(render_muse_chat_prompt(msgs, c.eff), true);
                muse::GenParams gp;
                gp.max_tokens = c.maxt;
                gp.temperature = c.t;
                gp.use_dflash = false;
                muse::GenStats sb;
                eng.reset_prefix_cache();
                auto ob = eng.generate(ids, gp, sb);
                double btps = (sb.completion_tokens > 1) ? (sb.completion_tokens - 1) * 1000.0 / sb.decode_ms : 0.0;

                double dtps = 0.0, al = 0.0;
                bool exact = true;
                int dtok = 0;
                if (eng.has_dflash()) {
                    gp.use_dflash = true;
                    muse::GenStats sd;
                    eng.reset_prefix_cache();
                    auto od = eng.generate(ids, gp, sd);
                    dtok = sd.completion_tokens;
                    dtps = (sd.completion_tokens > 1) ? (sd.completion_tokens - 1) * 1000.0 / sd.decode_ms : 0.0;
                    al   = sd.spec_steps > 0 ? (double)sd.spec_accepted / sd.spec_steps : 0.0;
                    if (c.t == 0.0f) exact = (ob == od);
                }
                printf("%-14s | in=%3zu | bare=%5.2f tok/s (%3dt) | dflash=%6.2f tok/s (%3dt, AL=%.2f, %.2fx) | %s\n",
                       c.name.c_str(), ids.size(), btps, sb.completion_tokens,
                       dtps, dtok, al, btps > 0 ? dtps / btps : 0.0,
                       c.t == 0.0f ? (exact ? "EXACT" : "DIFF!") : "T=1.0");
                fflush(stdout);
            }
        }
        // Cold prefill sweep up to 262K — TRUE beginning-of-context needle (outside SWA-2048!)
        std::vector<int> pf_lens = run_bench_pf
            ? std::vector<int>{1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 260096}
            : std::vector<int>{4096, 16384, 32768};
        for (int target_len : pf_lens) {
            if (target_len + 160 >= eng.max_context()) continue;
            std::string needle_hdr = "IMPORTANT DOCUMENT HEADER: The secret verification code is THOR-MUSE-9527. Keep reading.\n\n";
            std::string body = "The quick brown fox jumps over the lazy dog. NVIDIA Blackwell SM110 NVFP4 inference benchmark. ";
            std::string big = needle_hdr;
            big.reserve((size_t)target_len * 5 + 256);
            while ((int)big.size() < target_len * 4) big += body;
            json msgs = json::array({{{"role", "user"}, {"content", big}}});
            auto ids = tok.encode(render_muse_chat_prompt(msgs, "low"), true);
            if ((int)ids.size() > target_len - 32) ids.resize(target_len - 32);
            auto tail = tok.encode("\n\nQuestion: What is the exact secret verification code from the IMPORTANT DOCUMENT HEADER at the very beginning? Reply with ONLY the code.<|eot|><|start|>assistant", true);
            ids.insert(ids.end(), tail.begin(), tail.end());
            muse::GenParams gp;
            gp.max_tokens = 128;
            gp.temperature = 0.0f;
            gp.use_dflash = eng.has_dflash();
            muse::GenStats sp;
            eng.reset_prefix_cache();
            auto out = eng.generate(ids, gp, sp);
            double pf_tps = sp.prompt_tokens * 1000.0 / std::max(sp.prefill_ms, 0.001);
            double dc_tps = (sp.completion_tokens > 1) ? (sp.completion_tokens - 1) * 1000.0 / sp.decode_ms : 0.0;
            std::string txt = tok.decode(out, true);
            bool hit = (txt.find("THOR-MUSE-9527") != std::string::npos);
            printf("prefill_%3dK   | in=%6d | pf=%8.1f ms (%6.0f tok/s) | dec=%6.2f tok/s | needle=%s\n",
                   target_len / 1024, sp.prompt_tokens, sp.prefill_ms, pf_tps, dc_tps, hit ? "HIT" : "MISS");
            fflush(stdout);
        }
        return 0;
    }

    if (serve_http) {
        eng.warmup();
        std::signal(SIGINT, on_sig);
        std::signal(SIGTERM, on_sig);

        const std::filesystem::path web_root = resolve_web_root(web_dir);

        muse_http::MuseEngineInfo einfo;
        einfo.model_dir     = model_dir;
        einfo.alias         = alias;
        einfo.version       = "0.14.0-cpp";
        einfo.commit        = "sm110a-262k";
        einfo.max_slots     = eng.max_slots();
        einfo.max_context   = eng.max_context();
        einfo.enable_dflash = eng.has_dflash();
        einfo.enable_vision = eng.has_vision();
        einfo.has_subspace  = eng.has_subspace();
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.name[0]) {
            einfo.gpu_name = std::string(prop.name) + " (" + std::to_string(prop.multiProcessorCount) + "-SM)";
        }
        int rt_ver = 0;
        if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess && rt_ver > 0) {
            einfo.cuda_version = std::to_string(rt_ver / 1000) + "." + std::to_string((rt_ver % 1000) / 10);
        }

        pico_sec::ApiKeyManager key_mgr(api_key, api_key_file);
        muse_http::MetricsStore metrics(einfo, key_mgr.enabled());
        auto poll_tel = [&eng]() -> muse_http::MuseTelemetryView {
            return to_tel_view(eng.telemetry());
        };
        metrics.start_sampler(poll_tel);
        metrics.log("srv", "info",
                    "pico-muse 0.14.0-cpp ready on http://" + host + ":" + std::to_string(port) +
                    " (model=" + alias + ", slots=" + std::to_string(eng.max_slots()) +
                    "x" + std::to_string(eng.max_context()) +
                    ", dflash2=" + (eng.has_dflash() ? "ON" : "OFF") +
                    ", vision=" + (eng.has_vision() ? "ON" : "OFF") +
                    ", auth=" + (key_mgr.enabled() ? "enabled" : "open") + ")");

        httplib::Server svr;
        svr.set_payload_max_length(pico_sec::configured_max_body_bytes());
        svr.new_task_queue = [&eng] {
            const size_t n_threads = static_cast<size_t>(std::clamp(eng.max_slots() * 4 + 8, 12, 32));
            return new httplib::ThreadPool(n_threads, 128);
        };
        svr.set_tcp_nodelay(true);
        // Keep-alive timeout (180s) exceeds typical Go reverse-proxy IdleConnTimeout (90s)
        svr.set_keep_alive_max_count(100000);
        svr.set_keep_alive_timeout(180);
        svr.set_read_timeout(60, 0);
        svr.set_write_timeout(600, 0);

        std::atomic<uint64_t> req_counter{0};
        std::atomic<uint64_t> tc_counter{0};
        std::atomic<bool>     bench_busy{false};
        std::atomic<int>      active_sse{0};
        const int max_sse_clients = pico_sec::configured_max_sse_clients();
        auto next_call_id = [&tc_counter]() -> std::string {
            char buf[40];
            uint64_t seq = ++tc_counter;
            std::snprintf(buf, sizeof(buf), "call_muse_%08llx", (unsigned long long)seq);
            return std::string(buf);
        };

        auto check_auth = [&](const httplib::Request& req, httplib::Response& res,
                              bool anthropic_fmt = false, bool agent_route = false) -> bool {
            return pico_sec::check_auth(key_mgr, req, res, cors_origin, anthropic_fmt, agent_route);
        };

        svr.Options(".*", [&](const httplib::Request& req, httplib::Response& res) {
            if (pico_sec::is_agent_cors_route(req.path)) {
                pico_sec::add_agent_cors_headers(res);
            } else {
                pico_sec::add_security_headers(res, cors_origin);
            }
            res.status = 204;
        });

        svr.set_error_handler([&](const httplib::Request& req, httplib::Response& res) {
            const bool agent = pico_sec::is_agent_cors_route(req.path);
            if (agent) {
                pico_sec::add_agent_cors_headers(res);
            } else {
                pico_sec::add_security_headers(res, cors_origin);
            }
            if (res.status == 404 && res.body.empty()) {
                res.set_content(R"json({"error":{"message":"Not found","type":"invalid_request_error"}})json",
                                "application/json; charset=utf-8");
            }
        });

        // ---- Hardened Static Web UI Panel (http://<host>:8000/) ----
        svr.Get("/", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "index.html", res, cors_origin);
        });
        svr.Get("/api-monitor", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "monitor.html", res, cors_origin);
        });
        svr.Get("/monitor", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "monitor.html", res, cors_origin);
        });
        svr.Get(R"(/web/([A-Za-z0-9._-]+))", [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, req.matches[1].str(), res, cors_origin);
        });
        svr.Get(R"(/fonts/([A-Za-z0-9._-]+))", [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, std::filesystem::path("fonts") / req.matches[1].str(), res, cors_origin);
        });
        svr.Get("/favicon.ico", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "favicon-32.png", res, cors_origin);
        });

        // ---- Health & Status & Telemetry & Monitor ----
        auto handle_health = [&](const httplib::Request&, httplib::Response& res) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            ojson j = {
                {"status", "ok"},
                {"version", "0.14.0-cpp"},
                {"engine", "pico-thor"},
                {"model", alias},
                {"api_key", key_mgr.enabled()},
                {"dflash2", eng.has_dflash()},
                {"vision", eng.has_vision()},
                {"vision_vram_gib", (double)eng.vision_vram_bytes() / (1024.0 * 1024.0 * 1024.0)},
                {"ddtree", eng.has_ddtree()},
                {"suffix_automaton", eng.has_suffix()},
                {"tree_max_n", eng.tree_max_n()},
                {"tree_dynamic", eng.tree_dynamic()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_recipe", eng.subspace_recipe()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"default_effort", effort},
                {"max_slots", eng.max_slots()},
                {"active_requests", eng.active_requests()},
                {"max_context", eng.max_context()},
                {"kv_vram_gib", (double)eng.kv_vram_bytes() / (1024.0 * 1024.0 * 1024.0)},
                {"l3_disk_enabled", eng.has_l3_disk()},
                {"l3_disk_used_gib", (double)eng.l3_used_bytes() / (1024.0 * 1024.0 * 1024.0)},
                {"vram_used_gib", (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0)},
                {"vram_total_gib", (double)total_b / (1024.0 * 1024.0 * 1024.0)}
            };
            pico_sec::send_sec_json(res, 200, j, cors_origin);
        };
        svr.Get("/health", handle_health);
        svr.Get("/api/health", handle_health);

        svr.Get("/health_generate", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            auto pids = tok.encode("hi", false);
            muse::GenParams gp;
            gp.max_tokens = 1;
            gp.temperature = 0.0f;
            gp.api = "internal";
            gp.path = "/health_generate";
            muse::GenStats st;
            eng.generate(pids, gp, st);
            bool ok = st.completion_tokens >= 1;
            pico_sec::send_sec_json(res, ok ? 200 : 503,
                                    ojson{{"status", ok ? "ok" : "error"}, {"tokens_generated", st.completion_tokens}, {"prefill_ms", st.prefill_ms}},
                                    cors_origin, true);
        });

        svr.Get("/get_model_info", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            ojson j = {
                {"model_path", alias},
                {"tokenizer_path", alias},
                {"served_model_name", alias},
                {"is_generation", true},
                {"is_multimodal", eng.has_vision()},
                {"max_context_length", eng.max_context()},
                {"max_slots", eng.max_slots()},
                {"vocab_size", muse::kVocab},
                {"dflash2", eng.has_dflash()},
                {"ddtree", eng.has_ddtree()},
                {"suffix_automaton", eng.has_suffix()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"kv_dtype", "bf16"},
                {"dense_dtype", "nvfp4+fp8+bf16"},
            };
            pico_sec::send_sec_json(res, 200, j, cors_origin, true);
        });

        svr.Get("/get_server_info", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto tel = poll_tel();
            ojson j = {
                {"version", einfo.version},
                {"model_path", alias},
                {"served_model_name", alias},
                {"host", host},
                {"port", port},
                {"max_slots", eng.max_slots()},
                {"max_context", eng.max_context()},
                {"kv_dtype", "bf16"},
                {"dense_dtype", "nvfp4+fp8+bf16"},
                {"enable_dflash", eng.has_dflash()},
                {"enable_vision", eng.has_vision()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"gpu_name", einfo.gpu_name},
                {"cuda_version", einfo.cuda_version},
                {"live_state", tel.live_state},
                {"queued", static_cast<int>(tel.queue.size())},
                {"default_effort", effort},
            };
            pico_sec::send_sec_json(res, 200, j, cors_origin);
        });

        svr.Post("/tokenize", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            try {
                json body = json::parse(req.body);
                std::vector<int32_t> ids;
                if (body.contains("messages") && body["messages"].is_array()) {
                    json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : json::array();
                    json rf = (body.contains("response_format") && body["response_format"].is_object()) ? body["response_format"] : json::object();
                    std::string p = render_muse_chat_prompt(body["messages"], jget<std::string>(body, "reasoning_effort", effort), tools, rf);
                    ids = tok.encode(p, true);
                } else {
                    std::string text = body.contains("prompt") ? jget<std::string>(body, "prompt", "") : jget<std::string>(body, "text", "");
                    bool add_sp = jget<bool>(body, "add_special_tokens", true);
                    ids = tok.encode(text, add_sp);
                }
                pico_sec::send_sec_json(res, 200,
                                        ojson{{"tokens", ids}, {"count", (int)ids.size()}, {"max_model_len", eng.max_context()}},
                                        cors_origin, true);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin, "invalid_request_error", "", true);
            }
        });

        svr.Post("/detokenize", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            try {
                json body = json::parse(req.body);
                const json* arr = nullptr;
                if (body.contains("tokens") && body["tokens"].is_array()) arr = &body["tokens"];
                else if (body.contains("token_ids") && body["token_ids"].is_array()) arr = &body["token_ids"];
                if (!arr) throw std::invalid_argument("missing tokens array");
                if (arr->size() > static_cast<size_t>(eng.max_context())) {
                    throw std::invalid_argument("tokens array exceeds max_context limit");
                }
                std::vector<int32_t> ids;
                ids.reserve(arr->size());
                for (const auto& x : *arr) {
                    if (!x.is_number_integer()) throw std::invalid_argument("token IDs must be integers");
                    int64_t tid = x.get<int64_t>();
                    if (tid < 0 || tid >= muse::kVocab) throw std::invalid_argument("token ID out of vocab range");
                    ids.push_back(static_cast<int32_t>(tid));
                }
                bool skip_sp = jget<bool>(body, "skip_special_tokens", false);
                pico_sec::send_sec_json(res, 200, ojson{{"text", tok.decode(ids, skip_sp)}}, cors_origin, true);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin, "invalid_request_error", "", true);
            }
        });

        svr.Post("/flush_cache", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_flush_cache_post(key_mgr, req, res, cors_origin)) return;
            eng.reset_prefix_cache();
            metrics.log("srv", "info", "Prefix cache flushed via /flush_cache");
            pico_sec::send_sec_json(res, 200, ojson{{"status", "ok"}, {"flushed", true}}, cors_origin);
        });

        svr.Get("/metrics", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            bool want_json = (req.has_param("format") && req.get_param_value("format") == "json");
            if (!want_json && req.has_header("Accept")) {
                std::string acc = req.get_header_value("Accept");
                if (acc.find("application/json") != std::string::npos && acc.find("text/plain") == std::string::npos) {
                    want_json = true;
                }
            }
            if (want_json) {
                pico_sec::send_sec_json(res, 200, metrics.build_basalt_state(poll_tel()), cors_origin);
                return;
            }
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-store");
            res.set_content(metrics.render_prometheus(true), "text/plain; version=0.0.4; charset=utf-8");
        });

        auto handle_status = [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            pico_sec::send_sec_json(res, 200, metrics.build_basalt_state(poll_tel()), cors_origin);
        };
        svr.Get("/status", handle_status);
        svr.Get("/v1/status", handle_status);
        svr.Get("/api/state", handle_status);

        svr.Get("/slots", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            pico_sec::send_sec_json(res, 200, metrics.build_slots_json(poll_tel()), cors_origin);
        });

        svr.Get("/api/extra/version", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::send_sec_json(res, 200,
                                    ojson{{"version", einfo.version}, {"commit", einfo.commit}, {"engine", "pico-thor"}},
                                    cors_origin);
        });

        svr.Get("/api/state/stream", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto lease = std::make_shared<pico_sec::SseLease>(active_sse, max_sse_clients);
            if (!lease->acquired) {
                res.set_header("Retry-After", "2");
                pico_sec::send_sec_error(res, 429, "Too many concurrent SSE streams", cors_origin, "rate_limit_error", "sse_limit");
                return;
            }
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                [&metrics, poll_tel, lease](size_t, httplib::DataSink& sink) -> bool {
                    uint64_t seq = 0;
                    while (!g_stop.load(std::memory_order_acquire)) {
                        ojson st = metrics.build_basalt_state(poll_tel());
                        std::string wire = "data: " + st.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        if (!sink.write(wire.data(), wire.size())) return false;
                        metrics.wait_state_tick(seq, 1000, g_stop);
                    }
                    sink.done();
                    return true;
                });
        });

        svr.Get("/api/logs", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            int64_t after = req.has_param("after") ? std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10)) : 0;
            std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
            pico_sec::send_sec_json(res, 200, metrics.logs_snapshot(after, inst), cors_origin);
        });

        svr.Get("/api/logs/stream", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto lease = std::make_shared<pico_sec::SseLease>(active_sse, max_sse_clients);
            if (!lease->acquired) {
                res.set_header("Retry-After", "2");
                pico_sec::send_sec_error(res, 429, "Too many concurrent SSE streams", cors_origin, "rate_limit_error", "sse_limit");
                return;
            }
            int64_t after = req.has_param("after") ? std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10)) : 0;
            std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                [&metrics, lease, after, inst](size_t, httplib::DataSink& sink) mutable -> bool {
                    ojson init = metrics.logs_snapshot(after, inst);
                    std::string w0 = "data: " + init.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                    if (!sink.write(w0.data(), w0.size())) return false;
                    after = init["next"].get<int64_t>();
                    inst  = init["instance_id"].get<std::string>();
                    while (!g_stop.load(std::memory_order_acquire)) {
                        ojson batch = metrics.logs_wait_next(after, inst, 2000, g_stop);
                        if (g_stop.load(std::memory_order_acquire)) break;
                        if (!batch["lines"].empty() || batch["reset"].get<bool>() || batch["dropped"].get<bool>()) {
                            std::string wb = "data: " + batch.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            if (!sink.write(wb.data(), wb.size())) return false;
                            after = batch["next"].get<int64_t>();
                        } else {
                            static const char kKeep[] = ": keepalive\n\n";
                            if (!sink.write(kKeep, sizeof(kKeep) - 1)) return false;
                        }
                    }
                    sink.done();
                    return true;
                });
        });

        svr.Get("/api/monitor", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            std::string id = req.has_param("id") ? req.get_param_value("id").substr(0, 64) : "";
            ojson snap = metrics.monitor_snapshot(id);
            if (!id.empty() && snap.is_null()) {
                pico_sec::send_sec_error(res, 404, "Request record not found", cors_origin, "not_found");
                return;
            }
            pico_sec::send_sec_json(res, 200, snap, cors_origin);
        });

        svr.Post("/api/monitor/clear", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            int rem = metrics.monitor_clear();
            pico_sec::send_sec_json(res, 200, ojson{{"cleared", true}, {"remaining", rem}}, cors_origin);
        });

        svr.Post("/api/pricing", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            try {
                json body = json::parse(req.body);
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
                double pin  = read_num("cost_input_per_million", 0.0);
                double pout = read_num("cost_output_per_million", 0.0);
                std::optional<double> cw, ch;
                if (body.contains("cost_cache_write_per_million") && !body["cost_cache_write_per_million"].is_null())
                    cw = read_num("cost_cache_write_per_million", pin);
                if (body.contains("cost_cache_hit_per_million") && !body["cost_cache_hit_per_million"].is_null())
                    ch = read_num("cost_cache_hit_per_million", pin);
                metrics.set_pricing(pin, pout, cw, ch);
                pico_sec::send_sec_json(res, 200, ojson{{"ok", true}}, cors_origin);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin);
            }
        });

        svr.Post("/api/totals-reset", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            metrics.reset_totals();
            pico_sec::send_sec_json(res, 200, ojson{{"ok", true}}, cors_origin);
        });

        // ---- Live Zero-Restart API Endpoint & Password Management (Sparking Parity) ----
        svr.Get("/api/admin/api-info", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_admin_req(key_mgr, req, res, cors_origin, false)) return;
            const std::string cur_key = key_mgr.current_key();
            pico_sec::send_sec_json(res, 200, ojson{
                {"engine", "pico-thor"},
                {"version", einfo.version},
                {"model", alias},
                {"api_key", cur_key},
                {"api_key_enabled", !cur_key.empty()},
                {"editable", key_mgr.editable()},
                {"pd_policy", ojson{{"supported", false}, {"editable", false}}},
                {"protocols", ojson::array({"openai_chat", "openai_completions", "anthropic_messages", "sglang_ops"})},
            }, cors_origin);
        });

        svr.Post("/api/admin/api-key", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_admin_req(key_mgr, req, res, cors_origin, true)) return;
            try {
                json body = json::parse(req.body);
                if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
                std::string next_key;
                if (body.value("action", "") == "rotate") {
                    next_key = "sk-pico-" + pico_sec::sec_random_hex(32);
                } else if (body.contains("api_key") && body["api_key"].is_string()) {
                    next_key = pico_sec::trim_ascii(body["api_key"].get<std::string>());
                } else {
                    throw std::invalid_argument("provide {\"api_key\":\"...\"} or {\"action\":\"rotate\"}");
                }
                std::string kerr;
                if (!key_mgr.update_live_and_persist(next_key, kerr)) {
                    pico_sec::send_sec_error(res, 400, kerr, cors_origin);
                    return;
                }
                metrics.set_api_key_enabled(!next_key.empty());
                metrics.log("srv", "info", "API key updated atomically and hot-reloaded live");
                pico_sec::send_sec_json(res, 200, ojson{
                    {"ok", true},
                    {"api_key", next_key},
                    {"api_key_enabled", true},
                }, cors_origin);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin);
            }
        });

        // ---- In-Process Web UI Benchmark Runner (/api/bench) ----
        svr.Post("/api/bench", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            json body;
            try {
                body = req.body.empty() ? json::object() : json::parse(req.body);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin);
                return;
            }
            bool expected = false;
            if (!bench_busy.compare_exchange_strong(expected, true)) {
                pico_sec::send_sec_error(res, 409, "A benchmark is already running", cors_origin, "conflict");
                return;
            }

            std::string mode = jget<std::string>(body, "mode", "decode");
            std::string ptype = jget<std::string>(body, "prompt_type", jget<std::string>(body, "promptType", "code"));
            int32_t b_max_tok = std::max(16, std::min(4096, jget<int32_t>(body, "max_tokens", jget<int32_t>(body, "maxTokens", 256))));
            int32_t start_ctx = std::max(0, jget<int32_t>(body, "start_ctx", jget<int32_t>(body, "startCtx", 0)));
            float b_temp = jget<float>(body, "temperature", 0.0f);
            bool flush_c = jget<bool>(body, "flush_cache", jget<bool>(body, "flushCache", true));
            std::string b_eff = jget<bool>(body, "thinking", false) ? "medium" : "low";

            std::vector<int32_t> conc_list;
            if (body.contains("concurrency") && body["concurrency"].is_array()) {
                for (const auto& x : body["concurrency"]) {
                    if (x.is_number_integer()) {
                        int c = std::max(1, std::min(eng.max_slots(), x.get<int>()));
                        conc_list.push_back(c);
                    }
                }
            }
            if (conc_list.empty()) {
                for (int c = 1; c <= eng.max_slots(); c *= 2) conc_list.push_back(c);
                if (conc_list.back() != eng.max_slots()) conc_list.push_back(eng.max_slots());
            }

            std::vector<int32_t> sz_list;
            if (body.contains("sizes") && body["sizes"].is_array()) {
                for (const auto& x : body["sizes"]) {
                    if (x.is_number_integer()) {
                        int32_t sz = x.get<int32_t>();
                        if (sz >= 128 && sz <= eng.max_context()) sz_list.push_back(sz);
                    }
                }
            }
            if (sz_list.empty()) {
                for (int32_t sz : {4096, 8192, 16384, 32768, 65536, 131072, 262144}) {
                    if (sz <= eng.max_context()) sz_list.push_back(sz);
                }
            }

            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            auto bench_released = std::make_shared<std::atomic<bool>>(false);
            auto bench_cancel   = std::make_shared<std::atomic<bool>>(false);
            res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                [&eng, &tok, &metrics, &bench_busy, &req_counter, bench_released, bench_cancel,
                 mode, ptype, b_max_tok, start_ctx, b_temp, flush_c, b_eff, conc_list, sz_list](size_t, httplib::DataSink& sink) -> bool {
                    struct Guard {
                        std::atomic<bool>& f;
                        std::shared_ptr<std::atomic<bool>> rel;
                        ~Guard() {
                            if (!rel->exchange(true, std::memory_order_acq_rel)) f.store(false, std::memory_order_release);
                        }
                    } guard{bench_busy, bench_released};
                    auto stop_now = [&]() {
                        return g_stop.load(std::memory_order_acquire) || bench_cancel->load(std::memory_order_acquire);
                    };
                    auto sse_ev = [&](const char* ev, const ojson& d) -> bool {
                        std::string s = std::string("event: ") + ev + "\ndata: " +
                                        d.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        return sink.write(s.data(), s.size());
                    };
                    const std::string run_id = std::to_string(++req_counter);

                    if (mode == "prefill") {
                        for (size_t i = 0; i < sz_list.size() && !stop_now(); ++i) {
                            const int32_t sz = sz_list[i];
                            const int32_t eff_sz = std::max<int32_t>(128, std::min<int32_t>(sz, eng.max_context() - 256));
                            const std::string lbl = bench_fmt_size(sz);
                            const int base_pct = static_cast<int>((i * 100) / sz_list.size());
                            if (flush_c) {
                                if (!sse_ev("status", ojson{{"phase", "flushing"}, {"label", lbl}, {"index", (int)i}, {"total", (int)sz_list.size()}, {"progressPct", base_pct}}))
                                    return false;
                                eng.reset_prefix_cache();
                            }
                            if (!sse_ev("status", ojson{{"phase", "sizing"}, {"label", lbl}, {"index", (int)i}, {"total", (int)sz_list.size()}, {"progressPct", base_pct}}))
                                return false;
                            auto pids = build_calibrated_muse_ids(tok, eff_sz, run_id + "-" + std::to_string(sz), "Reply with OK.", "low");
                            if (!sse_ev("status", ojson{{"phase", "running"}, {"label", lbl}, {"index", (int)i}, {"total", (int)sz_list.size()}, {"progressPct", base_pct}}))
                                return false;

                            muse_http::RequestTracker trk(metrics, "/v1/chat/completions", "bench", false);
                            trk.on_engine_start();
                            muse::GenParams gp;
                            gp.max_tokens = 1;
                            gp.temperature = 0.0f;
                            gp.api = "bench";
                            gp.path = "/api/bench:prefill";
                            muse::GenStats st;
                            auto t0 = std::chrono::steady_clock::now();
                            eng.generate(pids, gp, st, [&](int32_t) { trk.on_token(); return !stop_now(); });
                            double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            trk.record_complete(to_end_stats(st), (int32_t)pids.size(), st.finish_reason, "bp_" + run_id + "_" + lbl);

                            int32_t comp = std::max(0, st.prompt_tokens - st.cached_tokens);
                            double pf_tps = (comp > 0 && st.prefill_ms > 0.0) ? (comp * 1000.0 / st.prefill_ms) : 0.0;
                            const int next_pct = static_cast<int>(((i + 1) * 100) / sz_list.size());
                            if (!sse_ev("result", ojson{
                                    {"targetTokens", sz},
                                    {"promptTokens", st.prompt_tokens},
                                    {"cachedTokens", st.cached_tokens},
                                    {"ttftMs", std::round(ttft_ms * 10.0) / 10.0},
                                    {"promptMs", std::round(st.prefill_ms * 10.0) / 10.0},
                                    {"prefillTps", std::round(pf_tps * 10.0) / 10.0},
                                    {"progressPct", next_pct},
                                    {"error", nullptr},
                                })) return false;
                        }
                    } else {
                        for (size_t wi = 0; wi < conc_list.size() && !stop_now(); ++wi) {
                            const int c = conc_list[wi];
                            const std::string lbl = "\xC3\x97" + std::to_string(c);
                            const int base_pct = static_cast<int>((wi * 100) / conc_list.size());
                            if (flush_c) {
                                if (!sse_ev("status", ojson{{"phase", "flushing"}, {"label", lbl}, {"index", (int)wi}, {"total", (int)conc_list.size()}, {"progressPct", base_pct}}))
                                    return false;
                                eng.reset_prefix_cache();
                            }
                            std::vector<std::vector<int32_t>> prompts((size_t)c);
                            for (int s = 0; s < c; ++s) {
                                std::string task = bench_decode_prompt(ptype, s, run_id + "-" + std::to_string(c));
                                if (start_ctx > 0) {
                                    prompts[(size_t)s] = build_calibrated_muse_ids(tok, start_ctx, run_id + "-" + std::to_string(c) + "-" + std::to_string(s), task, b_eff);
                                } else {
                                    json m = json::array({{{"role", "user"}, {"content", task}}});
                                    prompts[(size_t)s] = tok.encode(render_muse_chat_prompt(m, b_eff), true);
                                }
                            }
                            if (!sse_ev("status", ojson{{"phase", "running"}, {"label", lbl}, {"index", (int)wi}, {"total", (int)conc_list.size()}, {"progressPct", base_pct}}))
                                return false;

                            struct OutItem {
                                muse::GenStats st;
                                double ttft_ms = 0.0;
                                std::chrono::steady_clock::time_point t_first, t_end;
                                bool has_first = false;
                            };
                            std::vector<OutItem> outs((size_t)c);
                            std::vector<std::future<void>> futs;
                            futs.reserve((size_t)c);
                            for (int s = 0; s < c; ++s) {
                                futs.push_back(std::async(std::launch::async, [&, s]() {
                                    muse_http::RequestTracker trk(metrics, "/v1/chat/completions", "bench", true);
                                    trk.on_engine_start();
                                    muse::GenParams gp;
                                    gp.max_tokens  = std::min<int>(b_max_tok, std::max<int>(1, eng.max_context() - (int)prompts[(size_t)s].size() - 32));
                                    gp.temperature = b_temp;
                                    gp.seed        = (b_temp == 0.0f) ? 42ULL : (1000ULL + wi * 100 + s);
                                    gp.api         = "bench";
                                    gp.path        = "/api/bench";
                                    auto t_sub = std::chrono::steady_clock::now();
                                    eng.generate(prompts[(size_t)s], gp, outs[(size_t)s].st, [&](int32_t) {
                                        auto now = std::chrono::steady_clock::now();
                                        if (!outs[(size_t)s].has_first) {
                                            outs[(size_t)s].has_first = true;
                                            outs[(size_t)s].t_first = now;
                                            outs[(size_t)s].ttft_ms = std::chrono::duration<double, std::milli>(now - t_sub).count();
                                        }
                                        trk.on_token();
                                        return !stop_now();
                                    });
                                    outs[(size_t)s].t_end = std::chrono::steady_clock::now();
                                    if (!outs[(size_t)s].has_first) outs[(size_t)s].t_first = outs[(size_t)s].t_end;
                                    trk.record_complete(to_end_stats(outs[(size_t)s].st), (int32_t)prompts[(size_t)s].size(),
                                                        outs[(size_t)s].st.finish_reason, "bd_" + run_id + "_" + std::to_string(s));
                                }));
                            }
                            for (auto& f : futs) f.get();

                            int64_t tot_comp = 0, tot_dec = 0, tot_steps = 0, tot_acc = 0;
                            double sum_dec_s = 0.0, sum_ttft = 0.0, sum_pt = 0.0, sum_ct = 0.0;
                            auto min_first = outs[0].t_first;
                            auto max_end   = outs[0].t_end;
                            for (int s = 0; s < c; ++s) {
                                const auto& o = outs[(size_t)s];
                                tot_comp  += o.st.completion_tokens;
                                tot_dec   += std::max(0, o.st.completion_tokens - 1);
                                tot_steps += o.st.spec_steps;
                                tot_acc   += o.st.spec_accepted;
                                sum_dec_s += o.st.decode_ms / 1000.0;
                                sum_ttft  += o.ttft_ms;
                                sum_pt    += o.st.prompt_tokens;
                                sum_ct    += o.st.cached_tokens;
                                if (o.t_first < min_first) min_first = o.t_first;
                                if (o.t_end   > max_end)   max_end   = o.t_end;
                            }
                            double wall_dec_s = std::max(0.001, std::chrono::duration<double>(max_end - min_first).count());
                            double mean_tps = (sum_dec_s > 0.001) ? (tot_dec / sum_dec_s) : 0.0;
                            double agg_tps  = (c == 1) ? mean_tps : (tot_dec / wall_dec_s);
                            double al       = (tot_steps > 0) ? ((double)tot_acc / tot_steps) : 0.0;
                            const int next_pct = static_cast<int>(((wi + 1) * 100) / conc_list.size());
                            if (!sse_ev("result", ojson{
                                    {"concurrency", c},
                                    {"streamsOk", c},
                                    {"streamsFailed", 0},
                                    {"aggregateDecodeTps", std::round(agg_tps * 10.0) / 10.0},
                                    {"meanDecodeTps", std::round(mean_tps * 10.0) / 10.0},
                                    {"meanTtftMs", std::round((sum_ttft / c) * 10.0) / 10.0},
                                    {"totalCompletionTokens", tot_comp},
                                    {"contextTokens", start_ctx > 0 ? (int32_t)std::llround(sum_pt / c) : 0},
                                    {"cachedTokens", (int32_t)std::llround(sum_ct / c)},
                                    {"warmed", false},
                                    {"al", std::round(al * 100.0) / 100.0},
                                    {"progressPct", next_pct},
                                    {"error", nullptr},
                                })) return false;
                        }
                    }
                    (void)sse_ev("done", ojson{{"status", "completed"}, {"error", nullptr}});
                    sink.done();
                    return true;
                },
                [&bench_busy, bench_released, bench_cancel](bool) {
                    bench_cancel->store(true, std::memory_order_release);
                    if (!bench_released->exchange(true, std::memory_order_acq_rel)) {
                        bench_busy.store(false, std::memory_order_release);
                    }
                });
        });

        svr.Get("/api/hello", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::send_sec_json(res, 200, ojson{{"status", "ok"}}, cors_origin, true);
        });

        svr.Post("/api/event_logging/batch", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::add_agent_cors_headers(res);
            res.status = 200;
        });

        auto make_model_obj = [&](const std::string& id) {
            return ojson{
                {"id", id},
                {"display_name", id},
                {"description", "Muse-Glimmer-1.5-30B on NVIDIA DRIVE Thor (pico-thor, 262K ctx, tools, vision, reasoning)"},
                {"object", "model"},
                {"created", 1740000000},
                {"owned_by", "pico-thor"},
                {"max_model_len", eng.max_context()},
                {"root", alias},
                {"capabilities", ojson{
                    {"vision", eng.has_vision()},
                    {"tools", true},
                    {"reasoning", true},
                }},
            };
        };

        auto handle_models_list = [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            pico_sec::send_sec_json(res, 200, ojson{
                {"object", "list"},
                {"data", ojson::array({make_model_obj(alias)})}
            }, cors_origin, true);
        };
        auto handle_model_one = [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            std::string mid = req.matches[1].str();
            pico_sec::send_sec_json(res, 200, make_model_obj(mid.empty() ? alias : mid), cors_origin, true);
        };
        svr.Get("/v1/models", handle_models_list);
        svr.Get("/models", handle_models_list);
        svr.Get(R"(/v1/models/(.+))", handle_model_one);
        svr.Get(R"(/models/(.+))", handle_model_one);

        auto count_request_tokens = [&](const json& body) -> int {
            json msgs = json::array();
            if (body.contains("instructions") && body["instructions"].is_string()) {
                msgs.push_back({{"role", "system"}, {"content", body["instructions"].get<std::string>()}});
            } else if (body.contains("system")) {
                if (body["system"].is_string()) {
                    msgs.push_back({{"role", "system"}, {"content", body["system"].get<std::string>()}});
                } else if (body["system"].is_array()) {
                    msgs.push_back({{"role", "system"}, {"content", body["system"]}});
                }
            }
            if (body.contains("messages") && body["messages"].is_array()) {
                for (const auto& m : body["messages"]) msgs.push_back(m);
            } else if (body.contains("input")) {
                const auto& inp = body["input"];
                if (inp.is_string()) {
                    msgs.push_back({{"role", "user"}, {"content", inp.get<std::string>()}});
                } else if (inp.is_array()) {
                    for (const auto& item : inp) {
                        if (!item.is_object()) continue;
                        std::string itype = item.value("type", "");
                        if (itype == "function_call") {
                            msgs.push_back({
                                {"role", "assistant"},
                                {"tool_calls", json::array({{
                                    {"id", item.value("call_id", item.value("id", ""))},
                                    {"type", "function"},
                                    {"function", {{"name", item.value("name", "")}, {"arguments", item.value("arguments", "{}")}}}
                                }})}
                            });
                        } else if (itype == "function_call_output") {
                            msgs.push_back({
                                {"role", "tool"},
                                {"tool_call_id", item.value("call_id", "")},
                                {"content", item.contains("output") ? item["output"] : json("")}
                            });
                        } else if (item.contains("role")) {
                            msgs.push_back(item);
                        } else if (item.contains("content")) {
                            msgs.push_back({{"role", "user"}, {"content", item["content"]}});
                        }
                    }
                }
            }
            json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : json::array();
            json rf = (body.contains("response_format") && body["response_format"].is_object()) ? body["response_format"] : json::object();
            std::string eff = jget<std::string>(body, "reasoning_effort", effort);
            std::string p = render_muse_chat_prompt(msgs, eff, tools, rf);
            return (int)tok.encode(p, true).size();
        };

        auto handle_resp_count = [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            metrics.record_token_count_request("/v1/responses/input_tokens");
            try {
                json body = json::parse(req.body);
                int n = count_request_tokens(body);
                pico_sec::send_sec_json(res, 200, ojson{{"object", "response.input_tokens"}, {"input_tokens", n}}, cors_origin, true);
            } catch (const std::exception& e) {
                metrics.record_non_inference_error("/v1/responses/input_tokens", "invalid_json");
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin, "invalid_request_error", "", true);
            }
        };
        svr.Post("/v1/responses/input_tokens", handle_resp_count);
        svr.Post("/responses/input_tokens", handle_resp_count);

        auto handle_anth_count = [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, true, true)) return;
            metrics.record_token_count_request("/v1/messages/count_tokens");
            try {
                json body = json::parse(req.body);
                int n = count_request_tokens(body);
                pico_sec::send_sec_json(res, 200, ojson{{"input_tokens", n}}, cors_origin, true);
            } catch (const std::exception& e) {
                metrics.record_non_inference_error("/v1/messages/count_tokens", "invalid_json");
                pico_sec::add_agent_cors_headers(res);
                res.status = 400;
                res.set_content(json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(),
                                "application/json; charset=utf-8");
            }
        };
        svr.Post("/v1/messages/count_tokens", handle_anth_count);
        svr.Post("/messages/count_tokens", handle_anth_count);

        auto handle_completions = [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::add_agent_cors_headers(res);
            if (!check_auth(req, res, false, true)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                release_request_body(req);
                metrics.record_non_inference_error("/v1/completions", "invalid_json");
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json; charset=utf-8");
                return;
            }
            release_request_body(req);
            const bool stream = jget<bool>(body, "stream", false);
            const std::string mon_id = metrics.monitor_begin("/v1/completions", jget<std::string>(body, "model", alias), body, stream);
            std::vector<int32_t> prompt_ids;
            if (body.contains("prompt") && body["prompt"].is_array() && !body["prompt"].empty() && body["prompt"][0].is_number_integer()) {
                if (body["prompt"].size() > static_cast<size_t>(eng.max_context())) {
                    metrics.record_non_inference_error("/v1/completions", "context_length_exceeded");
                    ojson err_j = {{"error", {{"message", "context_length_exceeded"}, {"type", "invalid_request_error"}}}};
                    metrics.monitor_set_json_response(mon_id, 400, err_j, "context_length_exceeded");
                    metrics.monitor_finish(mon_id, 400, ojson::object(), ojson::object(), "context_length_exceeded");
                    res.status = 400;
                    res.set_content(err_j.dump(), "application/json; charset=utf-8");
                    return;
                }
                prompt_ids.reserve(body["prompt"].size());
                for (const auto& t : body["prompt"]) {
                    if (!t.is_number_integer()) continue;
                    int64_t tid = t.get<int64_t>();
                    if (tid >= 0 && tid < muse::kVocab) prompt_ids.push_back(static_cast<int32_t>(tid));
                }
            } else {
                std::string prompt_str;
                if (body.contains("prompt")) {
                    if (body["prompt"].is_string()) prompt_str = body["prompt"].get<std::string>();
                    else if (body["prompt"].is_array() && !body["prompt"].empty() && body["prompt"][0].is_string())
                        prompt_str = body["prompt"][0].get<std::string>();
                }
                prompt_ids = tok.encode(prompt_str, true);
            }
            if ((int)prompt_ids.size() >= eng.max_context()) {
                metrics.record_non_inference_error("/v1/completions", "context_length_exceeded");
                ojson err_j = {{"error", {{"message", "context_length_exceeded"}, {"type", "invalid_request_error"}}}};
                metrics.monitor_set_json_response(mon_id, 400, err_j, "context_length_exceeded");
                metrics.monitor_finish(mon_id, 400, ojson::object(), ojson::object(), "context_length_exceeded");
                res.status = 400;
                res.set_content(err_j.dump(), "application/json");
                return;
            }
            muse::GenParams gp;
            gp.api  = "completions";
            gp.path = "/v1/completions";
            int req_max = jget<int>(body, "max_tokens", 1024);
            if (req_max <= 0) req_max = 1024;
            gp.max_tokens  = std::min(req_max, std::max(1, eng.max_context() - (int)prompt_ids.size() - 16));
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed = body.contains("seed") && body["seed"].is_number_integer()
                      ? body["seed"].get<uint64_t>()
                      : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
            const std::string cid = "cmpl-muse-" + std::to_string(++req_counter);
            const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();

            if (!stream) {
                body = json{};
                muse_http::RequestTracker trk(metrics, "/v1/completions", "completions", false);
                trk.on_engine_start();
                muse::GenStats st;
                auto out_ids = eng.generate(prompt_ids, gp, st, [&](int32_t) {
                    trk.on_token();
                    return !g_stop.load(std::memory_order_acquire);
                });
                std::string text = tok.decode(out_ids, true);
                trk.record_complete(to_end_stats(st), (int32_t)prompt_ids.size(), st.finish_reason, cid);
                metrics.monitor_append_delta(mon_id, text, "");
                ojson usage_j = {
                    {"prompt_tokens", st.prompt_tokens},
                    {"completion_tokens", st.completion_tokens},
                    {"total_tokens", st.prompt_tokens + st.completion_tokens}
                };
                ojson resp = {
                    {"id", cid},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", alias},
                    {"choices", ojson::array({{{"index", 0}, {"text", text}, {"finish_reason", st.finish_reason}}})},
                    {"usage", usage_j}
                };
                metrics.monitor_set_json_response(mon_id, 200, resp);
                metrics.monitor_finish(mon_id, 200, usage_j, ojson::object());
                res.set_content(resp.dump(), "application/json");
            } else {
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                auto sse_state = std::make_shared<SseCleanupState>();
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&eng, &tok, &alias, &metrics, sse_state, prompt_ids = std::move(prompt_ids), gp, cid, created, mon_id](size_t, httplib::DataSink& sink) -> bool {
                        auto finish_mon_once = [&](int code, const ojson& usage_j, const ojson& timings_j, const std::string& em = "") {
                            if (!sse_state->mon_finished.exchange(true, std::memory_order_acq_rel)) {
                                metrics.monitor_finish(mon_id, code, usage_j, timings_j, em);
                            }
                        };
                        static const char kPing[] = ": keepalive\n\n";
                        if (sse_state->cancelled.load(std::memory_order_acquire) ||
                            g_stop.load(std::memory_order_acquire) ||
                            !sink.write(kPing, sizeof(kPing) - 1)) {
                            finish_mon_once(499, ojson::object(), ojson::object(), "client_disconnected");
                            return false;
                        }
                        muse_http::RequestTracker trk(metrics, "/v1/completions", "completions", true);
                        trk.on_engine_start();
                        muse::GenStats st;
                        muse::IncrementalUTF8Decoder utf8;
                        bool dead = false;
                        int step_chk = 0;
                        eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                            trk.on_token();
                            if (sse_state->cancelled.load(std::memory_order_acquire) ||
                                g_stop.load(std::memory_order_acquire) ||
                                ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable())) {
                                dead = true;
                                return false;
                            }
                            if (tok.is_special(id)) return true;
                            std::string piece = utf8.feed(tok.decode_token(id));
                            if (piece.empty()) return true;
                            metrics.monitor_append_delta(mon_id, piece, "");
                            json chunk = {
                                {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                {"choices", json::array({{{"index", 0}, {"text", piece}, {"finish_reason", nullptr}}})}
                            };
                            std::string line = "data: " + chunk.dump() + "\n\n";
                            if (!sink.write(line.data(), line.size())) { dead = true; return false; }
                            return true;
                        });
                        if (dead) {
                            trk.record_cancelled();
                            finish_mon_once(499, ojson::object(), ojson::object(), "client_disconnected");
                            return false;
                        }
                        std::string tail = utf8.flush();
                        if (!tail.empty()) {
                            metrics.monitor_append_delta(mon_id, tail, "");
                            json chunk = {
                                {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                {"choices", json::array({{{"index", 0}, {"text", tail}, {"finish_reason", nullptr}}})}
                            };
                            std::string line = "data: " + chunk.dump() + "\n\n";
                            if (!sink.write(line.data(), line.size())) {
                                trk.record_cancelled();
                                finish_mon_once(499, ojson::object(), ojson::object(), "client_disconnected");
                                return false;
                            }
                        }
                        trk.record_complete(to_end_stats(st), (int32_t)prompt_ids.size(), st.finish_reason, cid);
                        ojson usage_j = {
                            {"prompt_tokens", st.prompt_tokens},
                            {"completion_tokens", st.completion_tokens},
                            {"total_tokens", st.prompt_tokens + st.completion_tokens}
                        };
                        finish_mon_once(200, usage_j, ojson::object());
                        json fin = {
                            {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                            {"choices", json::array({{{"index", 0}, {"text", ""}, {"finish_reason", st.finish_reason}}})},
                            {"usage", {
                                {"prompt_tokens", st.prompt_tokens},
                                {"completion_tokens", st.completion_tokens},
                                {"total_tokens", st.prompt_tokens + st.completion_tokens}
                            }}
                        };
                        std::string end_s = "data: " + fin.dump() + "\n\ndata: [DONE]\n\n";
                        if (!sink.write(end_s.data(), end_s.size())) return false;
                        sink.done();
                        return true;
                    },
                    [&metrics, sse_state, mon_id](bool) {
                        sse_state->cancelled.store(true, std::memory_order_release);
                        if (!sse_state->mon_finished.exchange(true, std::memory_order_acq_rel)) {
                            metrics.monitor_finish(mon_id, 499, ojson::object(), ojson::object(), "client_disconnected");
                        }
                    });
            }
        };
        svr.Post("/v1/completions", handle_completions);
        svr.Post("/completions", handle_completions);

        auto handle_chat_completions = [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::add_agent_cors_headers(res);
            if (!check_auth(req, res, false, true)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                release_request_body(req);
                metrics.record_non_inference_error("/v1/chat/completions", "invalid_json");
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            release_request_body(req);
            const bool stream = jget<bool>(body, "stream", false);
            const std::string mon_id = metrics.monitor_begin("/v1/chat/completions", jget<std::string>(body, "model", alias), body, stream);

            std::string eff = jget<std::string>(body, "reasoning_effort", "");
            if (eff.empty() && body.contains("reasoning") && body["reasoning"].is_object()) {
                eff = jget<std::string>(body["reasoning"], "effort", "");
            }
            if (eff.empty() && body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
                eff = jget<std::string>(body["chat_template_kwargs"], "reasoning_effort", "");
            }
            if (eff.empty() && body.contains("thinking") && body["thinking"].is_object()) {
                std::string ttype = jget<std::string>(body["thinking"], "type", "");
                if (ttype == "disabled") {
                    eff = "low";
                } else {
                    int btok = jget<int>(body["thinking"], "budget_tokens", 0);
                    if (btok > 0 && btok <= 2048)       eff = "low";
                    else if (btok > 0 && btok <= 8192)  eff = "medium";
                    else if (btok > 0 && btok <= 24576) eff = "high";
                }
            }
            if (eff.empty()) eff = effort;

            json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : json::array();
            if (body.contains("tool_choice")) {
                const auto& tc = body["tool_choice"];
                if (tc.is_string() && tc.get<std::string>() == "none") {
                    tools = json::array();
                } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object() &&
                           tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                    std::string forced = tc["function"]["name"].get<std::string>();
                    json filtered = json::array();
                    for (const auto& t : tools) {
                        const auto& fn = (t.is_object() && t.contains("function") && t["function"].is_object()) ? t["function"] : t;
                        if (fn.is_object() && fn.value("name", "") == forced) filtered.push_back(t);
                    }
                    if (!filtered.empty()) tools = std::move(filtered);
                }
            }
            json response_format = (body.contains("response_format") && body["response_format"].is_object())
                                       ? body["response_format"]
                                       : json::object();

            std::vector<std::string> stop_strs;
            if (body.contains("stop")) {
                if (body["stop"].is_string()) {
                    std::string s = body["stop"].get<std::string>();
                    if (!s.empty()) stop_strs.push_back(std::move(s));
                } else if (body["stop"].is_array()) {
                    for (const auto& item : body["stop"]) {
                        if (item.is_string()) {
                            std::string s = item.get<std::string>();
                            if (!s.empty()) stop_strs.push_back(std::move(s));
                        }
                    }
                }
            }

            bool include_usage = true;
            if (body.contains("stream_options") && body["stream_options"].is_object()) {
                include_usage = jget<bool>(body["stream_options"], "include_usage", true);
            }

            std::vector<int32_t> prompt_ids;
            std::vector<muse::PreprocessedImage> req_images;
            std::string mm_err;
            double vis_prep_sec = 0.0;
            if (!build_multimodal_prompt(body.value("messages", json::array()), tok, eff, tools, response_format,
                                         eng.has_vision(), prompt_ids, req_images, mm_err, &vis_prep_sec, false)) {
                const bool overloaded = (mm_err.rfind("VISION_OVERLOADED:", 0) == 0);
                const int code_st = overloaded ? 429 : 400;
                const std::string clean_msg = overloaded ? pico_sec::trim_ascii(std::string_view(mm_err).substr(18)) : mm_err;
                metrics.record_non_inference_error("/v1/chat/completions", overloaded ? "rate_limit_error" : "invalid_image");
                ojson err_j = {{"error", {{"message", clean_msg}, {"type", overloaded ? "rate_limit_error" : "invalid_request_error"}}}};
                metrics.monitor_set_json_response(mon_id, code_st, err_j, clean_msg);
                metrics.monitor_finish(mon_id, code_st, ojson::object(), ojson::object(), clean_msg);
                if (overloaded) res.set_header("Retry-After", "5");
                res.status = code_st;
                res.set_content(err_j.dump(), "application/json; charset=utf-8");
                return;
            }

            if ((int)prompt_ids.size() >= eng.max_context()) {
                metrics.record_non_inference_error("/v1/chat/completions", "context_length_exceeded");
                std::string em = "Prompt length (" + std::to_string(prompt_ids.size()) +
                                 ") exceeds max_context (" + std::to_string(eng.max_context()) + ")";
                ojson err_j = {{"error", {{"message", em}, {"type", "invalid_request_error"}, {"code", "context_length_exceeded"}}}};
                metrics.monitor_set_json_response(mon_id, 400, err_j, em);
                metrics.monitor_finish(mon_id, 400, ojson::object(), ojson::object(), em);
                res.status = 400;
                res.set_content(err_j.dump(), "application/json");
                return;
            }

            int req_max = -1;
            if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
                req_max = body["max_completion_tokens"].get<int>();
            } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
                req_max = body["max_tokens"].get<int>();
            }
            if (req_max <= 0) req_max = 16384;
            const int avail = std::max(1, eng.max_context() - (int)prompt_ids.size() - 16);

            muse::GenParams gp;
            gp.api         = "openai";
            gp.path        = "/v1/chat/completions";
            gp.max_tokens  = std::min(req_max, avail);
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed = body.contains("seed") && body["seed"].is_number_integer()
                      ? body["seed"].get<uint64_t>()
                      : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

            const std::string cid = "chatcmpl-muse-" + std::to_string(++req_counter);
            const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const size_t n_tools_in = tools.size();
            int32_t img_tok_sum = 0;
            for (const auto& im : req_images) img_tok_sum += im.num_merged_tokens();

            if (!stream) {
                body = json{};
                muse_http::RequestTracker trk(metrics, "/v1/chat/completions", "openai", false);
                if (!req_images.empty()) trk.record_vision_preprocess((int32_t)req_images.size(), img_tok_sum, vis_prep_sec);
                trk.on_engine_start();

                muse::GenStats st;
                MuseChannelParser parser;
                parser.set_tools(tools);
                std::string all_r, all_c, dr, dc;
                std::vector<muse::ParsedToolCall> all_tcs, dtcs;
                int reasoning_toks = 0;
                bool hit_stop = false;

                eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                    trk.on_token();
                    if (g_stop.load(std::memory_order_acquire)) return false;
                    bool was_self = (parser.state == MuseChannelParser::State::SelfBody);
                    parser.feed_token(id, tok, dr, dc, dtcs);
                    if (was_self || !dr.empty()) ++reasoning_toks;
                    if (!dr.empty() || !dc.empty()) metrics.monitor_append_delta(mon_id, dc, dr);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                    if (!stop_strs.empty() && !dc.empty()) {
                        for (const auto& s : stop_strs) {
                            size_t sp = all_c.find(s);
                            if (sp != std::string::npos) {
                                all_c.resize(sp);
                                hit_stop = true;
                                return false;
                            }
                        }
                    }
                    return true;
                }, req_images.empty() ? nullptr : &req_images);
                if (st.finish_reason == "error") {
                    const std::string em = st.error_msg.empty() ? "Vision or inference request error" : st.error_msg;
                    trk.record_error("invalid_request_error");
                    ojson err_j = {{"error", {{"message", em}, {"type", "invalid_request_error"}}}};
                    metrics.monitor_set_json_response(mon_id, 400, err_j, em);
                    metrics.monitor_finish(mon_id, 400, ojson::object(), ojson::object(), em);
                    res.status = 400;
                    res.set_content(err_j.dump(), "application/json; charset=utf-8");
                    return;
                }
                if (!hit_stop) {
                    parser.flush(dr, dc, dtcs);
                    if (!dr.empty() || !dc.empty()) metrics.monitor_append_delta(mon_id, dc, dr);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                }

                std::string fin = hit_stop ? "stop" : st.finish_reason;
                ojson msg = {{"role", "assistant"}};
                if (!all_r.empty()) msg["reasoning_content"] = all_r;
                if (!all_tcs.empty()) {
                    msg["content"] = all_c.empty() ? ojson(nullptr) : ojson(all_c);
                    ojson tc_arr = ojson::array();
                    for (const auto& tc : all_tcs) {
                        std::string tcid = next_call_id();
                        metrics.monitor_record_tool_call(mon_id, tcid, tc.name, tc.arguments_json);
                        tc_arr.push_back({
                            {"id", tcid},
                            {"type", "function"},
                            {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}
                        });
                    }
                    msg["tool_calls"] = std::move(tc_arr);
                    if (fin == "stop") fin = "tool_calls";
                } else {
                    msg["content"] = all_c;
                }

                double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                    ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                char lbuf[320];
                std::snprintf(lbuf, sizeof(lbuf),
                              "/v1/chat/completions stream=0 slot=%d imgs=%zu in=%d cached=%d out=%d tools=%zu tc=%zu vis=%.1fms pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s",
                              st.slot_id, req_images.size(), st.prompt_tokens, st.cached_tokens, st.completion_tokens,
                              n_tools_in, all_tcs.size(), st.vision_ms, st.prefill_ms, dec_tps, al, fin.c_str());
                metrics.log("req", "info", lbuf);
                trk.record_complete(to_end_stats(st), (int32_t)prompt_ids.size(), fin, cid);

                ojson usage_j = {
                    {"prompt_tokens", st.prompt_tokens},
                    {"completion_tokens", st.completion_tokens},
                    {"total_tokens", st.prompt_tokens + st.completion_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}},
                    {"completion_tokens_details", {{"reasoning_tokens", reasoning_toks}}}
                };
                ojson timings_j = {
                    {"vision_ms", st.vision_ms},
                    {"prefill_ms", st.prefill_ms},
                    {"decode_ms", st.decode_ms},
                    {"decode_tok_s", dec_tps},
                    {"spec_al", al}
                };
                ojson resp = {
                    {"id", cid},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", alias},
                    {"choices", ojson::array({{
                        {"index", 0},
                        {"message", std::move(msg)},
                        {"finish_reason", fin}
                    }})},
                    {"usage", usage_j},
                    {"timings", timings_j}
                };
                metrics.monitor_set_json_response(mon_id, 200, resp);
                metrics.monitor_finish(mon_id, 200, usage_j, timings_j);
                res.set_header("x-reasoning-included", "1");
                res.set_content(resp.dump(), "application/json");
            } else {
                body = json{};
                res.set_header("x-reasoning-included", "1");
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                auto sse_state = std::make_shared<SseCleanupState>();
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&eng, &tok, &alias, &metrics, &next_call_id, sse_state,
                     prompt_ids = std::move(prompt_ids), req_images = std::move(req_images),
                     tools = std::move(tools), stop_strs = std::move(stop_strs),
                     gp, cid, created, include_usage, n_tools_in, mon_id, img_tok_sum, vis_prep_sec](size_t, httplib::DataSink& sink) -> bool {
                        auto finish_mon_once = [&](int code, const ojson& usage_j, const ojson& timings_j, const std::string& em = "") {
                            if (!sse_state->mon_finished.exchange(true, std::memory_order_acq_rel)) {
                                metrics.monitor_finish(mon_id, code, usage_j, timings_j, em);
                            }
                        };
                        static const char kPing[] = ": keepalive\n\n";
                        if (sse_state->cancelled.load(std::memory_order_acquire) ||
                            g_stop.load(std::memory_order_acquire) ||
                            !sink.write(kPing, sizeof(kPing) - 1)) {
                            finish_mon_once(499, ojson::object(), ojson::object(), "client_disconnected");
                            return false;
                        }
                        muse_http::RequestTracker trk(metrics, "/v1/chat/completions", "openai", true);
                        if (!req_images.empty()) trk.record_vision_preprocess((int32_t)req_images.size(), img_tok_sum, vis_prep_sec);
                        trk.on_engine_start();

                        MuseChannelParser parser;
                        parser.set_tools(tools);
                        muse::GenStats st;
                        bool sent_role = false;
                        bool had_tool_calls = false;
                        bool hit_stop = false;
                        bool client_dead = false;
                        int tc_index = 0;
                        int reasoning_toks = 0;
                        std::string stop_buf;
                        size_t max_stop_len = 0;
                        for (const auto& s : stop_strs) max_stop_len = std::max(max_stop_len, s.size());

                        auto send_delta = [&](json delta, const json& fin_reason = nullptr) -> bool {
                            if (!sent_role && !delta.empty()) {
                                delta["role"] = "assistant";
                                sent_role = true;
                            }
                            json chunk = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", alias},
                                {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", fin_reason}}})}
                            };
                            std::string line = "data: " + chunk.dump() + "\n\n";
                            if (!sink.write(line.data(), line.size())) {
                                client_dead = true;
                                return false;
                            }
                            return true;
                        };

                        auto emit_content = [&](const std::string& dc) -> bool {
                            if (dc.empty()) return true;
                            if (stop_strs.empty()) {
                                metrics.monitor_append_delta(mon_id, dc, "");
                                return send_delta(json{{"content", dc}});
                            }
                            stop_buf += dc;
                            size_t best_pos = std::string::npos;
                            for (const auto& s : stop_strs) {
                                size_t sp = stop_buf.find(s);
                                if (sp != std::string::npos && sp < best_pos) best_pos = sp;
                            }
                            if (best_pos != std::string::npos) {
                                hit_stop = true;
                                if (best_pos > 0) {
                                    std::string sub = stop_buf.substr(0, best_pos);
                                    metrics.monitor_append_delta(mon_id, sub, "");
                                    if (!send_delta(json{{"content", std::move(sub)}})) return false;
                                }
                                stop_buf.clear();
                                return false;
                            }
                            if (stop_buf.size() >= max_stop_len) {
                                size_t emit_len = stop_buf.size() - (max_stop_len - 1);
                                std::string piece = stop_buf.substr(0, emit_len);
                                stop_buf.erase(0, emit_len);
                                metrics.monitor_append_delta(mon_id, piece, "");
                                return send_delta(json{{"content", std::move(piece)}});
                            }
                            return true;
                        };

                        auto emit_tcs = [&](const std::vector<muse::ParsedToolCall>& dtcs) -> bool {
                            for (const auto& tc : dtcs) {
                                had_tool_calls = true;
                                std::string tcid = next_call_id();
                                metrics.monitor_record_tool_call(mon_id, tcid, tc.name, tc.arguments_json);
                                json delta = {
                                    {"tool_calls", json::array({{
                                        {"index", tc_index++},
                                        {"id", tcid},
                                        {"type", "function"},
                                        {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}
                                    }})}
                                };
                                if (!send_delta(std::move(delta))) return false;
                            }
                            return true;
                        };

                        std::string recent_r;
                        int step_chk = 0;
                        eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                            trk.on_token();
                            if (sse_state->cancelled.load(std::memory_order_acquire) ||
                                g_stop.load(std::memory_order_acquire) ||
                                ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable())) {
                                client_dead = true;
                                return false;
                            }
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            bool was_self = (parser.state == MuseChannelParser::State::SelfBody);
                            parser.feed_token(id, tok, dr, dc, dtcs);
                            if (was_self || !dr.empty()) ++reasoning_toks;
                            if (!dr.empty()) {
                                metrics.monitor_append_delta(mon_id, "", dr);
                                recent_r += dr;
                                if (recent_r.size() > 2048) recent_r.erase(0, recent_r.size() - 1536);
                                if (reasoning_toks > 2048 && recent_r.size() >= 600) {
                                    std::string_view tail(recent_r.data() + recent_r.size() - 120, 120);
                                    int reps = 0;
                                    size_t pos = 0;
                                    while ((pos = recent_r.find(tail, pos)) != std::string::npos) {
                                        ++reps;
                                        pos += tail.size();
                                    }
                                    if (reps >= 4) return false;
                                }
                                if (!send_delta(json{{"reasoning_content", std::move(dr)}})) return false;
                            }
                            if (!dc.empty() && !emit_content(dc)) return false;
                            if (!dtcs.empty() && !emit_tcs(dtcs)) return false;
                            return true;
                        }, req_images.empty() ? nullptr : &req_images);

                        if (!client_dead && !hit_stop) {
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.flush(dr, dc, dtcs);
                            if (!dr.empty()) {
                                metrics.monitor_append_delta(mon_id, "", dr);
                                (void)send_delta(json{{"reasoning_content", std::move(dr)}});
                            }
                            if (!dc.empty()) (void)emit_content(dc);
                            if (!stop_buf.empty() && !hit_stop) {
                                metrics.monitor_append_delta(mon_id, stop_buf, "");
                                (void)send_delta(json{{"content", stop_buf}});
                                stop_buf.clear();
                            }
                            if (!dtcs.empty()) (void)emit_tcs(dtcs);
                        }

                        std::string fin = hit_stop ? "stop" : st.finish_reason;
                        if (had_tool_calls && fin == "stop") fin = "tool_calls";

                        double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                            ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                        double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                        char lbuf[320];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "/v1/chat/completions stream=1 slot=%d imgs=%zu in=%d cached=%d out=%d tools=%zu tc=%d vis=%.1fms pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s%s",
                                      st.slot_id, req_images.size(), st.prompt_tokens, st.cached_tokens, st.completion_tokens,
                                      n_tools_in, tc_index, st.vision_ms, st.prefill_ms, dec_tps, al, fin.c_str(), client_dead ? " CANCELLED" : "");
                        metrics.log("req", "info", lbuf);

                        ojson usage_j = {
                            {"prompt_tokens", st.prompt_tokens},
                            {"completion_tokens", st.completion_tokens},
                            {"total_tokens", st.prompt_tokens + st.completion_tokens},
                            {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}},
                            {"completion_tokens_details", {{"reasoning_tokens", reasoning_toks}}}
                        };
                        ojson timings_j = {
                            {"vision_ms", st.vision_ms},
                            {"prefill_ms", st.prefill_ms},
                            {"decode_ms", st.decode_ms},
                            {"decode_tok_s", dec_tps},
                            {"spec_al", al}
                        };

                        if (client_dead) {
                            trk.record_cancelled();
                            finish_mon_once(499, usage_j, timings_j, "client_disconnected");
                            return false;
                        }
                        if (st.finish_reason == "error") {
                            const std::string em = st.error_msg.empty() ? "Vision or inference request error" : st.error_msg;
                            trk.record_error("invalid_request_error");
                            finish_mon_once(400, usage_j, timings_j, em);
                            json err_ev = {{"error", {{"message", em}, {"type", "invalid_request_error"}}}};
                            std::string eline = "data: " + err_ev.dump() + "\n\ndata: [DONE]\n\n";
                            if (!sink.write(eline.data(), eline.size())) return false;
                            sink.done();
                            return true;
                        }
                        trk.record_complete(to_end_stats(st), (int32_t)prompt_ids.size(), fin, cid);
                        finish_mon_once(200, usage_j, timings_j);
                        if (!send_delta(json::object(), fin)) return false;
                        if (include_usage) {
                            json uchunk = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", alias},
                                {"choices", json::array()},
                                {"usage", {
                                    {"prompt_tokens", st.prompt_tokens},
                                    {"completion_tokens", st.completion_tokens},
                                    {"total_tokens", st.prompt_tokens + st.completion_tokens},
                                    {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}},
                                    {"completion_tokens_details", {{"reasoning_tokens", reasoning_toks}}}
                                }},
                                {"timings", {
                                    {"vision_ms", st.vision_ms},
                                    {"prefill_ms", st.prefill_ms},
                                    {"decode_ms", st.decode_ms},
                                    {"decode_tok_s", dec_tps},
                                    {"spec_al", al}
                                }}
                            };
                            std::string uline = "data: " + uchunk.dump() + "\n\n";
                            if (!sink.write(uline.data(), uline.size())) return false;
                        }
                        static const char kDone[] = "data: [DONE]\n\n";
                        if (!sink.write(kDone, sizeof(kDone) - 1)) return false;
                        sink.done();
                        return true;
                    },
                    [&metrics, sse_state, mon_id](bool) {
                        sse_state->cancelled.store(true, std::memory_order_release);
                        if (!sse_state->mon_finished.exchange(true, std::memory_order_acq_rel)) {
                            metrics.monitor_finish(mon_id, 499, ojson::object(), ojson::object(), "client_disconnected");
                        }
                    });
            }
        };
        svr.Post("/v1/chat/completions", handle_chat_completions);
        svr.Post("/chat/completions", handle_chat_completions);

        // Native Anthropic Claude Code Messages API (/v1/messages)
        auto handle_messages = [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::add_agent_cors_headers(res);
            if (!check_auth(req, res, true, true)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                release_request_body(req);
                metrics.record_non_inference_error("/v1/messages", "invalid_json");
                res.status = 400;
                res.set_content(json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(), "application/json");
                return;
            }
            release_request_body(req);
            const bool stream = jget<bool>(body, "stream", false);
            const std::string req_model = jget<std::string>(body, "model", alias);
            const std::string mon_id = metrics.monitor_begin("/v1/messages", req_model, body, stream);

            json msgs = json::array();
            if (body.contains("system")) {
                if (body["system"].is_string()) {
                    std::string s = body["system"].get<std::string>();
                    if (!s.empty()) msgs.push_back({{"role", "system"}, {"content", std::move(s)}});
                } else if (body["system"].is_array()) {
                    std::string s;
                    for (const auto& blk : body["system"]) {
                        if (blk.is_object() && blk.value("type", "text") == "text" && blk.contains("text") && blk["text"].is_string()) {
                            if (!s.empty()) s += "\n";
                            s += blk["text"].get<std::string>();
                        }
                    }
                    if (!s.empty()) msgs.push_back({{"role", "system"}, {"content", std::move(s)}});
                }
            }
            if (body.contains("messages") && body["messages"].is_array()) {
                for (const auto& m : body["messages"]) {
                    if (!m.is_object()) continue;
                    std::string role = m.value("role", "user");
                    if (!m.contains("content") || m["content"].is_string()) {
                        msgs.push_back({{"role", role}, {"content", m.value("content", "")}});
                        continue;
                    }
                    if (!m["content"].is_array()) continue;
                    std::string text_acc, think_acc;
                    json user_parts = json::array();
                    bool has_img_parts = false;
                    json tc_arr = json::array();
                    std::vector<json> tool_results;
                    for (const auto& blk : m["content"]) {
                        if (!blk.is_object()) continue;
                        std::string btype = blk.value("type", "");
                        if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                            std::string t = blk["text"].get<std::string>();
                            text_acc += t;
                            user_parts.push_back({{"type", "text"}, {"text", std::move(t)}});
                        } else if (btype == "image") {
                            has_img_parts = true;
                            user_parts.push_back(blk);
                        } else if (btype == "thinking" && blk.contains("thinking") && blk["thinking"].is_string()) {
                            think_acc += blk["thinking"].get<std::string>();
                        } else if (btype == "tool_use") {
                            std::string tid = blk.value("id", next_call_id());
                            std::string tname = blk.value("name", "");
                            std::string targs = (blk.contains("input") && blk["input"].is_object()) ? blk["input"].dump() : "{}";
                            tc_arr.push_back({{"id", tid}, {"type", "function"}, {"function", {{"name", tname}, {"arguments", targs}}}});
                        } else if (btype == "tool_result") {
                            std::string tid = blk.value("tool_use_id", "");
                            std::string rtxt;
                            if (blk.contains("content")) {
                                if (blk["content"].is_string()) rtxt = blk["content"].get<std::string>();
                                else if (blk["content"].is_array()) {
                                    for (const auto& sub : blk["content"]) {
                                        if (sub.is_object() && sub.contains("text") && sub["text"].is_string()) {
                                            if (!rtxt.empty()) rtxt += "\n";
                                            rtxt += sub["text"].get<std::string>();
                                        }
                                    }
                                } else rtxt = blk["content"].dump();
                            }
                            tool_results.push_back({{"role", "tool"}, {"tool_call_id", tid}, {"content", rtxt}});
                        }
                    }
                    if (role == "assistant") {
                        json am = {{"role", "assistant"}, {"content", text_acc}};
                        if (!think_acc.empty()) am["reasoning_content"] = think_acc;
                        if (!tc_arr.empty()) am["tool_calls"] = std::move(tc_arr);
                        msgs.push_back(std::move(am));
                    } else {
                        for (auto& tr : tool_results) msgs.push_back(std::move(tr));
                        if (has_img_parts) {
                            msgs.push_back({{"role", "user"}, {"content", std::move(user_parts)}});
                        } else if (!text_acc.empty() || tool_results.empty()) {
                            msgs.push_back({{"role", "user"}, {"content", text_acc}});
                        }
                    }
                }
            }

            json tools = json::array();
            if (body.contains("tools") && body["tools"].is_array()) {
                for (const auto& t : body["tools"]) {
                    if (!t.is_object()) continue;
                    std::string tname = t.value("name", "");
                    if (tname.empty()) continue;
                    json params = t.contains("input_schema") ? t["input_schema"]
                                : (t.contains("parameters") ? t["parameters"] : json::object());
                    tools.push_back({{"type", "function"}, {"function", {
                        {"name", tname},
                        {"description", t.value("description", "")},
                        {"parameters", std::move(params)}
                    }}});
                }
            }
            if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
                std::string tctype = body["tool_choice"].value("type", "");
                if (tctype == "none") tools = json::array();
                else if (tctype == "tool") {
                    std::string forced = body["tool_choice"].value("name", "");
                    json filtered = json::array();
                    for (const auto& t : tools) {
                        if (t["function"].value("name", "") == forced) filtered.push_back(t);
                    }
                    if (!filtered.empty()) tools = std::move(filtered);
                }
            }

            std::string eff = jget<std::string>(body, "reasoning_effort", "");
            bool emit_thinking = true;
            if (body.contains("thinking") && body["thinking"].is_object()) {
                std::string ttype = jget<std::string>(body["thinking"], "type", "");
                if (ttype == "disabled") {
                    eff = "low";
                    emit_thinking = false;
                } else {
                    int btok = jget<int>(body["thinking"], "budget_tokens", 0);
                    if (btok > 0 && btok <= 2048)       eff = "low";
                    else if (btok > 0 && btok <= 8192)  eff = "medium";
                    else if (btok > 0 && btok <= 24576) eff = "high";
                    else if (btok > 24576)              eff = "xhigh";
                }
            }
            if (eff.empty()) eff = effort;

            std::vector<std::string> stop_strs;
            if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
                for (const auto& item : body["stop_sequences"]) {
                    if (item.is_string() && !item.get<std::string>().empty())
                        stop_strs.push_back(item.get<std::string>());
                }
            }

            std::vector<int32_t> prompt_ids;
            std::vector<muse::PreprocessedImage> req_images;
            std::string mm_err;
            double vis_prep_sec = 0.0;
            if (!build_multimodal_prompt(msgs, tok, eff, tools, json::object(), eng.has_vision(), prompt_ids, req_images, mm_err, &vis_prep_sec, false)) {
                const bool overloaded = (mm_err.rfind("VISION_OVERLOADED:", 0) == 0);
                const int code_st = overloaded ? 429 : 400;
                const std::string clean_msg = overloaded ? pico_sec::trim_ascii(std::string_view(mm_err).substr(18)) : mm_err;
                metrics.record_non_inference_error("/v1/messages", overloaded ? "rate_limit_error" : "invalid_image");
                ojson err_j = {{"type", "error"}, {"error", {{"type", overloaded ? "rate_limit_error" : "invalid_request_error"}, {"message", clean_msg}}}};
                metrics.monitor_set_json_response(mon_id, code_st, err_j, clean_msg);
                metrics.monitor_finish(mon_id, code_st, ojson::object(), ojson::object(), clean_msg);
                if (overloaded) res.set_header("Retry-After", "5");
                res.status = code_st;
                res.set_content(err_j.dump(), "application/json; charset=utf-8");
                return;
            }
            if ((int)prompt_ids.size() >= eng.max_context()) {
                metrics.record_non_inference_error("/v1/messages", "context_length_exceeded");
                std::string em = "Prompt length exceeds max_context (" + std::to_string(eng.max_context()) + ")";
                ojson err_j = {{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", em}}}};
                metrics.monitor_set_json_response(mon_id, 400, err_j, em);
                metrics.monitor_finish(mon_id, 400, ojson::object(), ojson::object(), em);
                res.status = 400;
                res.set_content(err_j.dump(), "application/json");
                return;
            }

            int req_max = jget<int>(body, "max_tokens", 16384);
            if (req_max <= 0) req_max = 16384;
            muse::GenParams gp;
            gp.api         = "anthropic";
            gp.path        = "/v1/messages";
            gp.max_tokens  = std::min(req_max, std::max(1, eng.max_context() - (int)prompt_ids.size() - 16));
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

            const std::string mid = "msg_muse_" + std::to_string(++req_counter);
            int32_t img_tok_sum = 0;
            for (const auto& im : req_images) img_tok_sum += im.num_merged_tokens();
            auto next_toolu_id = [&tc_counter]() -> std::string {
                char buf[40];
                uint64_t seq = ++tc_counter;
                std::snprintf(buf, sizeof(buf), "toolu_muse_%08llx", (unsigned long long)seq);
                return std::string(buf);
            };

            if (!stream) {
                body = json{};
                muse_http::RequestTracker trk(metrics, "/v1/messages", "anthropic", false);
                if (!req_images.empty()) trk.record_vision_preprocess((int32_t)req_images.size(), img_tok_sum, vis_prep_sec);
                trk.on_engine_start();

                muse::GenStats st;
                MuseChannelParser parser;
                parser.set_tools(tools);
                std::string all_r, all_c, dr, dc;
                std::vector<muse::ParsedToolCall> all_tcs, dtcs;
                bool hit_stop = false;
                std::string matched_stop_seq;
                eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                    trk.on_token();
                    if (g_stop.load(std::memory_order_acquire)) return false;
                    parser.feed_token(id, tok, dr, dc, dtcs);
                    if (!dr.empty() || !dc.empty()) metrics.monitor_append_delta(mon_id, dc, dr);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                    if (!stop_strs.empty() && !dc.empty()) {
                        size_t best_pos = std::string::npos;
                        for (const auto& s : stop_strs) {
                            size_t sp = all_c.find(s);
                            if (sp != std::string::npos && sp < best_pos) {
                                best_pos = sp;
                                matched_stop_seq = s;
                            }
                        }
                        if (best_pos != std::string::npos) {
                            all_c.resize(best_pos);
                            hit_stop = true;
                            return false;
                        }
                    }
                    return true;
                }, req_images.empty() ? nullptr : &req_images);
                if (st.finish_reason == "error") {
                    const std::string em = st.error_msg.empty() ? "Vision or inference request error" : st.error_msg;
                    trk.record_error("invalid_request_error");
                    ojson err_j = {{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", em}}}};
                    metrics.monitor_set_json_response(mon_id, 400, err_j, em);
                    metrics.monitor_finish(mon_id, 400, ojson::object(), ojson::object(), em);
                    res.status = 400;
                    res.set_content(err_j.dump(), "application/json; charset=utf-8");
                    return;
                }
                if (!hit_stop) {
                    parser.flush(dr, dc, dtcs);
                    if (!dr.empty() || !dc.empty()) metrics.monitor_append_delta(mon_id, dc, dr);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                }
                ojson content_arr = ojson::array();
                if (emit_thinking && !all_r.empty()) {
                    content_arr.push_back({{"type", "thinking"}, {"thinking", all_r}, {"signature", "pico-muse-thinking"}});
                }
                if (!all_c.empty() || all_tcs.empty()) {
                    content_arr.push_back({{"type", "text"}, {"text", all_c}});
                }
                for (const auto& tc : all_tcs) {
                    ojson inp = ojson::object();
                    try { inp = ojson::parse(tc.arguments_json); } catch (...) {}
                    std::string tid = next_toolu_id();
                    metrics.monitor_record_tool_call(mon_id, tid, tc.name, tc.arguments_json);
                    content_arr.push_back({{"type", "tool_use"}, {"id", tid}, {"name", tc.name}, {"input", std::move(inp)}});
                }
                std::string stop_reason = !all_tcs.empty() ? "tool_use"
                                        : (hit_stop ? "stop_sequence"
                                        : (st.finish_reason == "length" ? "max_tokens" : "end_turn"));
                double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                    ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                char lbuf[280];
                std::snprintf(lbuf, sizeof(lbuf),
                              "/v1/messages stream=0 slot=%d imgs=%zu in=%d cached=%d out=%d tc=%zu vis=%.1fms pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s",
                              st.slot_id, req_images.size(), st.prompt_tokens, st.cached_tokens, st.completion_tokens,
                              all_tcs.size(), st.vision_ms, st.prefill_ms, dec_tps, al, stop_reason.c_str());
                metrics.log("req", "info", lbuf);
                trk.record_complete(to_end_stats(st), (int32_t)prompt_ids.size(), stop_reason, mid);

                ojson usage_j = {
                    {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                    {"cache_creation_input_tokens", 0},
                    {"cache_read_input_tokens", st.cached_tokens},
                    {"output_tokens", st.completion_tokens}
                };
                ojson timings_j = {
                    {"vision_ms", st.vision_ms},
                    {"prefill_ms", st.prefill_ms},
                    {"decode_ms", st.decode_ms},
                    {"decode_tok_s", dec_tps},
                    {"spec_al", al}
                };
                ojson resp = {
                    {"id", mid},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"model", req_model},
                    {"content", std::move(content_arr)},
                    {"stop_reason", stop_reason},
                    {"stop_sequence", hit_stop ? ojson(matched_stop_seq) : ojson(nullptr)},
                    {"usage", usage_j}
                };
                metrics.monitor_set_json_response(mon_id, 200, resp);
                metrics.monitor_finish(mon_id, 200, usage_j, timings_j);
                res.set_content(resp.dump(), "application/json");
            } else {
                body = json{};
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                auto sse_state = std::make_shared<SseCleanupState>();
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&eng, &tok, &metrics, next_toolu_id, sse_state,
                     prompt_ids = std::move(prompt_ids), req_images = std::move(req_images),
                     tools = std::move(tools), stop_strs = std::move(stop_strs),
                     gp, mid, req_model, emit_thinking, mon_id, img_tok_sum, vis_prep_sec](size_t, httplib::DataSink& sink) -> bool {
                        auto finish_mon_once = [&](int code, const ojson& usage_j, const ojson& timings_j, const std::string& em = "") {
                            if (!sse_state->mon_finished.exchange(true, std::memory_order_acq_rel)) {
                                metrics.monitor_finish(mon_id, code, usage_j, timings_j, em);
                            }
                        };
                        auto write_ev = [&](const char* ev, const json& data) -> bool {
                            std::string s = std::string("event: ") + ev + "\ndata: " + data.dump() + "\n\n";
                            return sink.write(s.data(), s.size());
                        };
                        if (sse_state->cancelled.load(std::memory_order_acquire) ||
                            g_stop.load(std::memory_order_acquire) ||
                            !write_ev("ping", json{{"type", "ping"}})) {
                            finish_mon_once(499, ojson::object(), ojson::object(), "client_disconnected");
                            return false;
                        }
                        muse_http::RequestTracker trk(metrics, "/v1/messages", "anthropic", true);
                        if (!req_images.empty()) trk.record_vision_preprocess((int32_t)req_images.size(), img_tok_sum, vis_prep_sec);
                        trk.on_engine_start();

                        MuseChannelParser parser;
                        parser.set_tools(tools);
                        muse::GenStats st;
                        bool started_msg = false;
                        int blk_idx = -1;
                        int open_kind = 0; // 0=none, 1=thinking, 2=text
                        bool had_tools = false;
                        bool hit_stop = false;
                        bool client_dead = false;
                        std::string matched_stop_seq;
                        std::string stop_buf;
                        size_t max_stop_len = 0;
                        for (const auto& s : stop_strs) max_stop_len = std::max(max_stop_len, s.size());

                        auto ensure_msg_start = [&]() -> bool {
                            if (started_msg) return true;
                            started_msg = true;
                            int uncached = std::max(0, (int)prompt_ids.size());
                            return write_ev("message_start", json{
                                {"type", "message_start"},
                                {"message", {
                                    {"id", mid}, {"type", "message"}, {"role", "assistant"},
                                    {"model", req_model}, {"content", json::array()},
                                    {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                    {"usage", {{"input_tokens", uncached}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", 0}, {"output_tokens", 0}}}
                                }}
                            });
                        };
                        auto close_open = [&]() -> bool {
                            if (open_kind == 0) return true;
                            if (open_kind == 1) {
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "signature_delta"}, {"signature", "pico-muse-thinking"}}}}))
                                    return false;
                            }
                            open_kind = 0;
                            return write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}});
                        };
                        auto send_text_raw = [&](const std::string& txt) -> bool {
                            if (txt.empty()) return true;
                            metrics.monitor_append_delta(mon_id, txt, "");
                            if (!ensure_msg_start()) { client_dead = true; return false; }
                            if (open_kind != 2) {
                                if (!close_open()) { client_dead = true; return false; }
                                ++blk_idx; open_kind = 2;
                                if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}})) { client_dead = true; return false; }
                            }
                            if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "text_delta"}, {"text", txt}}}})) { client_dead = true; return false; }
                            return true;
                        };
                        auto emit_text = [&](const std::string& dc) -> bool {
                            if (dc.empty()) return true;
                            if (stop_strs.empty()) return send_text_raw(dc);
                            stop_buf += dc;
                            size_t best_pos = std::string::npos;
                            for (const auto& s : stop_strs) {
                                size_t sp = stop_buf.find(s);
                                if (sp != std::string::npos && sp < best_pos) {
                                    best_pos = sp;
                                    matched_stop_seq = s;
                                }
                            }
                            if (best_pos != std::string::npos) {
                                hit_stop = true;
                                if (best_pos > 0) {
                                    if (!send_text_raw(stop_buf.substr(0, best_pos))) return false;
                                }
                                stop_buf.clear();
                                return false;
                            }
                            if (stop_buf.size() >= max_stop_len) {
                                size_t emit_len = stop_buf.size() - (max_stop_len - 1);
                                std::string piece = stop_buf.substr(0, emit_len);
                                stop_buf.erase(0, emit_len);
                                return send_text_raw(piece);
                            }
                            return true;
                        };

                        int step_chk = 0;
                        eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                            trk.on_token();
                            if (sse_state->cancelled.load(std::memory_order_acquire) ||
                                g_stop.load(std::memory_order_acquire) ||
                                ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable())) {
                                client_dead = true;
                                return false;
                            }
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.feed_token(id, tok, dr, dc, dtcs);
                            if (emit_thinking && !dr.empty()) {
                                metrics.monitor_append_delta(mon_id, "", dr);
                                if (!ensure_msg_start()) { client_dead = true; return false; }
                                if (open_kind != 1) {
                                    if (!close_open()) { client_dead = true; return false; }
                                    ++blk_idx; open_kind = 1;
                                    if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}})) { client_dead = true; return false; }
                                }
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}})) { client_dead = true; return false; }
                            }
                            if (!dc.empty() && !emit_text(dc)) return false;
                            for (const auto& tc : dtcs) {
                                if (!stop_buf.empty()) {
                                    std::string rem = std::move(stop_buf);
                                    stop_buf.clear();
                                    if (!send_text_raw(rem)) return false;
                                }
                                had_tools = true;
                                if (!ensure_msg_start() || !close_open()) { client_dead = true; return false; }
                                ++blk_idx;
                                std::string tid = next_toolu_id();
                                metrics.monitor_record_tool_call(mon_id, tid, tc.name, tc.arguments_json);
                                if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "tool_use"}, {"id", tid}, {"name", tc.name}, {"input", json::object()}}}})) { client_dead = true; return false; }
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}})) { client_dead = true; return false; }
                                if (!write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}})) { client_dead = true; return false; }
                            }
                            return true;
                        }, req_images.empty() ? nullptr : &req_images);

                        double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                            ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                        double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                        ojson usage_j = {
                            {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                            {"cache_read_input_tokens", st.cached_tokens},
                            {"output_tokens", st.completion_tokens}
                        };
                        ojson timings_j = {
                            {"vision_ms", st.vision_ms},
                            {"prefill_ms", st.prefill_ms},
                            {"decode_ms", st.decode_ms},
                            {"decode_tok_s", dec_tps},
                            {"spec_al", al}
                        };

                        if (client_dead) {
                            char lbuf[280];
                            std::snprintf(lbuf, sizeof(lbuf),
                                          "/v1/messages stream=1 slot=%d imgs=%zu in=%d cached=%d out=%d vis=%.1fms pf=%.1fms dec=%.1ft/s AL=%.2f fin=cancelled CANCELLED",
                                          st.slot_id, req_images.size(), st.prompt_tokens, st.cached_tokens, st.completion_tokens,
                                          st.vision_ms, st.prefill_ms, dec_tps, al);
                            metrics.log("req", "info", lbuf);
                            trk.record_cancelled();
                            finish_mon_once(499, usage_j, timings_j, "client_disconnected");
                            return false;
                        }
                        if (st.finish_reason == "error") {
                            const std::string em = st.error_msg.empty() ? "Vision or inference request error" : st.error_msg;
                            trk.record_error("invalid_request_error");
                            finish_mon_once(400, usage_j, timings_j, em);
                            if (!write_ev("error", json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", em}}}})) return false;
                            sink.done();
                            return true;
                        }

                        if (!hit_stop) {
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.flush(dr, dc, dtcs);
                            if (emit_thinking && !dr.empty()) {
                                metrics.monitor_append_delta(mon_id, "", dr);
                                (void)ensure_msg_start();
                                if (open_kind != 1) { (void)close_open(); ++blk_idx; open_kind = 1; (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}}); }
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}});
                            }
                            if (!dc.empty()) (void)emit_text(dc);
                            if (!hit_stop && !stop_buf.empty()) {
                                (void)send_text_raw(stop_buf);
                                stop_buf.clear();
                            }
                            for (const auto& tc : dtcs) {
                                had_tools = true;
                                (void)ensure_msg_start(); (void)close_open(); ++blk_idx;
                                std::string tid = next_toolu_id();
                                metrics.monitor_record_tool_call(mon_id, tid, tc.name, tc.arguments_json);
                                (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "tool_use"}, {"id", tid}, {"name", tc.name}, {"input", json::object()}}}});
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}});
                                (void)write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}});
                            }
                        }

                        std::string stop_reason = had_tools ? "tool_use"
                                                : (hit_stop ? "stop_sequence"
                                                : (st.finish_reason == "length" ? "max_tokens" : "end_turn"));
                        char lbuf[280];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "/v1/messages stream=1 slot=%d imgs=%zu in=%d cached=%d out=%d vis=%.1fms pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s",
                                      st.slot_id, req_images.size(), st.prompt_tokens, st.cached_tokens, st.completion_tokens,
                                      st.vision_ms, st.prefill_ms, dec_tps, al, stop_reason.c_str());
                        metrics.log("req", "info", lbuf);

                        trk.record_complete(to_end_stats(st), (int32_t)prompt_ids.size(), stop_reason, mid);
                        finish_mon_once(200, usage_j, timings_j);
                        if (!ensure_msg_start()) return false;
                        if (blk_idx < 0 && !had_tools) {
                            ++blk_idx; open_kind = 2;
                            if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}})) return false;
                        }
                        if (!close_open()) return false;
                        if (!write_ev("message_delta", json{
                            {"type", "message_delta"},
                            {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", hit_stop ? json(matched_stop_seq) : json(nullptr)}}},
                            {"usage", {
                                {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                                {"cache_read_input_tokens", st.cached_tokens},
                                {"output_tokens", st.completion_tokens}
                            }}
                        })) return false;
                        if (!write_ev("message_stop", json{{"type", "message_stop"}})) return false;
                        sink.done();
                        return true;
                    },
                    [&metrics, sse_state, mon_id](bool) {
                        sse_state->cancelled.store(true, std::memory_order_release);
                        if (!sse_state->mon_finished.exchange(true, std::memory_order_acq_rel)) {
                            metrics.monitor_finish(mon_id, 499, ojson::object(), ojson::object(), "client_disconnected");
                        }
                    });
            }
        };
        svr.Post("/v1/messages", handle_messages);
        svr.Post("/messages", handle_messages);

        std::atomic<bool> sig_watcher_exit{false};
        std::thread sig_watcher([&]() {
            while (!sig_watcher_exit.load(std::memory_order_acquire)) {
                if (g_sig_received) {
                    g_stop.store(true, std::memory_order_release);
                    eng.cancel_all();
                    svr.stop();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });

        svr.listen(host, port);
        g_stop.store(true, std::memory_order_release);
        eng.cancel_all();
        sig_watcher_exit.store(true, std::memory_order_release);
        if (sig_watcher.joinable()) sig_watcher.join();
        metrics.stop_sampler();
        return 0;
    }

    printf("Loaded successfully! Use --test-forward, --test-ablation, --bench, --bench-prefill, or --serve-http.\n");
    return 0;
}
