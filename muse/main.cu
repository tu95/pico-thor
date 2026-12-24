#include "common.cuh"
#include "chat_template.hpp"
#include "engine.cuh"
#include "tokenizer.hpp"
#include "vision_prep.hpp"

#include "httplib.h"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;
using muse::render_muse_chat_prompt;
using muse::MuseChannelParser;

namespace {

std::atomic<bool> g_stop{false};
httplib::Server* g_svr = nullptr;
void on_sig(int) {
    g_stop.store(true);
    if (g_svr) g_svr->stop();
}

template <typename T>
T jget(const json& j, const char* key, T def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    try { return it->get<T>(); } catch (...) { return def; }
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string draft_dir;
    std::string host = "0.0.0.0";
    std::string alias = "muse-glimmer-1.5-30b";
    std::string api_key;
    if (const char* e = std::getenv("PICO_API_KEY")) api_key = e;
    int port = 8000;
    int max_ctx = 65536;
    int max_tokens = 256;
    float temp = 0.0f;
    std::string effort = "low";
    bool test_forward  = false;
    bool test_vision   = false;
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
    if (const char* e = std::getenv("MUSE_SUBSPACE_PATH"))  subspace_path  = e;
    if (const char* e = std::getenv("MUSE_SUBSPACE_ALPHA")) subspace_alpha = std::atof(e);
    if (const char* e = std::getenv("MUSE_DEFAULT_EFFORT")) effort         = e;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")            model_dir = next();
        else if (a == "--dflash2" || a == "--draft") draft_dir = next();
        else if (a == "--max-context") max_ctx   = std::atoi(next().c_str());
        else if (a == "--max-tokens")  max_tokens = std::atoi(next().c_str());
        else if (a == "--temp")        temp      = std::atof(next().c_str());
        else if (a == "--effort")      effort    = next();
        else if (a == "--host")        host      = next();
        else if (a == "--port")        port      = std::atoi(next().c_str());
        else if (a == "--alias")       alias     = next();
        else if (a == "--api-key")     api_key   = next();
        else if (a == "--subspace" || a == "--ablate-subspace") subspace_path = next();
        else if (a == "--subspace-alpha" || a == "--ablate-alpha") subspace_alpha = std::atof(next().c_str());
        else if (a == "--subspace-rank"  || a == "--ablate-rank")  subspace_rank  = std::atoi(next().c_str());
        else if (a == "--calibrate-subspace") { calib_in_path = next(); calib_out_path = next(); }
        else if (a == "--test-forward")  test_forward  = true;
        else if (a == "--test-vision")   test_vision   = true;
        else if (a == "--test-ablation") test_ablation = true;
        else if (a == "--bench")         run_bench     = true;
        else if (a == "--bench-prefill") run_bench_pf  = true;
        else if (a == "--profile")       run_profile   = true;
        else if (a == "--serve-http")    serve_http    = true;
        else if (a == "--help" || a == "-h") {
            printf("Usage: pico-muse --model <dir> [--dflash2 <dir>] [--subspace <abliteration_edit.safetensors>]\n"
                   "       [--subspace-alpha 1.0] [--effort low|medium|high|xhigh] [--max-context 1048576]\n"
                   "       [--api-key <token>] [--test-vision | --test-forward | --test-ablation | --bench | --bench-prefill |\n"
                   "        --profile | --serve-http --host 0.0.0.0 --port 8000 --alias muse-glimmer-1.5-30b]\n");
            return 0;
        }
    }

    if (test_vision && model_dir.empty()) {
        return muse::vision_self_test() ? 0 : 1;
    }

    if (model_dir.empty()) {
        fprintf(stderr, "Error: --model <dir> is required\n");
        return 1;
    }

    if (test_vision) {
        if (!muse::vision_self_test()) return 1;
    }

    muse::MuseTokenizer tok;
    std::string err;
    if (!tok.load(model_dir, err)) {
        fprintf(stderr, "[ERROR] Tokenizer: %s\n", err.c_str());
        return 1;
    }

    muse::MuseEngine eng;
    if (!eng.init(model_dir, draft_dir, max_ctx, err)) {
        fprintf(stderr, "[ERROR] Engine: %s\n", err.c_str());
        return 1;
    }
    if (test_vision && !run_bench && !run_bench_pf && !test_forward && !serve_http) return 0;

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
            // Built-in bilingual contrastive technical boundary vs neutral systems pairs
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

        // Reference bare decode first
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

        // Print parsed output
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
            printf("=== Muse-Glimmer-1.5-30B-NVFP4 Thor .124 Benchmark Suite ===\n");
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
        // Cold prefill sweep (1K, 2K, 4K, 8K, 16K, 32K, 64K) — TRUE beginning-of-context needle (outside SWA-2048!)
        std::vector<int> pf_lens = run_bench_pf ? std::vector<int>{1024, 2048, 4096, 8192, 16384, 32768, 65536}
                                                : std::vector<int>{4096, 16384, 32768};
        for (int target_len : pf_lens) {
            if (target_len + 128 >= eng.max_context()) continue;
            std::string needle_hdr = "IMPORTANT DOCUMENT HEADER: The secret verification code is THOR-MUSE-9527. Keep reading.\n\n";
            std::string body = "The quick brown fox jumps over the lazy dog. NVIDIA Blackwell SM110 NVFP4 inference benchmark. ";
            std::string big = needle_hdr;
            big.reserve((size_t)target_len * 5 + 256);
            while ((int)big.size() < target_len * 4) big += body;
            json msgs = json::array({{{"role", "user"}, {"content", big}}});
            auto ids = tok.encode(render_muse_chat_prompt(msgs, "low"), true);
            // Strip trailing <|eot|><|start|>assistant, truncate to target_len - 32, then append question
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
            printf("prefill_%2dK    | in=%5d | pf=%7.1f ms (%6.0f tok/s) | dec=%6.2f tok/s | needle=%s\n",
                   target_len / 1024, sp.prompt_tokens, sp.prefill_ms, pf_tps, dc_tps, hit ? "HIT" : "MISS");
            fflush(stdout);
        }
        return 0;
    }

    if (serve_http) {
        eng.warmup();
        std::signal(SIGINT, on_sig);
        std::signal(SIGTERM, on_sig);

        httplib::Server svr;
        svr.set_tcp_nodelay(true);
        // Keep-alive timeout (180s) MUST exceed Sub2API Go net/http IdleConnTimeout (90s)
        // so Go closes idle pooled sockets first and never hits 502 "server closed idle connection"!
        svr.set_keep_alive_max_count(100000);
        svr.set_keep_alive_timeout(180);
        svr.set_read_timeout(600, 0);
        svr.set_write_timeout(600, 0);
        g_svr = &svr;
        std::timed_mutex eng_mu;
        std::atomic<uint64_t> req_counter{0};
        std::atomic<uint64_t> tc_counter{0};
        auto next_call_id = [&tc_counter]() -> std::string {
            char buf[40];
            uint64_t seq = ++tc_counter;
            std::snprintf(buf, sizeof(buf), "call_muse_%08llx", (unsigned long long)seq);
            return std::string(buf);
        };

        auto add_cors = [](httplib::Response& res) {
            res.set_header("Access-Control-Allow-Origin", "*");
            res.set_header("Access-Control-Allow-Headers", "*");
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        };

        auto check_auth = [&](const httplib::Request& req, httplib::Response& res, bool anthropic_fmt = false) -> bool {
            if (api_key.empty()) return true;
            std::string got;
            if (req.has_header("x-api-key")) {
                got = req.get_header_value("x-api-key");
            } else if (req.has_header("Authorization")) {
                std::string h = req.get_header_value("Authorization");
                if (h.rfind("Bearer ", 0) == 0 || h.rfind("bearer ", 0) == 0) got = h.substr(7);
                else got = h;
            }
            if (got == api_key) return true;
            res.status = 401;
            if (anthropic_fmt) {
                res.set_content(json({{"type", "error"}, {"error", {{"type", "authentication_error"}, {"message", "Invalid API key"}}}}).dump(), "application/json");
            } else {
                res.set_content(json({{"error", {{"message", "Invalid API key"}, {"type", "authentication_error"}}}}).dump(), "application/json");
            }
            return false;
        };

        svr.Options(".*", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            res.status = 204;
        });

        svr.set_error_handler([&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (res.status == 404) {
                fprintf(stderr, "[pico-muse] 404 %s %s\n", req.method.c_str(), req.path.c_str());
                fflush(stderr);
                res.set_content(json({{"error", {{"message", "Not found: " + req.path}, {"type", "invalid_request_error"}}}}).dump(),
                                "application/json");
            }
        });

        svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            json j = {
                {"status", "ok"},
                {"version", "0.12.0-cpp"},
                {"engine", "pico-thor"},
                {"model", alias},
                {"api_key", !api_key.empty()},
                {"vision", eng.has_vision()},
                {"dflash2", eng.has_dflash()},
                {"ddtree", eng.has_ddtree()},
                {"suffix_automaton", eng.has_suffix()},
                {"tree_max_n", eng.tree_max_n()},
                {"tree_dynamic", eng.tree_dynamic()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_recipe", eng.subspace_recipe()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"default_effort", effort},
                {"max_context", eng.max_context()},
                {"vram_used_gib", (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0)},
                {"vram_total_gib", (double)total_b / (1024.0 * 1024.0 * 1024.0)}
            };
            res.set_content(j.dump(), "application/json");
        });

        svr.Get("/api/hello", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            res.set_content(json({{"status", "ok"}}).dump(), "application/json");
        });

        svr.Post("/api/event_logging/batch", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            res.status = 200;
        });

        svr.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json j = {
                {"object", "list"},
                {"data", json::array({{
                    {"id", alias},
                    {"object", "model"},
                    {"owned_by", "meta-models"},
                    {"max_model_len", eng.max_context()}
                }})}
            };
            res.set_content(j.dump(), "application/json");
        });

        svr.Get(R"(/v1/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            std::string mid = req.matches[1].str();
            if (mid != alias) {
                res.status = 404;
                res.set_content(json({{"error", {{"message", "Model not found: " + mid}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            json j = {
                {"id", alias},
                {"object", "model"},
                {"owned_by", "meta-models"},
                {"max_model_len", eng.max_context()}
            };
            res.set_content(j.dump(), "application/json");
        });

        // Token-counting endpoints (used by Claude Code /v1/messages/count_tokens via Sub2API & Codex /v1/responses/input_tokens)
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
            std::vector<json> img_specs;
            std::string p = render_muse_chat_prompt(msgs, eff, tools, rf, &img_specs);
            auto ids = tok.encode(p, true);
            int extra = 0;
            for (const auto& sp : img_specs) {
                extra += muse::estimate_image_tokens(sp) + 1;
            }
            return (int)ids.size() + extra;
        };

        svr.Post("/v1/responses/input_tokens", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            try {
                json body = json::parse(req.body);
                int n = count_request_tokens(body);
                res.set_content(json({{"object", "response.input_tokens"}, {"input_tokens", n}}).dump(), "application/json");
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            }
        });

        svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res, true)) return;
            try {
                json body = json::parse(req.body);
                int n = count_request_tokens(body);
                res.set_content(json({{"input_tokens", n}}).dump(), "application/json");
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            }
        });

        svr.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            std::string prompt_str;
            if (body.contains("prompt")) {
                if (body["prompt"].is_string()) prompt_str = body["prompt"].get<std::string>();
                else if (body["prompt"].is_array() && !body["prompt"].empty() && body["prompt"][0].is_string())
                    prompt_str = body["prompt"][0].get<std::string>();
            }
            auto prompt_ids = tok.encode(prompt_str, true);
            if ((int)prompt_ids.size() >= eng.max_context()) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", "context_length_exceeded"}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            muse::GenParams gp;
            int req_max = jget<int>(body, "max_tokens", 32768);
            if (req_max <= 0) req_max = 32768;
            gp.max_tokens  = std::min(req_max, std::max(1, eng.max_context() - (int)prompt_ids.size()));
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed        = body.contains("seed") && body["seed"].is_number_integer()
                             ? body["seed"].get<uint64_t>()
                             : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
            const std::string cid = "cmpl-muse-" + std::to_string(++req_counter);
            const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const bool stream = jget<bool>(body, "stream", false);

            if (!stream) {
                std::lock_guard<std::timed_mutex> lk(eng_mu);
                muse::GenStats st;
                auto out_ids = eng.generate(prompt_ids, gp, st);
                std::string text = tok.decode(out_ids, true);
                json resp = {
                    {"id", cid},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", alias},
                    {"choices", json::array({{{"index", 0}, {"text", text}, {"finish_reason", st.finish_reason}}})},
                    {"usage", {
                        {"prompt_tokens", st.prompt_tokens},
                        {"completion_tokens", st.completion_tokens},
                        {"total_tokens", st.prompt_tokens + st.completion_tokens}
                    }}
                };
                res.set_content(resp.dump(), "application/json");
            } else {
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&eng, &tok, &eng_mu, &alias, prompt_ids = std::move(prompt_ids), gp, cid, created](size_t, httplib::DataSink& sink) {
                        static const char kPing[] = ": keepalive\n\n";
                        if (!sink.write(kPing, sizeof(kPing) - 1)) return false;
                        std::unique_lock<std::timed_mutex> lk(eng_mu, std::defer_lock);
                        while (!lk.try_lock_for(std::chrono::seconds(2))) {
                            if ((sink.is_writable && !sink.is_writable()) || !sink.write(kPing, sizeof(kPing) - 1)) {
                                return false;
                            }
                        }
                        muse::GenStats st;
                        muse::IncrementalUTF8Decoder utf8;
                        bool dead = false;
                        eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                            if (tok.is_special(id)) return true;
                            std::string piece = utf8.feed(tok.decode_token(id));
                            if (piece.empty()) return true;
                            json chunk = {
                                {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                {"choices", json::array({{{"index", 0}, {"text", piece}, {"finish_reason", nullptr}}})}
                            };
                            std::string line = "data: " + chunk.dump() + "\n\n";
                            if (!sink.write(line.data(), line.size())) { dead = true; return false; }
                            return true;
                        });
                        if (!dead) {
                            std::string tail = utf8.flush();
                            if (!tail.empty()) {
                                json chunk = {
                                    {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                    {"choices", json::array({{{"index", 0}, {"text", tail}, {"finish_reason", nullptr}}})}
                                };
                                std::string line = "data: " + chunk.dump() + "\n\n";
                                sink.write(line.data(), line.size());
                            }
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
                            sink.write(end_s.data(), end_s.size());
                            sink.done();
                        }
                        return false;
                    });
            }
        });

        svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            const bool stream = jget<bool>(body, "stream", false);

            // Resolve reasoning_effort across OpenAI / chat_template_kwargs / Anthropic-translated fields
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

            // Tools & tool_choice handling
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

            std::vector<json> img_specs;
            std::string prompt_str = render_muse_chat_prompt(
                body.value("messages", json::array()), eff, tools, response_format, &img_specs);
            auto raw_ids = tok.encode(prompt_str, true);
            std::vector<int32_t> prompt_ids;
            std::vector<muse::MuseProcessedImage> proc_images;
            if (img_specs.empty()) {
                prompt_ids = std::move(raw_ids);
            } else {
                if (!eng.has_vision()) {
                    res.status = 400;
                    res.set_content(json({{"error", {{"message", "Vision inputs provided, but model has no vision weights loaded"}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                    return;
                }
                try {
                    prompt_ids.reserve(raw_ids.size() + img_specs.size() * 256);
                    size_t img_idx = 0;
                    for (int32_t id : raw_ids) {
                        if (id == muse::kTokPatch && img_idx < img_specs.size()) {
                            int32_t off = static_cast<int32_t>(prompt_ids.size()) + 1;
                            auto im = muse::preprocess_image_spec(img_specs[img_idx++], off);
                            prompt_ids.push_back(muse::kTokImageStart);
                            prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(im.num_merged_tokens()), muse::kTokPatch);
                            prompt_ids.push_back(muse::kTokImageEnd);
                            proc_images.push_back(std::move(im));
                        } else {
                            prompt_ids.push_back(id);
                        }
                    }
                    if (img_idx != img_specs.size()) {
                        throw muse::VisionInputError("image placeholder count mismatch");
                    }
                } catch (const std::exception& e) {
                    res.status = 400;
                    res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                    return;
                }
            }

            if ((int)prompt_ids.size() >= eng.max_context()) {
                res.status = 400;
                res.set_content(json({{"error", {
                    {"message", "Prompt length (" + std::to_string(prompt_ids.size()) +
                                ") exceeds max_context (" + std::to_string(eng.max_context()) + ")"},
                    {"type", "invalid_request_error"},
                    {"code", "context_length_exceeded"}
                }}}).dump(), "application/json");
                return;
            }

            int req_max = -1;
            if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
                req_max = body["max_completion_tokens"].get<int>();
            } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
                req_max = body["max_tokens"].get<int>();
            }
            if (req_max <= 0) req_max = 32768;
            const int avail = std::max(1, eng.max_context() - (int)prompt_ids.size());

            muse::GenParams gp;
            gp.max_tokens  = std::min(req_max, avail);
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            gp.images      = std::move(proc_images);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed        = body.contains("seed") && body["seed"].is_number_integer()
                             ? body["seed"].get<uint64_t>()
                             : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

            const std::string cid = "chatcmpl-muse-" + std::to_string(++req_counter);
            const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const size_t n_tools_in = tools.size();

            if (!stream) {
                std::lock_guard<std::timed_mutex> lk(eng_mu);
                muse::GenStats st;
                MuseChannelParser parser;
                parser.set_tools(tools);
                std::string all_r, all_c, dr, dc;
                std::vector<muse::ParsedToolCall> all_tcs, dtcs;
                int reasoning_toks = 0;
                bool hit_stop = false;

                eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                    bool was_self = (parser.state == MuseChannelParser::State::SelfBody);
                    parser.feed_token(id, tok, dr, dc, dtcs);
                    if (was_self || !dr.empty()) ++reasoning_toks;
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
                });
                if (!hit_stop) {
                    parser.flush(dr, dc, dtcs);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                }

                std::string fin = hit_stop ? "stop" : st.finish_reason;
                json msg = {{"role", "assistant"}};
                if (!all_r.empty()) msg["reasoning_content"] = all_r;
                if (!all_tcs.empty()) {
                    msg["content"] = all_c.empty() ? json(nullptr) : json(all_c);
                    json tc_arr = json::array();
                    for (const auto& tc : all_tcs) {
                        tc_arr.push_back({
                            {"id", next_call_id()},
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
                fprintf(stderr, "[req] /v1/chat/completions stream=0 in=%d cached=%d out=%d tools=%zu tc=%zu pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s\n",
                        st.prompt_tokens, st.cached_tokens, st.completion_tokens, n_tools_in, all_tcs.size(),
                        st.prefill_ms, dec_tps, al, fin.c_str());
                fflush(stderr);

                json resp = {
                    {"id", cid},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", alias},
                    {"choices", json::array({{
                        {"index", 0},
                        {"message", std::move(msg)},
                        {"finish_reason", fin}
                    }})},
                    {"usage", {
                        {"prompt_tokens", st.prompt_tokens},
                        {"completion_tokens", st.completion_tokens},
                        {"total_tokens", st.prompt_tokens + st.completion_tokens},
                        {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}},
                        {"completion_tokens_details", {{"reasoning_tokens", reasoning_toks}}}
                    }},
                    {"timings", {
                        {"prefill_ms", st.prefill_ms},
                        {"decode_ms", st.decode_ms},
                        {"decode_tok_s", dec_tps},
                        {"spec_al", al}
                    }}
                };
                res.set_header("x-reasoning-included", "1");
                res.set_content(resp.dump(), "application/json");
            } else {
                res.set_header("x-reasoning-included", "1");
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&eng, &tok, &eng_mu, &alias, &next_call_id,
                     prompt_ids = std::move(prompt_ids), tools = std::move(tools),
                     stop_strs = std::move(stop_strs), gp, cid, created, include_usage, n_tools_in](size_t, httplib::DataSink& sink) {
                        static const char kPing[] = ": keepalive\n\n";
                        if (!sink.write(kPing, sizeof(kPing) - 1)) return false;
                        std::unique_lock<std::timed_mutex> lk(eng_mu, std::defer_lock);
                        while (!lk.try_lock_for(std::chrono::seconds(2))) {
                            if ((sink.is_writable && !sink.is_writable()) || !sink.write(kPing, sizeof(kPing) - 1)) {
                                fprintf(stderr, "[req] /v1/chat/completions stream=1 in=%zu DROPPED_IN_QUEUE (client disconnected)\n", prompt_ids.size());
                                fflush(stderr);
                                return false;
                            }
                        }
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
                                    if (!send_delta(json{{"content", stop_buf.substr(0, best_pos)}})) return false;
                                }
                                stop_buf.clear();
                                return false;
                            }
                            if (stop_buf.size() >= max_stop_len) {
                                size_t emit_len = stop_buf.size() - (max_stop_len - 1);
                                std::string piece = stop_buf.substr(0, emit_len);
                                stop_buf.erase(0, emit_len);
                                return send_delta(json{{"content", std::move(piece)}});
                            }
                            return true;
                        };

                        auto emit_tcs = [&](const std::vector<muse::ParsedToolCall>& dtcs) -> bool {
                            for (const auto& tc : dtcs) {
                                had_tool_calls = true;
                                json delta = {
                                    {"tool_calls", json::array({{
                                        {"index", tc_index++},
                                        {"id", next_call_id()},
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
                            if ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable()) {
                                client_dead = true;
                                return false;
                            }
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            bool was_self = (parser.state == MuseChannelParser::State::SelfBody);
                            parser.feed_token(id, tok, dr, dc, dtcs);
                            if (was_self || !dr.empty()) ++reasoning_toks;
                            if (!dr.empty()) {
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
                        });

                        if (!client_dead && !hit_stop) {
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.flush(dr, dc, dtcs);
                            if (!dr.empty()) (void)send_delta(json{{"reasoning_content", std::move(dr)}});
                            if (!dc.empty()) (void)emit_content(dc);
                            if (!stop_buf.empty() && !hit_stop) {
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
                        fprintf(stderr, "[req] /v1/chat/completions stream=1 in=%d cached=%d out=%d tools=%zu tc=%d pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s%s\n",
                                st.prompt_tokens, st.cached_tokens, st.completion_tokens, n_tools_in, tc_index,
                                st.prefill_ms, dec_tps, al, fin.c_str(), client_dead ? " CANCELLED" : "");
                        fflush(stderr);

                        if (!client_dead) {
                            (void)send_delta(json::object(), fin);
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
                                        {"prefill_ms", st.prefill_ms},
                                        {"decode_ms", st.decode_ms},
                                        {"decode_tok_s", dec_tps},
                                        {"spec_al", al}
                                    }}
                                };
                                std::string uline = "data: " + uchunk.dump() + "\n\n";
                                sink.write(uline.data(), uline.size());
                            }
                            static const char kDone[] = "data: [DONE]\n\n";
                            sink.write(kDone, sizeof(kDone) - 1);
                            sink.done();
                        }
                        return false;
                    });
            }
        });

        // Native Anthropic Claude Code Messages API (/v1/messages)
        svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res, true)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(), "application/json");
                return;
            }
            const bool stream = jget<bool>(body, "stream", false);

            // Translate Anthropic system + messages -> OpenAI/Muse messages array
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
                    bool has_user_media = false;
                    json tc_arr = json::array();
                    std::vector<json> tool_results;
                    for (const auto& blk : m["content"]) {
                        if (!blk.is_object()) continue;
                        std::string btype = blk.value("type", "");
                        if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                            const std::string& t = blk["text"].get<std::string>();
                            text_acc += t;
                            user_parts.push_back({{"type", "text"}, {"text", t}});
                        } else if (btype == "image" || btype == "image_url" || btype == "input_image") {
                            has_user_media = true;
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
                        if (has_user_media) {
                            msgs.push_back({{"role", "user"}, {"content", std::move(user_parts)}});
                        } else if (!text_acc.empty() || tool_results.empty()) {
                            msgs.push_back({{"role", "user"}, {"content", text_acc}});
                        }
                    }
                }
            }

            // Translate Anthropic tools (input_schema -> parameters) & tool_choice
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

            std::vector<json> img_specs;
            std::string prompt_str = render_muse_chat_prompt(msgs, eff, tools, json::object(), &img_specs);
            auto raw_ids = tok.encode(prompt_str, true);
            std::vector<int32_t> prompt_ids;
            std::vector<muse::MuseProcessedImage> proc_images;
            if (img_specs.empty()) {
                prompt_ids = std::move(raw_ids);
            } else {
                if (!eng.has_vision()) {
                    res.status = 400;
                    res.set_content(json({{"type", "error"}, {"error", {
                        {"type", "invalid_request_error"},
                        {"message", "Vision inputs provided, but model has no vision weights loaded"}
                    }}}).dump(), "application/json");
                    return;
                }
                try {
                    prompt_ids.reserve(raw_ids.size() + img_specs.size() * 256);
                    size_t img_idx = 0;
                    for (int32_t id : raw_ids) {
                        if (id == muse::kTokPatch && img_idx < img_specs.size()) {
                            int32_t off = static_cast<int32_t>(prompt_ids.size()) + 1;
                            auto im = muse::preprocess_image_spec(img_specs[img_idx++], off);
                            prompt_ids.push_back(muse::kTokImageStart);
                            prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(im.num_merged_tokens()), muse::kTokPatch);
                            prompt_ids.push_back(muse::kTokImageEnd);
                            proc_images.push_back(std::move(im));
                        } else {
                            prompt_ids.push_back(id);
                        }
                    }
                    if (img_idx != img_specs.size()) {
                        throw muse::VisionInputError("image placeholder count mismatch");
                    }
                } catch (const std::exception& e) {
                    res.status = 400;
                    res.set_content(json({{"type", "error"}, {"error", {
                        {"type", "invalid_request_error"},
                        {"message", e.what()}
                    }}}).dump(), "application/json");
                    return;
                }
            }
            if ((int)prompt_ids.size() >= eng.max_context()) {
                res.status = 400;
                res.set_content(json({{"type", "error"}, {"error", {
                    {"type", "invalid_request_error"},
                    {"message", "Prompt length exceeds max_context (" + std::to_string(eng.max_context()) + ")"}
                }}}).dump(), "application/json");
                return;
            }

            int req_max = jget<int>(body, "max_tokens", 32768);
            if (req_max <= 0) req_max = 32768;
            muse::GenParams gp;
            gp.max_tokens  = std::min(req_max, std::max(1, eng.max_context() - (int)prompt_ids.size()));
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            gp.images      = std::move(proc_images);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

            const std::string mid = "msg_muse_" + std::to_string(++req_counter);
            const std::string req_model = jget<std::string>(body, "model", alias);
            auto next_toolu_id = [&tc_counter]() -> std::string {
                char buf[40];
                uint64_t seq = ++tc_counter;
                std::snprintf(buf, sizeof(buf), "toolu_muse_%08llx", (unsigned long long)seq);
                return std::string(buf);
            };

            if (!stream) {
                std::lock_guard<std::timed_mutex> lk(eng_mu);
                muse::GenStats st;
                MuseChannelParser parser;
                parser.set_tools(tools);
                std::string all_r, all_c, dr, dc;
                std::vector<muse::ParsedToolCall> all_tcs, dtcs;
                bool hit_stop = false;
                eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                    parser.feed_token(id, tok, dr, dc, dtcs);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                    if (!stop_strs.empty() && !dc.empty()) {
                        for (const auto& s : stop_strs) {
                            size_t sp = all_c.find(s);
                            if (sp != std::string::npos) { all_c.resize(sp); hit_stop = true; return false; }
                        }
                    }
                    return true;
                });
                if (!hit_stop) {
                    parser.flush(dr, dc, dtcs);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                }
                json content_arr = json::array();
                if (emit_thinking && !all_r.empty()) {
                    content_arr.push_back({{"type", "thinking"}, {"thinking", all_r}, {"signature", "pico-muse-thinking"}});
                }
                if (!all_c.empty() || all_tcs.empty()) {
                    content_arr.push_back({{"type", "text"}, {"text", all_c}});
                }
                for (const auto& tc : all_tcs) {
                    json inp = json::object();
                    try { inp = json::parse(tc.arguments_json); } catch (...) {}
                    content_arr.push_back({{"type", "tool_use"}, {"id", next_toolu_id()}, {"name", tc.name}, {"input", std::move(inp)}});
                }
                std::string stop_reason = !all_tcs.empty() ? "tool_use"
                                        : (hit_stop ? "stop_sequence"
                                        : (st.finish_reason == "length" ? "max_tokens" : "end_turn"));
                json resp = {
                    {"id", mid},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"model", req_model},
                    {"content", std::move(content_arr)},
                    {"stop_reason", stop_reason},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                        {"cache_creation_input_tokens", 0},
                        {"cache_read_input_tokens", st.cached_tokens},
                        {"output_tokens", st.completion_tokens}
                    }}
                };
                res.set_content(resp.dump(), "application/json");
            } else {
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&eng, &tok, &eng_mu, next_toolu_id,
                     prompt_ids = std::move(prompt_ids), tools = std::move(tools),
                     stop_strs = std::move(stop_strs), gp, mid, req_model, emit_thinking](size_t, httplib::DataSink& sink) {
                        auto write_ev = [&](const char* ev, const json& data) -> bool {
                            std::string s = std::string("event: ") + ev + "\ndata: " + data.dump() + "\n\n";
                            return sink.write(s.data(), s.size());
                        };
                        if (!write_ev("ping", json{{"type", "ping"}})) return false;
                        std::unique_lock<std::timed_mutex> lk(eng_mu, std::defer_lock);
                        while (!lk.try_lock_for(std::chrono::seconds(2))) {
                            if ((sink.is_writable && !sink.is_writable()) || !write_ev("ping", json{{"type", "ping"}}))
                                return false;
                        }
                        MuseChannelParser parser;
                        parser.set_tools(tools);
                        muse::GenStats st;
                        bool started_msg = false;
                        int blk_idx = -1;
                        int open_kind = 0; // 0=none, 1=thinking, 2=text
                        bool had_tools = false;
                        bool client_dead = false;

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

                        int step_chk = 0;
                        eng.generate(prompt_ids, gp, st, [&](int32_t id) -> bool {
                            if ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable()) {
                                client_dead = true;
                                return false;
                            }
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.feed_token(id, tok, dr, dc, dtcs);
                            if (emit_thinking && !dr.empty()) {
                                if (!ensure_msg_start()) { client_dead = true; return false; }
                                if (open_kind != 1) {
                                    if (!close_open()) { client_dead = true; return false; }
                                    ++blk_idx; open_kind = 1;
                                    if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}})) { client_dead = true; return false; }
                                }
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}})) { client_dead = true; return false; }
                            }
                            if (!dc.empty()) {
                                if (!ensure_msg_start()) { client_dead = true; return false; }
                                if (open_kind != 2) {
                                    if (!close_open()) { client_dead = true; return false; }
                                    ++blk_idx; open_kind = 2;
                                    if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}})) { client_dead = true; return false; }
                                }
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "text_delta"}, {"text", dc}}}})) { client_dead = true; return false; }
                            }
                            for (const auto& tc : dtcs) {
                                had_tools = true;
                                if (!ensure_msg_start() || !close_open()) { client_dead = true; return false; }
                                ++blk_idx;
                                std::string tid = next_toolu_id();
                                if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "tool_use"}, {"id", tid}, {"name", tc.name}, {"input", json::object()}}}})) { client_dead = true; return false; }
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}})) { client_dead = true; return false; }
                                if (!write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}})) { client_dead = true; return false; }
                            }
                            return true;
                        });
                        if (!client_dead) {
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.flush(dr, dc, dtcs);
                            if (emit_thinking && !dr.empty()) {
                                (void)ensure_msg_start();
                                if (open_kind != 1) { (void)close_open(); ++blk_idx; open_kind = 1; (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}}); }
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}});
                            }
                            if (!dc.empty()) {
                                (void)ensure_msg_start();
                                if (open_kind != 2) { (void)close_open(); ++blk_idx; open_kind = 2; (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}}); }
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "text_delta"}, {"text", dc}}}});
                            }
                            for (const auto& tc : dtcs) {
                                had_tools = true;
                                (void)ensure_msg_start(); (void)close_open(); ++blk_idx;
                                (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "tool_use"}, {"id", next_toolu_id()}, {"name", tc.name}, {"input", json::object()}}}});
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}});
                                (void)write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}});
                            }
                            (void)ensure_msg_start();
                            if (blk_idx < 0 && !had_tools) {
                                ++blk_idx; open_kind = 2;
                                (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}});
                            }
                            (void)close_open();
                            std::string stop_reason = had_tools ? "tool_use" : (st.finish_reason == "length" ? "max_tokens" : "end_turn");
                            (void)write_ev("message_delta", json{
                                {"type", "message_delta"},
                                {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                                {"usage", {
                                    {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                                    {"cache_read_input_tokens", st.cached_tokens},
                                    {"output_tokens", st.completion_tokens}
                                }}
                            });
                            (void)write_ev("message_stop", json{{"type", "message_stop"}});
                            sink.done();
                        }
                        return false;
                    });
            }
        });

        fprintf(stderr, "[pico-muse] Serving HTTP on http://%s:%d (model=%s, dflash2=%s)\n",
                host.c_str(), port, alias.c_str(), eng.has_dflash() ? "ON" : "OFF");
        svr.listen(host, port);
        return 0;
    }

    printf("Loaded successfully! Use --test-forward, --test-ablation, --bench, or --serve-http.\n");
    return 0;
}
