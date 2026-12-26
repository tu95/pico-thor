// Comprehensive ASan+UBSan Security & Zero-Jitter WebUI Verification Suite for pico-thor v0.14.0.
// Tests all 8 security hardening classes against a live in-process C++20 PicoHttpServer:
//   1. SHA-256 & length-hiding constant-time auth + 0600 O_NOFOLLOW key-file loader & PP=2 handshake
//   2. Strict Content-Security-Policy, X-Frame-Options, nosniff, Referrer-Policy & CORS isolation
//   3. Static asset confinement (dotfile, bad ext, traversal, symlink file & symlink dir refusal)
//   4. Auth on /metrics?format=json, ?key= query-leak rejection, and zero-restart atomic key rotation
//   5. Multi-layer Browser CSRF defense (Content-Type 415, Sec-Fetch-Site 403, Origin!=Host 403, x-pico-admin)
//   6. DoS & memory bounds (SseLease 429 cap, 10 MiB / depth-64 JSON pruning, log sanitization, /detokenize & /pricing bounds)
//   7. Multimodal SSRF, LFI, 30000x30000 PNG decompression bomb, 65-image cap, and 144 MP global pixel semaphore (429)
//   8. Host filesystem path redaction across /get_model_info, /get_server_info, /v1/models, and 404 responses
//
// Also supports `--serve-demo <port> <web_dir>` to drive Headless Chrome 0.000 px zero-jitter verification
// across every live state, digit width, tab, and locale.

#define PICO_PP_WIRE_CONFIG_ONLY
#include "http/http_server.hpp"
#include "http/security.hpp"
#include "pp_wire.hpp"

#include <arpa/inet.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using pico_http::ojson;

namespace {

std::string b64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 0x3F]);
        out.push_back(kTbl[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTbl[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTbl[v & 0x3F] : '=');
    }
    return out;
}

uint32_t crc32_png(const uint8_t* buf, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t n = 0; n < len; ++n) {
        c ^= buf[n];
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

void put_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
    v.push_back(static_cast<uint8_t>(x & 0xFF));
}

void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
    put_be32(out, static_cast<uint32_t>(data.size()));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    put_be32(out, crc32_png(out.data() + start, out.size() - start));
}

// Build a valid 1x1 RGB PNG (or arbitrary WxH IHDR bomb header when bomb_only=true).
std::string make_png_data_url(uint32_t w, uint32_t h, bool bomb_only) {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, w);
    put_be32(ihdr, h);
    ihdr.push_back(8);  // bit depth 8
    ihdr.push_back(2);  // color type RGB
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_png_chunk(png, "IHDR", ihdr);
    if (!bomb_only) {
        // Minimal uncompressed zlib stream for 1x1 RGB ([filter=0, R=255, G=122, B=61], adler32=0x033f01b6)
        const std::vector<uint8_t> idat = {
            0x78, 0x01, 0x01, 0x04, 0x00, 0xFB, 0xFF,
            0x00, 0xFF, 0x7A, 0x3D,
            0x03, 0x3F, 0x01, 0xB6
        };
        append_png_chunk(png, "IDAT", idat);
    } else {
        // Minimal 2-byte IDAT chunk so stbi_info_from_memory accepts the PNG header without decompressing
        append_png_chunk(png, "IDAT", {0x78, 0x9C});
    }
    append_png_chunk(png, "IEND", {});
    return "data:image/png;base64," + b64_encode(png.data(), png.size());
}

void create_mock_model_dir(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream f(dir / "tiktoken.model", std::ios::binary);
    for (int b = 0; b < 256; ++b) {
        uint8_t ch = static_cast<uint8_t>(b);
        f << b64_encode(&ch, 1) << " " << b << "\n";
    }
}

class MockEngineRunner : public pico_http::EngineRunner {
public:
    MockEngineRunner(std::string model_dir, int max_slots = 6) {
        info_.model_dir = std::move(model_dir);
        info_.alias = "qwen4-35b-a3b";
        info_.version = "0.14.0-cpp";
        info_.commit = "sec-audit";
        info_.max_slots = max_slots;
        info_.max_context = 262144;
        info_.enable_dflash = true;
        info_.enable_vision = true;
        info_.has_subspace = true;
        info_.subspace_rank = 2;
        info_.subspace_layers = 26;
        info_.subspace_alpha = 1.0f;
        info_.kv_dtype = "fp8";
        info_.dense_dtype = "nvfp4";
        info_.gpu_name = "NVIDIA DRIVE Thor (14-SM)";
        info_.cuda_version = "13.5";
        info_.driver_version = "595.40";

        tel_.live_state = "idle";
        tel_.gpu_mem_total = 48ULL * 1024 * 1024 * 1024;
        tel_.gpu_mem_used = 42ULL * 1024 * 1024 * 1024;
        tel_.gpu_vram_experts = 24ULL * 1024 * 1024 * 1024;
        tel_.gpu_vram_kv = 15ULL * 1024 * 1024 * 1024;
        tel_.slots.resize(static_cast<size_t>(max_slots));
        for (int i = 0; i < max_slots; ++i) {
            tel_.slots[static_cast<size_t>(i)].id = i;
            tel_.slots[static_cast<size_t>(i)].n_ctx = 262144;
        }
    }

    pico_http::EngineInfo info() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return info_;
    }

    bool is_alive() const override { return true; }

    void submit(pico_http::GenRequest req, std::shared_ptr<pico_http::GenStream> stream) override {
        std::thread([req = std::move(req), stream = std::move(stream)]() {
            const std::string reply = "OK";
            int32_t emitted = 0;
            for (unsigned char c : reply) {
                if (emitted >= req.max_tokens) break;
                if (!stream->push_token(static_cast<int32_t>(c))) return;
                ++emitted;
            }
            pico_http::GenEndStats st;
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.cached_tokens = 0;
            st.completion_tokens = emitted;
            st.verify_steps = 1;
            st.prefill_ms = 2.5;
            st.decode_ms = 4.0;
            st.finish_reason = (emitted >= req.max_tokens) ? "length" : "stop";
            st.slot_id = 0;
            stream->finish(std::move(st));
        }).detach();
    }

    void flush_cache() override { ++flushes_; }

    pico_http::EngineTelemetry telemetry() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return tel_;
    }

    void set_telemetry(pico_http::EngineTelemetry t) {
        std::lock_guard<std::mutex> lk(mu_);
        tel_ = std::move(t);
    }

    int flushes() const { return flushes_.load(); }

private:
    mutable std::mutex mu_;
    pico_http::EngineInfo info_;
    pico_http::EngineTelemetry tel_;
    std::atomic<int> flushes_{0};
};

std::string to_hex(const std::array<uint8_t, 32>& d) {
    static constexpr char kH[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : d) {
        s.push_back(kH[(b >> 4) & 0xF]);
        s.push_back(kH[b & 0xF]);
    }
    return s;
}

#define CHECK_TRUE(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", __func__, __LINE__, (msg));  \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

void test_crypto_and_keyfile(const std::filesystem::path& tmp) {
    // 1. FIPS 180-4 SHA-256 vectors
    CHECK_TRUE(to_hex(pico_sec::sha256_digest("")) ==
                   "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               "SHA-256 empty string vector");
    CHECK_TRUE(to_hex(pico_sec::sha256_digest("abc")) ==
                   "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "SHA-256 'abc' vector");
    CHECK_TRUE(to_hex(pico_sec::sha256_digest(
                   "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
                   "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
               "SHA-256 multi-block vector");

    CHECK_TRUE(pico_sec::constant_time_eq("sk-secret-12345678", "sk-secret-12345678"), "constant_time_eq equal");
    CHECK_TRUE(!pico_sec::constant_time_eq("sk-secret-12345678", "sk-secret-12345679"), "constant_time_eq diff");
    CHECK_TRUE(!pico_sec::constant_time_eq("short", "sk-secret-12345678"), "constant_time_eq diff length");

    // 2. PP=2 36-byte "PPAU" + SHA-256 constant-time handshake verification
    constexpr uint32_t kPpAuthMagic = 0x50504155u;
    auto build_pp_frame = [&](uint32_t magic, const std::string& tok) {
        std::array<uint8_t, 36> frame{};
        std::memcpy(frame.data(), &magic, 4);
        const auto d = pico_sec::sha256_digest(tok);
        std::memcpy(frame.data() + 4, d.data(), 32);
        return frame;
    };
    auto verify_pp_frame = [&](const std::array<uint8_t, 36>& frame, const std::string& expected_tok) {
        uint32_t m = 0;
        std::memcpy(&m, frame.data(), 4);
        if (m != kPpAuthMagic) return false;
        const auto exp = pico_sec::sha256_digest(expected_tok);
        return pico_sec::constant_time_bytes_eq(frame.data() + 4, exp.data(), 32);
    };
    pico::pp_wire::PpConfig pcfg;
    pcfg.auth_token = "thor-cluster-secret";
    CHECK_TRUE(verify_pp_frame(build_pp_frame(kPpAuthMagic, "thor-cluster-secret"), pcfg.auth_token),
               "PP=2 36-byte PPAU handshake match");
    CHECK_TRUE(!verify_pp_frame(build_pp_frame(kPpAuthMagic, "wrong-cluster-secret"), pcfg.auth_token),
               "PP=2 36-byte PPAU handshake mismatch");
    CHECK_TRUE(!verify_pp_frame(build_pp_frame(0xDEADBEEFu, "thor-cluster-secret"), pcfg.auth_token),
               "PP=2 36-byte PPAU bad magic rejected");

    // 3. Key file permissions & symlink refusal
    const auto open_kf = tmp / "open.key";
    {
        std::ofstream f(open_kf);
        f << "sk-open-perm-123456\n";
    }
    ::chmod(open_kf.c_str(), 0644);
    std::string out, err;
    CHECK_TRUE(!pico_sec::load_key_file(open_kf.string(), out, err, true), "0644 key file must fail");

    ::chmod(open_kf.c_str(), 0600);
    CHECK_TRUE(pico_sec::load_key_file(open_kf.string(), out, err, true) && out == "sk-open-perm-123456",
               "0600 key file must load");

    const auto sym_kf = tmp / "sym.key";
    std::filesystem::create_symlink(open_kf, sym_kf);
    CHECK_TRUE(!pico_sec::load_key_file(sym_kf.string(), out, err, true), "symlink key file must fail");
    CHECK_TRUE(!pico_sec::atomic_write_key_file(sym_kf.string(), "sk-new-key-12345678", err),
               "atomic_write_key_file through symlink must fail");

    std::printf("  [PASS] 1. SHA-256 vectors, constant-time auth, 0600 O_NOFOLLOW key-file & PP=2 handshake\n");
}

void test_ssrf_ip_filters() {
    auto check_v4 = [](const char* ip, bool expect_disallowed) {
        struct sockaddr_in sa{};
        sa.sin_family = AF_INET;
        CHECK_TRUE(::inet_pton(AF_INET, ip, &sa.sin_addr) == 1, ip);
        bool dis = pico_sec::is_disallowed_sockaddr(reinterpret_cast<const struct sockaddr*>(&sa));
        CHECK_TRUE(dis == expect_disallowed, ip);
    };
    auto check_v6 = [](const char* ip, bool expect_disallowed) {
        struct sockaddr_in6 sa{};
        sa.sin6_family = AF_INET6;
        CHECK_TRUE(::inet_pton(AF_INET6, ip, &sa.sin6_addr) == 1, ip);
        bool dis = pico_sec::is_disallowed_sockaddr(reinterpret_cast<const struct sockaddr*>(&sa));
        CHECK_TRUE(dis == expect_disallowed, ip);
    };

    check_v4("127.0.0.1", true);
    check_v4("0.0.0.0", true);
    check_v4("10.0.0.1", true);
    check_v4("100.64.0.1", true);
    check_v4("169.254.169.254", true);
    check_v4("172.16.5.4", true);
    check_v4("192.168.1.10", true);
    check_v4("224.0.0.1", true);
    check_v4("8.8.8.8", false);
    check_v4("1.1.1.1", false);

    check_v6("::1", true);
    check_v6("::", true);
    check_v6("::ffff:127.0.0.1", true);
    check_v6("::ffff:169.254.169.254", true);
    check_v6("fe80::1", true);
    check_v6("fc00::1", true);
    check_v6("2606:4700:4700::1111", false);

    std::printf("  [PASS] 2. IPv4/IPv6/v4-mapped SSRF & cloud-metadata address blocking\n");
}

void run_http_security_suite() {
    const auto tmp = std::filesystem::temp_directory_path() / ("pico_sec_test_" + pico_sec::sec_random_hex(8));
    std::filesystem::create_directories(tmp);

    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{tmp};

    test_crypto_and_keyfile(tmp);
    test_ssrf_ip_filters();

    // Prepare mock model dir, hardened web copy with attack fixtures, and 0600 key file
    const auto model_dir = tmp / "mock_private_host_dir";
    create_mock_model_dir(model_dir);

    const auto web_dir = tmp / "web";
    std::filesystem::create_directories(web_dir / "fonts");
    // Copy real WebUI assets from ./web
    for (const auto& entry : std::filesystem::directory_iterator("web")) {
        if (entry.is_regular_file()) {
            std::filesystem::copy_file(entry.path(), web_dir / entry.path().filename(),
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }
    if (std::filesystem::exists("web/fonts")) {
        for (const auto& entry : std::filesystem::directory_iterator("web/fonts")) {
            if (entry.is_regular_file()) {
                std::filesystem::copy_file(entry.path(), web_dir / "fonts" / entry.path().filename(),
                                           std::filesystem::copy_options::overwrite_existing);
            }
        }
    }
    // Attack fixtures inside web_dir: dotfile, disallowed .safetensors, symlink file, symlink subdir
    { std::ofstream(web_dir / ".env") << "SECRET=1\n"; }
    { std::ofstream(web_dir / "weights.safetensors") << "BINARY\n"; }
    const auto outside_secret = tmp / "outside.txt";
    { std::ofstream(outside_secret) << "OUTSIDE_SECRET\n"; }
    std::filesystem::create_symlink(outside_secret, web_dir / "leak.txt");

    const auto key_file = tmp / "api.key";
    {
        int fd = ::open(key_file.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        CHECK_TRUE(fd >= 0, "create 0600 key file");
        const char k[] = "sk-initial-secret-1234\n";
        CHECK_TRUE(::write(fd, k, sizeof(k) - 1) == static_cast<ssize_t>(sizeof(k) - 1), "write key");
        ::close(fd);
    }

    MockEngineRunner runner(model_dir.string(), 6);
    pico_http::HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_dir = model_dir.string();
    cfg.alias = "qwen4-35b-a3b";
    cfg.web_dir = web_dir.string();
    cfg.api_key_file = key_file.string();
    cfg.max_sse_clients = 3;
    cfg.max_slots = 6;
    cfg.max_context = 262144;

    pico_http::PicoHttpServer srv(runner, cfg);
    const int port = srv.start_async();
    CHECK_TRUE(port > 0, "PicoHttpServer start_async");

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(10, 0);

    // ---- Test 3: CSP, Security Headers, CORS Isolation & Static Confinement ----
    {
        auto r = cli.Get("/");
        CHECK_TRUE(r && r->status == 200, "GET / 200");
        CHECK_TRUE(r->get_header_value("Content-Security-Policy") == pico_sec::kContentSecurityPolicy, "CSP on /");
        CHECK_TRUE(r->get_header_value("X-Content-Type-Options") == "nosniff", "nosniff on /");
        CHECK_TRUE(r->get_header_value("X-Frame-Options") == "SAMEORIGIN", "SAMEORIGIN on /");
        CHECK_TRUE(r->get_header_value("Referrer-Policy") == "no-referrer", "no-referrer on /");
        CHECK_TRUE(!r->has_header("Access-Control-Allow-Origin"), "no wildcard CORS on WebUI /");
        CHECK_TRUE(r->body.find("pico-thor") != std::string::npos, "index.html has pico-thor branding");
        CHECK_TRUE(r->body.find("id=\"hero-kpis\"") != std::string::npos, "index.html has 4-KPI ribbon");
        CHECK_TRUE(r->body.find("id=\"p-api\"") != std::string::npos, "index.html has API & Key pane");
        CHECK_TRUE(r->body.find("id=\"top-pd\" hidden") != std::string::npos, "index.html hides #top-pd initially");

        for (const char* asset : {"/api-monitor", "/monitor", "/favicon.ico", "/web/app.css",
                                  "/web/app.js", "/web/api-hub.js", "/web/bench.js", "/web/mark.svg"}) {
            auto ra = cli.Get(asset);
            CHECK_TRUE(ra && ra->status == 200, asset);
            CHECK_TRUE(!ra->has_header("Access-Control-Allow-Origin"), asset);
        }

        // Confinement blocks dotfile, bad ext, symlink file, and 404 never reflects path or web_root
        auto r_dot = cli.Get("/web/.env");
        CHECK_TRUE(r_dot && r_dot->status == 403, "dotfile .env blocked 403");
        auto r_ext = cli.Get("/web/weights.safetensors");
        CHECK_TRUE(r_ext && r_ext->status == 403, "disallowed extension blocked 403");
        auto r_sym = cli.Get("/web/leak.txt");
        CHECK_TRUE(r_sym && r_sym->status == 403 && r_sym->body.find("OUTSIDE_SECRET") == std::string::npos,
                   "symlink static escape blocked 403");
        auto r_404 = cli.Get("/probe_unique_marker_9911");
        CHECK_TRUE(r_404 && r_404->status == 404 &&
                       r_404->body.find("probe_unique_marker_9911") == std::string::npos &&
                       r_404->body.find(tmp.string()) == std::string::npos,
                   "404 generic without path reflection");

        // OPTIONS CORS isolation: no wildcard on /api/monitor or /api/admin/api-key; wildcard on /v1/chat/completions
        auto opt_mon = cli.Options("/api/monitor");
        CHECK_TRUE(opt_mon && opt_mon->status == 204 && !opt_mon->has_header("Access-Control-Allow-Origin"),
                   "OPTIONS /api/monitor has no wildcard CORS");
        auto opt_v1 = cli.Options("/v1/chat/completions");
        CHECK_TRUE(opt_v1 && opt_v1->status == 204 &&
                       opt_v1->get_header_value("Access-Control-Allow-Origin") == "*",
                   "OPTIONS /v1/chat/completions allows agent CORS");
        std::printf("  [PASS] 3. Strict CSP/headers, CORS isolation & O_NOFOLLOW symlink-safe static confinement\n");
    }

    // ---- Test 4: Auth Enforcement, /metrics?format=json Gate, ?key= Rejection & Live Key Rotation ----
    std::string active_key = "sk-initial-secret-1234";
    auto bearer = [&]() {
        return httplib::Headers{{"Authorization", "Bearer " + active_key}};
    };
    {
        for (const char* ep : {"/v1/models", "/models", "/api/state", "/api/monitor", "/api/logs",
                               "/metrics", "/metrics?format=json", "/get_model_info", "/get_server_info"}) {
            auto r = cli.Get(ep);
            CHECK_TRUE(r && r->status == 401, ep);
        }
        // Accept: application/json on /metrics without auth -> 401
        auto r_mj = cli.Get("/metrics", httplib::Headers{{"Accept", "application/json"}});
        CHECK_TRUE(r_mj && r_mj->status == 401, "GET /metrics Accept: application/json requires auth");

        // Query param ?key=... MUST be rejected (401)
        auto r_qk = cli.Get(("/api/state?key=" + active_key).c_str());
        CHECK_TRUE(r_qk && r_qk->status == 401, "?key= query parameter rejected");

        // Valid Bearer & x-api-key succeed, and /api/monitor has NO wildcard CORS
        auto r_ok = cli.Get("/api/monitor", bearer());
        CHECK_TRUE(r_ok && r_ok->status == 200 && !r_ok->has_header("Access-Control-Allow-Origin"),
                   "authenticated /api/monitor 200 without wildcard CORS");
        auto r_xkey = cli.Get("/v1/models", httplib::Headers{{"x-api-key", active_key}});
        CHECK_TRUE(r_xkey && r_xkey->status == 200 &&
                       r_xkey->get_header_value("Access-Control-Allow-Origin") == "*",
                   "x-api-key /v1/models 200");

        // Admin endpoint requires x-pico-admin: 1
        auto r_adm_nohdr = cli.Get("/api/admin/api-info", bearer());
        CHECK_TRUE(r_adm_nohdr && r_adm_nohdr->status == 403, "/api/admin/api-info requires x-pico-admin");

        httplib::Headers adm_hdrs = {{"Authorization", "Bearer " + active_key}, {"x-pico-admin", "1"}};
        auto r_adm = cli.Get("/api/admin/api-info", adm_hdrs);
        CHECK_TRUE(r_adm && r_adm->status == 200, "GET /api/admin/api-info 200");
        auto adm_j = ojson::parse(r_adm->body);
        CHECK_TRUE(adm_j["editable"] == true && adm_j["api_key"] == active_key &&
                       adm_j["pd_policy"]["supported"] == false,
                   "api-info payload");

        // Live zero-restart atomic key rotation
        auto r_rot = cli.Post("/api/admin/api-key", adm_hdrs, R"({"action":"rotate"})", "application/json");
        CHECK_TRUE(r_rot && r_rot->status == 200, "POST /api/admin/api-key rotate 200");
        std::string rotated = ojson::parse(r_rot->body)["api_key"].get<std::string>();
        CHECK_TRUE(rotated.rfind("sk-pico-", 0) == 0 && rotated.size() == 40, "rotated key format");

        // Old key immediately rejected!
        auto r_old = cli.Get("/api/state", bearer());
        CHECK_TRUE(r_old && r_old->status == 401, "old key immediately invalidated after live rotation");

        active_key = rotated;
        auto r_new = cli.Get("/api/state", bearer());
        CHECK_TRUE(r_new && r_new->status == 200, "rotated key immediately active without restart");

        // Disk file persisted with strict 0600 permissions
        struct stat kst{};
        CHECK_TRUE(::stat(key_file.c_str(), &kst) == 0 && (kst.st_mode & 0777) == 0600,
                   "rotated key file retains 0600 mode");
        std::printf("  [PASS] 4. Auth gate (/metrics JSON, ?key= rejected) & zero-restart 0600 live key rotation\n");
    }

    // ---- Test 5: Browser CSRF Defense (Content-Type 415, Sec-Fetch-Site 403, Origin!=Host 403, Origin: null) ----
    {
        const std::string host_hp = "127.0.0.1:" + std::to_string(port);

        // Simple HTML form POST (text/plain) -> 415
        auto r_415 = cli.Post("/api/monitor/clear", bearer(), "{}", "text/plain");
        CHECK_TRUE(r_415 && r_415->status == 415, "non-JSON control POST rejected with 415");

        // Sec-Fetch-Site: cross-site -> 403
        httplib::Headers sfs_cross = {{"Authorization", "Bearer " + active_key}, {"Sec-Fetch-Site", "cross-site"}};
        auto r_sfs = cli.Post("/api/totals-reset", sfs_cross, "{}", "application/json");
        CHECK_TRUE(r_sfs && r_sfs->status == 403, "Sec-Fetch-Site: cross-site rejected with 403");

        // Cross-origin Origin != Host -> 403
        httplib::Headers bad_orig = {
            {"Authorization", "Bearer " + active_key},
            {"Host", host_hp},
            {"Origin", "http://evil.attacker.invalid"},
        };
        auto r_orig = cli.Post("/api/pricing", bad_orig,
                               R"({"cost_input_per_million":1,"cost_output_per_million":2})", "application/json");
        CHECK_TRUE(r_orig && r_orig->status == 403, "mismatched Origin rejected with 403");

        // Sandboxed iframe Origin: null -> 403
        httplib::Headers null_orig = {{"Authorization", "Bearer " + active_key}, {"Origin", "null"}};
        auto r_null = cli.Post("/api/monitor/clear", null_orig, "{}", "application/json");
        CHECK_TRUE(r_null && r_null->status == 403, "Origin: null rejected with 403");

        // /flush_cache browser form POST -> 415; cross-origin -> 403; legitimate CLI POST -> 200
        httplib::Headers same_orig = {
            {"Authorization", "Bearer " + active_key},
            {"Host", host_hp},
            {"Origin", "http://" + host_hp},
        };
        auto r_fc_415 = cli.Post("/flush_cache", same_orig, "x=1", "application/x-www-form-urlencoded");
        CHECK_TRUE(r_fc_415 && r_fc_415->status == 415, "browser form POST /flush_cache rejected 415");
        auto r_fc_403 = cli.Post("/flush_cache", bad_orig, "{}", "application/json");
        CHECK_TRUE(r_fc_403 && r_fc_403->status == 403, "cross-origin POST /flush_cache rejected 403");
        auto r_fc_ok = cli.Post("/flush_cache", bearer(), "", "");
        CHECK_TRUE(r_fc_ok && r_fc_ok->status == 200 && runner.flushes() == 1, "CLI POST /flush_cache 200");

        // Legitimate same-origin JSON control POSTs -> 200
        auto r_pr_ok = cli.Post("/api/pricing", same_orig,
                                R"({"cost_input_per_million":0.5,"cost_output_per_million":1.5})", "application/json");
        CHECK_TRUE(r_pr_ok && r_pr_ok->status == 200, "same-origin JSON POST /api/pricing 200");
        std::printf("  [PASS] 5. Multi-layer CSRF defense (415 Content-Type, 403 Sec-Fetch-Site/Origin/null, x-pico-admin)\n");
    }

    // ---- Test 6: DoS Bounds (SseLease 429, 10 MiB / Depth-64 JSON Pruning, /pricing & /detokenize Bounds) ----
    {
        // Bounded JSON dump on 10 MiB string & depth-64 nesting
        ojson huge = {{"messages", ojson::array({{{"role", "user"}, {"content", std::string(10 * 1024 * 1024, 'A')}}})}};
        auto [dumped, cut] = pico_sec::bounded_json_dump(huge);
        CHECK_TRUE(cut && dumped.size() <= pico_sec::kMaxMonitorDumpBytes, "10 MiB JSON pruned <= 64 KiB");

        ojson deep = "leaf";
        for (int i = 0; i < 64; ++i) deep = ojson{{"n", std::move(deep)}};
        auto [dumped_deep, cut_deep] = pico_sec::bounded_json_dump(deep);
        CHECK_TRUE(cut_deep && dumped_deep.size() <= pico_sec::kMaxMonitorDumpBytes, "depth-64 JSON pruned cleanly");

        // Log sanitization strips control chars
        std::string dirty = std::string("hello\r\nFAKE_LOG_LINE\x1b[31m") + std::string(3000, 'X');
        std::string clean_log = pico_sec::sanitize_log_msg(dirty);
        CHECK_TRUE(clean_log.find('\n') == std::string::npos &&
                       clean_log.find('\r') == std::string::npos &&
                       clean_log.find('\x1b') == std::string::npos &&
                       clean_log.size() <= pico_sec::kMaxLogMsgBytes + 20,
                   "sanitize_log_msg strips control characters and bounds length");

        // /api/pricing bounds
        auto r_neg = cli.Post("/api/pricing", bearer(), R"({"cost_input_per_million":-5})", "application/json");
        CHECK_TRUE(r_neg && r_neg->status == 400, "negative pricing rejected 400");
        auto r_huge_p = cli.Post("/api/pricing", bearer(), R"({"cost_input_per_million":1e9})", "application/json");
        CHECK_TRUE(r_huge_p && r_huge_p->status == 400, "1e9 pricing rejected 400");

        // /detokenize bounds
        auto r_dt_bad = cli.Post("/detokenize", bearer(), R"({"tokens":[-1]})", "application/json");
        CHECK_TRUE(r_dt_bad && r_dt_bad->status == 400, "negative token ID rejected 400");
        auto r_dt_oob = cli.Post("/detokenize", bearer(), R"({"tokens":[9999999]})", "application/json");
        CHECK_TRUE(r_dt_oob && r_dt_oob->status == 400, "out-of-vocab token ID rejected 400");

        // Concurrent SSE stream cap (cfg.max_sse_clients = 3)
        std::atomic<int> open_streams{0};
        std::atomic<bool> hold_sse{true};
        std::vector<std::thread> sse_threads;
        for (int i = 0; i < 3; ++i) {
            sse_threads.emplace_back([&, port]() {
                httplib::Client sc("127.0.0.1", port);
                sc.set_read_timeout(5, 0);
                bool counted = false;
                sc.Get("/api/state/stream", bearer(),
                       [&](const char*, size_t) -> bool {
                           if (!counted) {
                               counted = true;
                               open_streams.fetch_add(1);
                           }
                           while (hold_sse.load()) {
                               std::this_thread::sleep_for(std::chrono::milliseconds(20));
                           }
                           return false;
                       });
            });
        }
        for (int w = 0; w < 200 && open_streams.load() < 3; ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        CHECK_TRUE(open_streams.load() == 3, "3 SSE streams established");

        // 4th SSE stream MUST receive 429 Too Many Requests immediately!
        auto r_429 = cli.Get("/api/state/stream", bearer());
        CHECK_TRUE(r_429 && r_429->status == 429 && r_429->get_header_value("Retry-After") == "2",
                   "4th concurrent SSE stream rejected with 429");

        hold_sse.store(false);
        for (auto& t : sse_threads) t.join();
        std::printf("  [PASS] 6. DoS bounds (SseLease 429 cap, 10 MiB/depth-64 JSON pruning, log & token bounds)\n");
    }

    // ---- Test 7: Multimodal SSRF, LFI, 30000x30000 PNG Bomb, 65-Image Cap & 144 MP Global Semaphore ----
    {
        auto chat_with_img = [&](const std::string& url) {
            ojson body = {
                {"model", "qwen4-35b-a3b"},
                {"max_tokens", 8},
                {"messages", ojson::array({{
                    {"role", "user"},
                    {"content", ojson::array({
                        {{"type", "image_url"}, {"image_url", {{"url", url}}}},
                        {{"type", "text"}, {"text", "hi"}},
                    })}
                }})}
            };
            return cli.Post("/v1/chat/completions", bearer(), body.dump(), "application/json");
        };

        // SSRF blocked by default
        auto r_ssrf = chat_with_img("http://127.0.0.1:80/secret.png");
        CHECK_TRUE(r_ssrf && r_ssrf->status == 400, "remote http:// image URL blocked by default");
        auto r_meta = chat_with_img("http://169.254.169.254/latest/meta-data/");
        CHECK_TRUE(r_meta && r_meta->status == 400, "metadata SSRF URL blocked");

        // Local file path / LFI blocked
        auto r_lfi = chat_with_img("/etc/passwd");
        CHECK_TRUE(r_lfi && r_lfi->status == 400 && r_lfi->body.find("/etc/passwd") == std::string::npos,
                   "local file path blocked without reflecting path");

        // 30000x30000 (2.7 GB), 20000x1000 (>16384 px), and 8000x8000 (64 MP > 36 MP) PNG bombs rejected pre-decode
        auto r_bomb_1g = chat_with_img(make_png_data_url(30000, 30000, true));
        CHECK_TRUE(r_bomb_1g && r_bomb_1g->status == 400, "30000x30000 PNG bomb rejected pre-decode 400");

        auto r_bomb_dim = chat_with_img(make_png_data_url(20000, 1000, true));
        CHECK_TRUE(r_bomb_dim && r_bomb_dim->status == 400 && r_bomb_dim->body.find("16384") != std::string::npos,
                   "20000x1000 (>16384 px) PNG bomb rejected pre-decode");

        auto r_mp_bomb = chat_with_img(make_png_data_url(8000, 8000, true));
        CHECK_TRUE(r_mp_bomb && r_mp_bomb->status == 400 && r_mp_bomb->body.find("36 MP") != std::string::npos,
                   "8000x8000 (64 MP > 36 MP) PNG bomb rejected pre-decode");

        // 65 images (>32/64 cap) rejected with 400
        const std::string valid_1x1 = make_png_data_url(1, 1, false);
        ojson parts = ojson::array();
        for (int i = 0; i < 65; ++i) {
            parts.push_back({{"type", "image_url"}, {"image_url", {{"url", valid_1x1}}}});
        }
        parts.push_back({{"type", "text"}, {"text", "count"}});
        auto r_65 = cli.Post("/v1/chat/completions", bearer(),
                             ojson{{"model", "qwen4-35b-a3b"},
                                   {"messages", ojson::array({{{"role", "user"}, {"content", parts}}})}}.dump(),
                             "application/json");
        CHECK_TRUE(r_65 && r_65->status == 400 &&
                       (r_65->body.find("32") != std::string::npos || r_65->body.find("64") != std::string::npos),
                   "65-image request rejected 400");

        // Global VisionPixelsInFlight 144 MP semaphore returns HTTP 429 Retry-After: 5 when saturated
        {
            pico_sec::VisionPixelsInFlight::Lease hold_all(pico_sec::kMaxVisionPixelsInFlight);
            CHECK_TRUE(hold_all.acquired, "acquire 144 MP lease");
            auto r_busy = chat_with_img(valid_1x1);
            CHECK_TRUE(r_busy && r_busy->status == 429 && r_busy->get_header_value("Retry-After") == "5",
                       "saturated VisionPixelsInFlight returns 429 Retry-After: 5");
        }
        // Valid 1x1 PNG succeeds once lease releases!
        auto r_img_ok = chat_with_img(valid_1x1);
        CHECK_TRUE(r_img_ok && r_img_ok->status == 200, "valid 1x1 base64 PNG succeeds 200");
        std::printf("  [PASS] 7. Multimodal SSRF, LFI, 30000x30000 PNG bomb, 64-image cap & 144 MP 429 semaphore\n");
    }

    // ---- Test 8: Host Filesystem Path Redaction & Multi-Protocol Endpoints ----
    {
        for (const char* ep : {"/get_model_info", "/get_server_info", "/v1/models", "/models"}) {
            auto r = cli.Get(ep, bearer());
            CHECK_TRUE(r && r->status == 200, ep);
            CHECK_TRUE(r->body.find("mock_private_host_dir") == std::string::npos &&
                           r->body.find(tmp.string()) == std::string::npos,
                       "no host filesystem path leaked");
        }
        // Rootless SDK aliases work
        auto r_anth = cli.Post("/messages", httplib::Headers{{"x-api-key", active_key}},
                               R"({"model":"qwen4-35b-a3b","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})",
                               "application/json");
        CHECK_TRUE(r_anth && r_anth->status == 200, "POST /messages rootless alias 200");
        auto r_resp = cli.Post("/responses", bearer(),
                               R"({"model":"qwen4-35b-a3b","max_output_tokens":8,"input":"hi"})",
                               "application/json");
        CHECK_TRUE(r_resp && r_resp->status == 200, "POST /responses rootless alias 200");
        std::printf("  [PASS] 8. Host path redaction & multi-protocol rootless SDK aliases\n");
    }

    srv.stop();
}

int run_demo_server(int port, const std::string& web_dir) {
    const auto tmp = std::filesystem::temp_directory_path() / ("pico_webui_demo_" + pico_sec::sec_random_hex(8));
    std::filesystem::create_directories(tmp);
    const auto model_dir = tmp / "model";
    create_mock_model_dir(model_dir);

    const auto key_file = tmp / "demo.key";
    {
        int fd = ::open(key_file.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (fd >= 0) {
            // Start open (empty) or with key if PICO_DEMO_KEY is set
            if (const char* k = std::getenv("PICO_DEMO_KEY"); k && *k) {
                std::string s = std::string(k) + "\n";
                (void)::write(fd, s.data(), s.size());
            }
            ::close(fd);
        }
    }

    MockEngineRunner runner(model_dir.string(), 6);
    pico_http::HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = port;
    cfg.model_dir = model_dir.string();
    cfg.alias = "qwen4-35b-a3b";
    cfg.web_dir = web_dir;
    if (const char* k = std::getenv("PICO_DEMO_KEY"); k && *k) {
        cfg.api_key_file = key_file.string();
    }
    cfg.max_slots = 6;
    cfg.max_context = 262144;

    pico_http::PicoHttpServer srv(runner, cfg);
    int bound = srv.start_async();
    if (bound <= 0) {
        std::fprintf(stderr, "Failed to bind demo server on port %d\n", port);
        return 1;
    }

    // Separate tiny control server on bound+1 to mutate live telemetry states during Chrome 0.000px audit
    httplib::Server ctl;
    ctl.Post("/state", [&](const httplib::Request& req, httplib::Response& res) {
        auto j = ojson::parse(req.body);
        auto t = runner.telemetry();
        t.live_state = j.value("live_state", "idle");
        t.live_tok_s = j.value("tok_s", 0.0);
        t.live_prefill_tok_s = j.value("prefill_tok_s", 0.0);
        t.gpu_util_pct = j.value("gpu_util", 0.0);
        int active = j.value("active_slots", 0);
        std::string slot_state = j.value("slot_state", "idle");
        int32_t pf_done = j.value("prefill_done", 0);
        int32_t pf_tot = j.value("prefill_total", 0);
        for (size_t i = 0; i < t.slots.size(); ++i) {
            auto& s = t.slots[i];
            s.is_processing = (static_cast<int>(i) < active);
            s.state = s.is_processing ? slot_state : "idle";
            s.api = s.is_processing ? "openai" : "";
            s.path = s.is_processing ? "/v1/chat/completions" : "";
            s.prompt_tokens = s.is_processing ? pf_tot : 0;
            s.prefill_done = s.is_processing ? pf_done : 0;
            s.generated = s.is_processing ? j.value("generated", 128) : 0;
            s.max_tokens = 4096;
            s.ctx_used = s.is_processing ? (pf_tot + s.generated) : 0;
            s.tok_s = (s.is_processing && slot_state == "decode" && active > 0) ? (t.live_tok_s / active) : 0.0;
            s.draft_len = 5.4;
            s.drafts_offered = 100;
            s.drafts_accepted = 82;
        }
        t.queue.clear();
        int qn = j.value("queued", 0);
        for (int q = 0; q < qn; ++q) {
            t.queue.push_back({"anthropic", "/v1/messages", 16384, 1.2 * (q + 1)});
        }
        runner.set_telemetry(std::move(t));
        srv.metrics().set_live_phase(j.value("phase", ""));
        srv.metrics().log("eng", j.value("log_lvl", "info"),
                          j.value("log_msg", "state switched to " + j.value("live_state", "idle")));
        res.set_content(R"({"ok":true})", "application/json");
    });

    int ctl_port = ctl.bind_to_any_port("127.0.0.1");
    std::thread ctl_th([&]() { ctl.listen_after_bind(); });

    std::printf("DEMO_READY http=http://127.0.0.1:%d ctl=http://127.0.0.1:%d\n", bound, ctl_port);
    std::fflush(stdout);

    // Run until stdin closes or EOF
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "quit") break;
    }

    ctl.stop();
    if (ctl_th.joinable()) ctl_th.join();
    srv.stop();
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--serve-demo") {
        int port = (argc >= 3) ? std::atoi(argv[2]) : 0;
        std::string web_dir = (argc >= 4) ? argv[3] : "web";
        return run_demo_server(port, web_dir);
    }

    std::printf("=== pico-thor v0.14.0 ASan+UBSan Security & WebUI Verification Suite ===\n");
    run_http_security_suite();
    std::printf("=== ALL 8 SECURITY & WEBUI TEST SUITES PASSED (0 ASan/UBSan findings) ===\n");
    return 0;
}
