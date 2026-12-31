#pragma once

// Unified C++20 WebUI & API Gateway Security Hardening Module for pico-thor
// (shared by pico-qwen4 and pico-muse; zero CUDA dependencies; ASan/UBSan clean).
// Implements Sparking-grade security controls:
//   - Length-hiding SHA-256 constant-time secret comparison
//   - 0600 O_NOFOLLOW API key file loading, 250ms mtime hot-reload & atomic rotation
//   - Strict CSP, X-Frame-Options, X-Content-Type-Options, Referrer-Policy headers
//   - CORS isolation (no wildcard CORS on WebUI / transcripts / admin / control routes)
//   - Browser CSRF defense (Sec-Fetch-Site, Origin == Host, Content-Type: application/json,
//     and x-pico-admin / x-sparking-admin custom header gate)
//   - Confinement-hardened static file serving (is_safe_asset_name, extension allowlist,
//     lstat symlink refusal, weakly_canonical root prefix check, O_NOFOLLOW 4 MiB cap)
//   - Bounded JSON pruning before serialization (prevents 64 MiB base64 dump OOM)
//   - Concurrent SSE stream lease cap & multimodal image bomb / SSRF / LFI guards

#include "../../third_party/httplib.h"
#include "../../third_party/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <utility>

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/random.h>
#endif

namespace pico_sec {

using ojson = nlohmann::ordered_json;

inline constexpr size_t kMaxStaticFileBytes       = 4ULL * 1024 * 1024;    // 4 MiB per static asset
inline constexpr size_t kMaxControlBodyBytes      = 2ULL * 1024 * 1024;    // 2 MiB max control POST
inline constexpr size_t kMaxAdminBodyBytes        = 65536;                 // 64 KiB max admin POST
inline constexpr size_t kDefaultMaxBodyBytes      = 64ULL * 1024 * 1024;   // 64 MiB max /v1/* multimodal POST
inline constexpr size_t kMaxMonitorDumpBytes      = 65536;                 // 64 KiB pre-pruned monitor JSON
inline constexpr size_t kMaxLogMsgBytes           = 2048;                  // 2 KiB per log entry
inline constexpr int    kDefaultMaxSseClients     = 12;                    // concurrent WebUI SSE streams
inline constexpr int    kMaxImagesPerRequest      = 64;                    // max images in a single request
inline constexpr size_t kMaxImageEncodedBytes     = 32ULL * 1024 * 1024;   // 32 MiB encoded image payload
inline constexpr int    kMaxRawImageDim           = 16384;                 // max width or height before decode
inline constexpr uint64_t kMaxRawImagePixels      = 36000000ULL;           // 36 MP (~144 MiB RGBA cap)
inline constexpr uint64_t kMaxVisionPixelsInFlight = 144000000ULL;         // global concurrent decode cap

inline constexpr const char* kContentSecurityPolicy =
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
    "base-uri 'none'; frame-ancestors 'self'";

inline constexpr const char* kAgentAllowHeaders =
    "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, "
    "anthropic-workspace-id, anthropic-dangerous-direct-browser-access, "
    "x-claude-code-session-id, x-claude-code-agent-id, x-claude-code-parent-agent-id, "
    "x-claude-code-request-class, x-claude-code-agent-type, x-claude-code-compaction, "
    "x-claude-code-context-compacted, x-claude-code-prev-tool-durations, "
    "x-claude-code-prompt-id, Accept";

inline std::string trim_ascii(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

inline std::string lower_ascii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

inline size_t configured_max_body_bytes() {
    if (const char* raw = std::getenv("PICO_MAX_BODY_MB"); raw && *raw) {
        long mb = std::strtol(raw, nullptr, 10);
        if (mb >= 1 && mb <= 256) {
            return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
        }
    }
    return kDefaultMaxBodyBytes;
}

inline int configured_max_sse_clients() {
    if (const char* raw = std::getenv("PICO_MAX_SSE_CLIENTS"); raw && *raw) {
        long n = std::strtol(raw, nullptr, 10);
        if (n >= 2 && n <= 128) return static_cast<int>(n);
    }
    return kDefaultMaxSseClients;
}

// ============================================================================
// Cryptographic SHA-256 & Length-Hiding Constant-Time Comparison
// ============================================================================

inline std::array<uint8_t, 32> sha256_digest(std::string_view data) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](uint32_t x, unsigned n) constexpr noexcept -> uint32_t {
        return (x >> n) | (x << (32u - n));
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(data.data());
    const size_t len = data.size();
    size_t off = 0;
    while (off + 64 <= len) {
        compress(ptr + off);
        off += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, ptr + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem < 56) ? 1 : 2;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_blocks * 64 - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    }
    compress(tail);
    if (pad_blocks == 2) compress(tail + 64);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
    return out;
}

inline bool constant_time_eq(std::string_view a, std::string_view b) noexcept {
    const auto da = sha256_digest(a);
    const auto db = sha256_digest(b);
    volatile uint8_t diff = 0;
    for (size_t i = 0; i < 32; ++i) {
        diff = static_cast<uint8_t>(diff | (da[i] ^ db[i]));
    }
    return diff == 0;
}

inline bool constant_time_bytes_eq(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
    volatile uint8_t diff = 0;
    for (size_t i = 0; i < n; ++i) {
        diff = static_cast<uint8_t>(diff | (a[i] ^ b[i]));
    }
    return diff == 0;
}

inline bool sec_random_bytes(uint8_t* dst, size_t len) noexcept {
    if (len == 0) return true;
    size_t off = 0;
#ifdef __linux__
    while (off < len) {
        ssize_t r = ::getrandom(dst + off, len - off, 0);
        if (r > 0) {
            off += static_cast<size_t>(r);
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        break;
    }
    if (off == len) return true;
#endif
    int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        while (off < len) {
            ssize_t r = ::read(fd, dst + off, len - off);
            if (r > 0) {
                off += static_cast<size_t>(r);
                continue;
            }
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        ::close(fd);
    }
    if (off < len) {
        // Last-resort OS CSPRNG fallback via std::random_device per word
        std::random_device rd;
        while (off < len) {
            uint32_t v = rd();
            size_t take = std::min<size_t>(sizeof(v), len - off);
            std::memcpy(dst + off, &v, take);
            off += take;
        }
    }
    return true;
}

inline std::string sec_random_hex(size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t nbytes = (n + 1) / 2;
    std::vector<uint8_t> buf(nbytes, 0);
    sec_random_bytes(buf.data(), buf.size());
    std::string out;
    out.reserve(n);
    for (size_t i = 0; i < nbytes && out.size() < n; ++i) {
        out.push_back(kHex[(buf[i] >> 4) & 0xF]);
        if (out.size() < n) out.push_back(kHex[buf[i] & 0xF]);
    }
    return out;
}

// ============================================================================
// 0600 O_NOFOLLOW API Key File Loader & Zero-Restart Atomic Key Manager
// ============================================================================

inline bool is_valid_api_key_value(std::string_view k) {
    if (k.size() < 8 || k.size() > 128) return false;
    for (unsigned char c : k) {
        if (c < 0x21 || c > 0x7E) return false;
    }
    return true;
}

inline bool load_key_file(const std::string& path, std::string& out, std::string& err,
                          bool check_mode_0600 = true) {
    out.clear();
    err.clear();
    if (path.empty()) return true;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        err = "cannot open key file (or symlink refused)";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "key file is not a regular file";
        return false;
    }
    if (check_mode_0600 && (st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "key file permissions too open (require chmod 600)";
        return false;
    }
    if (st.st_size < 0 || st.st_size > 4096) {
        ::close(fd);
        err = "key file size invalid (>4 KiB)";
        return false;
    }
    std::string raw;
    char buf[512];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "read error on key file";
            return false;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > 4096) {
            ::close(fd);
            err = "key file grew past 4 KiB";
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    out = trim_ascii(raw);
    if (out.empty()) {
        err = "key file is empty";
        return false;
    }
    return true;
}

inline bool atomic_write_key_file(const std::string& path, const std::string& new_key,
                                  std::string& err) {
    err.clear();
    if (path.empty()) {
        err = "Server was not started with --api-key-file FILE";
        return false;
    }
    if (!is_valid_api_key_value(new_key)) {
        err = "API key must be 8-128 printable non-whitespace ASCII characters";
        return false;
    }
    struct stat lst{};
    if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
        err = "Refusing to write through symlink key path";
        return false;
    }
    const std::string tmp_path = path + ".tmp." + sec_random_hex(8);
    int fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        err = "Cannot create temporary key file in key directory";
        return false;
    }
    if (::fchmod(fd, 0600) != 0) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "fchmod(0600) failed on temporary key file";
        return false;
    }
    const std::string payload = new_key + "\n";
    size_t off = 0;
    while (off < payload.size()) {
        ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            err = "Write error saving temporary key file";
            return false;
        }
        off += static_cast<size_t>(n);
    }
    (void)::fsync(fd);
    ::close(fd);
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "Atomic rename onto key file failed";
        return false;
    }
    return true;
}

class ApiKeyManager {
public:
    ApiKeyManager() = default;
    ApiKeyManager(std::string initial_key, std::string key_file)
        : key_file_(std::move(key_file)),
          live_key_(trim_ascii(initial_key)),
          last_check_(std::chrono::steady_clock::now()) {
        if (!key_file_.empty()) {
            std::error_code ec;
            auto mt = std::filesystem::last_write_time(key_file_, ec);
            if (!ec) {
                last_mtime_ = mt;
                has_mtime_ = true;
            }
            if (live_key_.empty()) {
                std::string loaded, err;
                if (load_key_file(key_file_, loaded, err, true) && !loaded.empty()) {
                    live_key_ = std::move(loaded);
                }
            }
        }
    }

    void configure(std::string initial_key, std::string key_file) {
        std::lock_guard<std::mutex> lk(mu_);
        key_file_ = std::move(key_file);
        live_key_ = trim_ascii(initial_key);
        last_check_ = std::chrono::steady_clock::now();
        has_mtime_ = false;
        if (!key_file_.empty()) {
            std::error_code ec;
            auto mt = std::filesystem::last_write_time(key_file_, ec);
            if (!ec) {
                last_mtime_ = mt;
                has_mtime_ = true;
            }
            if (live_key_.empty()) {
                std::string loaded, err;
                if (load_key_file(key_file_, loaded, err, true) && !loaded.empty()) {
                    live_key_ = std::move(loaded);
                }
            }
        }
    }

    std::string current_key() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!key_file_.empty()) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_check_ >= std::chrono::milliseconds(250)) {
                last_check_ = now;
                std::error_code ec;
                auto mt = std::filesystem::last_write_time(key_file_, ec);
                if (!ec && (!has_mtime_ || mt != last_mtime_)) {
                    std::string loaded, err;
                    if (load_key_file(key_file_, loaded, err, true) && !loaded.empty()) {
                        live_key_ = std::move(loaded);
                        last_mtime_ = mt;
                        has_mtime_ = true;
                    }
                }
            }
        }
        return live_key_;
    }

    bool enabled() const { return !current_key().empty(); }
    bool editable() const {
        std::lock_guard<std::mutex> lk(mu_);
        return !key_file_.empty();
    }
    std::string key_file_path() const {
        std::lock_guard<std::mutex> lk(mu_);
        return key_file_;
    }

    bool update_live_and_persist(const std::string& next_key, std::string& err) {
        std::string path;
        {
            std::lock_guard<std::mutex> lk(mu_);
            path = key_file_;
        }
        if (!atomic_write_key_file(path, next_key, err)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        live_key_ = next_key;
        last_check_ = std::chrono::steady_clock::now();
        std::error_code ec;
        auto mt = std::filesystem::last_write_time(key_file_, ec);
        if (!ec) {
            last_mtime_ = mt;
            has_mtime_ = true;
        }
        return true;
    }

private:
    mutable std::mutex mu_;
    std::string key_file_;
    mutable std::string live_key_;
    mutable std::filesystem::file_time_type last_mtime_{};
    mutable bool has_mtime_ = false;
    mutable std::chrono::steady_clock::time_point last_check_{};
};

// ============================================================================
// HTTP Security Headers, CORS Isolation, Auth & CSRF Defense
// ============================================================================

inline std::string json_dump_safe(const ojson& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

inline void add_security_headers(httplib::Response& res, const std::string& cors_origin = "") {
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("X-Frame-Options", "SAMEORIGIN");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Content-Security-Policy", kContentSecurityPolicy);
    if (!cors_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers",
                       "Authorization, Content-Type, x-api-key, x-pico-admin, x-sparking-admin, Accept");
    }
}

inline void add_agent_cors_headers(httplib::Response& res) {
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", kAgentAllowHeaders);
}

inline bool is_agent_cors_route(std::string_view path) {
    return path.rfind("/v1/", 0) == 0 ||
           path == "/models" || path.rfind("/models/", 0) == 0 ||
           path == "/chat/completions" || path == "/completions" ||
           path == "/messages" || path.rfind("/messages/", 0) == 0 ||
           path == "/responses" || path.rfind("/responses/", 0) == 0 ||
           path == "/tokenize" || path == "/detokenize" ||
           path == "/health_generate" || path == "/get_model_info" ||
           path == "/api/hello" || path == "/api/event_logging/batch";
}

inline void send_sec_json(httplib::Response& res, int status, const ojson& obj,
                          const std::string& cors_origin = "", bool agent_route = false) {
    if (agent_route) {
        add_agent_cors_headers(res);
    } else {
        add_security_headers(res, cors_origin);
    }
    res.set_header("Cache-Control", "no-store");
    res.status = status;
    res.set_content(json_dump_safe(obj), "application/json; charset=utf-8");
}

inline void send_sec_error(httplib::Response& res, int status, const std::string& msg,
                           const std::string& cors_origin = "",
                           const std::string& type = "invalid_request_error",
                           const std::string& code = "",
                           bool agent_route = false) {
    ojson err = ojson{{"message", msg}, {"type", type}};
    if (!code.empty()) err["code"] = code;
    send_sec_json(res, status, ojson{{"error", std::move(err)}}, cors_origin, agent_route);
}

inline std::string extract_supplied_api_key(const httplib::Request& req) {
    if (req.has_header("Authorization")) {
        std::string auth = trim_ascii(req.get_header_value("Authorization"));
        if (auth.size() >= 7) {
            std::string pfx = lower_ascii(std::string_view(auth.data(), 7));
            if (pfx == "bearer ") {
                return trim_ascii(std::string_view(auth).substr(7));
            }
        }
    }
    if (req.has_header("x-api-key")) {
        return trim_ascii(req.get_header_value("x-api-key"));
    }
    // Security invariant: never accept ?key= in URL query parameters (leaks into logs/history).
    return "";
}

inline bool check_auth(const ApiKeyManager& km, const httplib::Request& req, httplib::Response& res,
                       const std::string& cors_origin = "", bool is_anthropic = false,
                       bool agent_route = false) {
    const std::string expected = km.current_key();
    if (expected.empty()) return true;
    const std::string supplied = extract_supplied_api_key(req);
    if (!supplied.empty() && constant_time_eq(supplied, expected)) {
        return true;
    }
    if (agent_route) {
        add_agent_cors_headers(res);
    } else {
        add_security_headers(res, cors_origin);
    }
    res.set_header("Cache-Control", "no-store");
    res.set_header("x-should-retry", "false");
    res.status = 401;
    if (is_anthropic) {
        res.set_content(
            R"json({"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}})json",
            "application/json; charset=utf-8");
    } else {
        res.set_content(
            R"json({"error":{"message":"Invalid API key","type":"authentication_error","code":"invalid_api_key"}})json",
            "application/json; charset=utf-8");
    }
    return false;
}

inline std::string extract_origin_host_port(std::string_view origin) {
    auto p = origin.find("://");
    if (p == std::string_view::npos) return "";
    std::string_view rest = origin.substr(p + 3);
    auto sl = rest.find('/');
    if (sl != std::string_view::npos) rest = rest.substr(0, sl);
    return lower_ascii(trim_ascii(rest));
}

inline std::string normalize_origin(std::string_view origin) {
    std::string s = lower_ascii(trim_ascii(origin));
    while (!s.empty() && s.back() == '/') s.pop_back();
    if (s.empty() || s == "null") return "";
    auto p = s.find("://");
    if (p == std::string::npos || p == 0 || p + 3 >= s.size()) return "";
    if (s.find('/', p + 3) != std::string::npos) return "";
    return s;
}

inline bool check_same_origin(const httplib::Request& req, httplib::Response& res,
                              const std::string& cors_origin = "") {
    const std::string allow_cors =
        (!cors_origin.empty() && cors_origin != "*") ? normalize_origin(cors_origin) : "";

    bool origin_matches_cors = false;
    if (req.has_header("Origin")) {
        const std::string orig = trim_ascii(req.get_header_value("Origin"));
        if (!orig.empty()) {
            const std::string orig_norm = normalize_origin(orig);
            const std::string orig_hp = extract_origin_host_port(orig);
            const std::string host_hp = lower_ascii(trim_ascii(req.get_header_value("Host")));
            const bool same_host = (!host_hp.empty() && !orig_hp.empty() && orig_hp == host_hp);
            origin_matches_cors = (!allow_cors.empty() && !orig_norm.empty() && orig_norm == allow_cors);
            if (orig_norm.empty() || orig_hp.empty() || (!same_host && !origin_matches_cors)) {
                send_sec_error(res, 403, "Cross-origin request rejected", cors_origin, "forbidden");
                return false;
            }
        }
    }
    if (req.has_header("Sec-Fetch-Site")) {
        const std::string sfs = lower_ascii(trim_ascii(req.get_header_value("Sec-Fetch-Site")));
        if (!sfs.empty() && sfs != "same-origin" && sfs != "none") {
            if (!origin_matches_cors) {
                send_sec_error(res, 403, "Cross-site request rejected", cors_origin, "forbidden");
                return false;
            }
        }
    }
    return true;
}

inline bool has_json_content_type(const httplib::Request& req) {
    const std::string ct = lower_ascii(trim_ascii(req.get_header_value("Content-Type")));
    return ct.rfind("application/json", 0) == 0;
}

inline bool check_control_post(const ApiKeyManager& km, const httplib::Request& req,
                               httplib::Response& res, const std::string& cors_origin = "") {
    if (req.body.size() > kMaxControlBodyBytes) {
        send_sec_error(res, 413, "Control request body exceeds 2 MiB limit",
                       cors_origin, "invalid_request_error", "payload_too_large");
        return false;
    }
    if (!check_auth(km, req, res, cors_origin, false, false)) return false;
    if (!check_same_origin(req, res, cors_origin)) return false;
    if (!has_json_content_type(req)) {
        send_sec_error(res, 415, "Content-Type must be application/json",
                       cors_origin, "invalid_request_error", "unsupported_media_type");
        return false;
    }
    return true;
}

inline bool check_flush_cache_post(const ApiKeyManager& km, const httplib::Request& req,
                                   httplib::Response& res, const std::string& cors_origin = "") {
    if (req.body.size() > kMaxAdminBodyBytes) {
        send_sec_error(res, 413, "Request body too large", cors_origin,
                       "invalid_request_error", "payload_too_large");
        return false;
    }
    if (!check_auth(km, req, res, cors_origin, false, false)) return false;
    if (!check_same_origin(req, res, cors_origin)) return false;
    // Any browser-originated POST carries Origin or Sec-Fetch-Site: require application/json
    // so cross-site HTML form / sendBeacon simple POSTs are rejected with 415.
    if ((req.has_header("Origin") || req.has_header("Sec-Fetch-Site")) && !has_json_content_type(req)) {
        send_sec_error(res, 415, "Content-Type must be application/json",
                       cors_origin, "invalid_request_error", "unsupported_media_type");
        return false;
    }
    return true;
}

inline bool check_admin_req(const ApiKeyManager& km, const httplib::Request& req,
                            httplib::Response& res, const std::string& cors_origin, bool is_post) {
    if (is_post && req.body.size() > kMaxAdminBodyBytes) {
        send_sec_error(res, 413, "Admin payload too large", cors_origin);
        return false;
    }
    if (!check_auth(km, req, res, cors_origin, false, false)) return false;
    if (!check_same_origin(req, res, cors_origin)) return false;
    const bool has_hdr = (trim_ascii(req.get_header_value("x-pico-admin")) == "1") ||
                         (trim_ascii(req.get_header_value("x-sparking-admin")) == "1");
    if (!has_hdr) {
        send_sec_error(res, 403, "Missing x-pico-admin or x-sparking-admin header",
                       cors_origin, "forbidden");
        return false;
    }
    if (is_post && !has_json_content_type(req)) {
        send_sec_error(res, 415, "Content-Type must be application/json",
                       cors_origin, "invalid_request_error", "unsupported_media_type");
        return false;
    }
    return true;
}

// ============================================================================
// Confinement-Hardened Static File Serving (O_NOFOLLOW + Symlink Refusal)
// ============================================================================

inline bool is_safe_asset_name(std::string_view name) {
    if (name.empty() || name.size() > 128) return false;
    if (name.front() == '.' || name.find("..") != std::string_view::npos) return false;
    for (char c : name) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline bool is_path_within_root(const std::filesystem::path& root,
                                const std::filesystem::path& candidate) {
    auto rit = root.begin();
    auto cit = candidate.begin();
    for (; rit != root.end(); ++rit, ++cit) {
        if (cit == candidate.end() || *rit != *cit) return false;
    }
    return true;
}

inline std::string lower_ext(const std::filesystem::path& p) {
    return lower_ascii(p.extension().string());
}

inline bool is_allowed_static_ext(const std::string& ext_lower) {
    return ext_lower == ".html" || ext_lower == ".js" || ext_lower == ".css" ||
           ext_lower == ".svg" || ext_lower == ".png" || ext_lower == ".ico" ||
           ext_lower == ".woff2" || ext_lower == ".txt" || ext_lower == ".json";
}

inline std::string mime_type_for_ext(const std::string& ext_lower) {
    if (ext_lower == ".html") return "text/html; charset=utf-8";
    if (ext_lower == ".js") return "application/javascript; charset=utf-8";
    if (ext_lower == ".css") return "text/css; charset=utf-8";
    if (ext_lower == ".svg") return "image/svg+xml";
    if (ext_lower == ".png") return "image/png";
    if (ext_lower == ".ico") return "image/x-icon";
    if (ext_lower == ".woff2") return "font/woff2";
    if (ext_lower == ".txt") return "text/plain; charset=utf-8";
    if (ext_lower == ".json") return "application/json; charset=utf-8";
    return "application/octet-stream";
}

inline bool read_regular_file_bounded(const std::filesystem::path& p, size_t max_bytes,
                                      std::string& out) {
    out.clear();
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) > max_bytes) {
        ::close(fd);
        return false;
    }
    out.reserve(static_cast<size_t>(st.st_size));
    char buf[16384];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            out.clear();
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        if (out.size() + static_cast<size_t>(n) > max_bytes) {
            out.clear();
            ::close(fd);
            return false;
        }
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return true;
}

inline void serve_static_asset_safe(const std::filesystem::path& web_root_in,
                                    const std::filesystem::path& rel,
                                    httplib::Response& res,
                                    const std::string& cors_origin = "") {
    add_security_headers(res, cors_origin);

    // Validate every path segment strictly (forbids dotfiles, "..", backslashes, control chars)
    size_t depth = 0;
    for (const auto& part : rel) {
        const std::string s = part.string();
        if (s.empty() || !is_safe_asset_name(s) || ++depth > 2) {
            res.status = 403;
            res.set_content("Forbidden", "text/plain; charset=utf-8");
            return;
        }
    }
    if (depth == 0) {
        res.status = 403;
        res.set_content("Forbidden", "text/plain; charset=utf-8");
        return;
    }

    const std::string ext = lower_ext(rel);
    if (!is_allowed_static_ext(ext)) {
        res.status = 403;
        res.set_content("Forbidden asset type", "text/plain; charset=utf-8");
        return;
    }

    if (web_root_in.empty()) {
        res.status = 404;
        res.set_content("Not found", "text/plain; charset=utf-8");
        return;
    }

    std::error_code ec;
    const std::filesystem::path canon_root = std::filesystem::weakly_canonical(web_root_in, ec);
    if (ec || canon_root.empty()) {
        res.status = 404;
        res.set_content("Not found", "text/plain; charset=utf-8");
        return;
    }

    // Refuse symlink intermediate subdirectories as well as symlink target files
    std::filesystem::path cur = canon_root;
    for (const auto& part : rel) {
        cur /= part;
        struct stat lst{};
        if (::lstat(cur.c_str(), &lst) != 0) {
            res.status = 404;
            res.set_content("Not found", "text/plain; charset=utf-8");
            return;
        }
        if (S_ISLNK(lst.st_mode)) {
            res.status = 403;
            res.set_content("Forbidden", "text/plain; charset=utf-8");
            return;
        }
    }

    const std::filesystem::path candidate = std::filesystem::weakly_canonical(cur, ec);
    if (ec || !is_path_within_root(canon_root, candidate)) {
        res.status = 403;
        res.set_content("Forbidden", "text/plain; charset=utf-8");
        return;
    }

    std::string bytes;
    if (!read_regular_file_bounded(candidate, kMaxStaticFileBytes, bytes)) {
        res.status = 404;
        res.set_content("Not found", "text/plain; charset=utf-8");
        return;
    }

    res.set_header("Cache-Control", ext == ".woff2" ? "public, max-age=86400" : "no-cache");
    res.status = 200;
    res.set_content(std::move(bytes), mime_type_for_ext(ext));
}

// ============================================================================
// DoS & Memory Bounds (SseLease, Bounded JSON Pruning, Log Sanitization)
// ============================================================================

struct SseLease {
    std::atomic<int>& counter;
    bool acquired = false;

    SseLease(std::atomic<int>& c, int max_clients) : counter(c) {
        int cur = counter.load(std::memory_order_relaxed);
        while (cur < max_clients) {
            if (counter.compare_exchange_weak(cur, cur + 1,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
                acquired = true;
                break;
            }
        }
    }
    ~SseLease() {
        if (acquired) counter.fetch_sub(1, std::memory_order_acq_rel);
    }
    SseLease(const SseLease&) = delete;
    SseLease& operator=(const SseLease&) = delete;
};

inline ojson prune_json_budget(const ojson& src, size_t& budget, bool& cut, int depth = 0) {
    constexpr int kMaxDepth = 16;
    if (depth > kMaxDepth || budget < 32) {
        cut = true;
        return ojson("[truncated]");
    }
    if (src.is_string()) {
        const std::string& s = src.get_ref<const std::string&>();
        const size_t cap = std::min<size_t>(budget, 8192);
        if (s.size() <= cap) {
            budget -= s.size();
            return src;
        }
        cut = true;
        size_t take = cap > 32 ? cap - 16 : 0;
        while (take > 0 && (static_cast<unsigned char>(s[take]) & 0xC0) == 0x80) --take;
        budget = budget > take ? budget - take : 0;
        return ojson(s.substr(0, take) + "...[truncated]");
    }
    if (src.is_array()) {
        ojson arr = ojson::array();
        size_t count = 0;
        for (const auto& el : src) {
            if (++count > 256 || budget < 48) {
                cut = true;
                arr.push_back("[...truncated]");
                break;
            }
            arr.push_back(prune_json_budget(el, budget, cut, depth + 1));
        }
        return arr;
    }
    if (src.is_object()) {
        ojson obj = ojson::object();
        size_t count = 0;
        for (auto it = src.begin(); it != src.end(); ++it) {
            if (++count > 128 || budget < 48) {
                cut = true;
                obj["_truncated"] = true;
                break;
            }
            const size_t klen = std::min<size_t>(it.key().size(), 128);
            budget = budget > klen ? budget - klen : 0;
            obj[it.key().substr(0, klen)] = prune_json_budget(it.value(), budget, cut, depth + 1);
        }
        return obj;
    }
    budget = budget > 8 ? budget - 8 : 0;
    return src;
}

inline constexpr int kMaxJsonNestingDepth = 64;

inline bool check_json_nesting_depth(std::string_view raw, int max_depth = kMaxJsonNestingDepth) noexcept {
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (char c : raw) {
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{' || c == '[') {
            if (++depth > max_depth) return false;
        } else if (c == '}' || c == ']') {
            if (depth > 0) --depth;
        }
    }
    return true;
}

inline ojson parse_json_safe(std::string_view raw, int max_depth = kMaxJsonNestingDepth) {
    if (!check_json_nesting_depth(raw, max_depth)) {
        throw std::invalid_argument("JSON nesting depth exceeds maximum allowed limit (" +
                                    std::to_string(max_depth) + ")");
    }
    return ojson::parse(raw);
}

inline std::pair<std::string, bool> bounded_json_dump(const ojson& j,
                                                      size_t max_bytes = kMaxMonitorDumpBytes,
                                                      int indent = 2) {
    size_t budget = max_bytes;
    bool cut = false;
    ojson pruned = prune_json_budget(j, budget, cut, 0);
    std::string dumped = pruned.dump(indent, ' ', false, nlohmann::json::error_handler_t::replace);
    if (dumped.size() > max_bytes) {
        size_t take = max_bytes;
        while (take > 0 && (static_cast<unsigned char>(dumped[take]) & 0xC0) == 0x80) --take;
        dumped.resize(take);
        cut = true;
    }
    return {std::move(dumped), cut};
}

inline std::string sanitize_log_msg(std::string_view msg, size_t max_bytes = kMaxLogMsgBytes) {
    std::string out;
    const size_t lim = std::min(msg.size(), max_bytes);
    out.reserve(lim);
    for (size_t i = 0; i < lim; ++i) {
        unsigned char c = static_cast<unsigned char>(msg[i]);
        if (c == '\n' || c == '\r' || c == '\t') {
            out.push_back(' ');
        } else if (c < 0x20 || c == 0x7F) {
            continue;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    if (msg.size() > max_bytes) {
        while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) {
            out.pop_back();
        }
        out.append("...[truncated]");
    }
    return out;
}

// ============================================================================
// Multimodal Image Bomb, Concurrent Memory Semaphore & SSRF Guards
// ============================================================================

inline bool validate_image_dimensions(int w, int h, std::string& err) {
    if (w <= 0 || h <= 0) {
        err = "Invalid image dimensions";
        return false;
    }
    if (w > kMaxRawImageDim || h > kMaxRawImageDim) {
        err = "Image dimension exceeds 16384 px safety limit";
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (pixels > kMaxRawImagePixels) {
        err = "Image pixel count exceeds 36 MP safety limit";
        return false;
    }
    return true;
}

class VisionPixelsInFlight {
public:
    static std::atomic<uint64_t>& global_counter() {
        static std::atomic<uint64_t> c{0};
        return c;
    }

    struct Lease {
        uint64_t held = 0;
        bool acquired = false;

        explicit Lease(uint64_t pixels, uint64_t cap = kMaxVisionPixelsInFlight) {
            auto& ctr = VisionPixelsInFlight::global_counter();
            uint64_t cur = ctr.load(std::memory_order_relaxed);
            while (cur + pixels <= cap) {
                if (ctr.compare_exchange_weak(cur, cur + pixels,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
                    held = pixels;
                    acquired = true;
                    break;
                }
            }
        }
        ~Lease() {
            if (acquired && held > 0) {
                VisionPixelsInFlight::global_counter().fetch_sub(held, std::memory_order_acq_rel);
            }
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
    };
};

inline bool is_disallowed_ipv4_host_order(uint32_t ip) noexcept {
    // 0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10, 127.0.0.0/8, 169.254.0.0/16,
    // 172.16.0.0/12, 192.0.0.0/24, 192.0.2.0/24, 192.168.0.0/16,
    // 198.18.0.0/15, 198.51.100.0/24, 203.0.113.0/24, 224.0.0.0/4 (multicast + reserved)
    if ((ip & 0xFF000000u) == 0x00000000u) return true;  // 0.0.0.0/8
    if ((ip & 0xFF000000u) == 0x0A000000u) return true;  // 10.0.0.0/8
    if ((ip & 0xFFC00000u) == 0x64400000u) return true;  // 100.64.0.0/10 (CGNAT / Tailscale)
    if ((ip & 0xFF000000u) == 0x7F000000u) return true;  // 127.0.0.0/8 (loopback)
    if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return true;  // 169.254.0.0/16 (link-local / metadata)
    if ((ip & 0xFFF00000u) == 0xAC100000u) return true;  // 172.16.0.0/12
    if ((ip & 0xFFFFFF00u) == 0xC0000000u) return true;  // 192.0.0.0/24
    if ((ip & 0xFFFFFF00u) == 0xC0000200u) return true;  // 192.0.2.0/24
    if ((ip & 0xFFFF0000u) == 0xC0A80000u) return true;  // 192.168.0.0/16
    if ((ip & 0xFFFE0000u) == 0xC6120000u) return true;  // 198.18.0.0/15
    if ((ip & 0xFFFFFF00u) == 0xC6336400u) return true;  // 198.51.100.0/24
    if ((ip & 0xFFFFFF00u) == 0xCB007100u) return true;  // 203.0.113.0/24
    if ((ip & 0xF0000000u) >= 0xE0000000u) return true;  // 224.0.0.0/4 + 240.0.0.0/4
    return false;
}

inline bool is_disallowed_sockaddr(const struct sockaddr* sa) noexcept {
    if (!sa) return true;
    if (sa->sa_family == AF_INET) {
        const auto* s4 = reinterpret_cast<const struct sockaddr_in*>(sa);
        return is_disallowed_ipv4_host_order(ntohl(s4->sin_addr.s_addr));
    }
    if (sa->sa_family == AF_INET6) {
        const auto* s6 = reinterpret_cast<const struct sockaddr_in6*>(sa);
        const uint8_t* b = s6->sin6_addr.s6_addr;
        // Unspecified :: or loopback ::1
        bool all_zero_15 = true;
        for (int i = 0; i < 15; ++i) {
            if (b[i] != 0) { all_zero_15 = false; break; }
        }
        if (all_zero_15 && (b[15] == 0 || b[15] == 1)) return true;
        // IPv4-mapped ::ffff:a.b.c.d, IPv4-compatible ::a.b.c.d, or IPv4-translated ::ffff:0:a.b.c.d
        bool zero_8 = true;
        for (int i = 0; i < 8; ++i) {
            if (b[i] != 0) { zero_8 = false; break; }
        }
        if (zero_8 &&
            ((b[8] == 0 && b[9] == 0 && ((b[10] == 0xff && b[11] == 0xff) || (b[10] == 0 && b[11] == 0))) ||
             (b[8] == 0xff && b[9] == 0xff && b[10] == 0 && b[11] == 0))) {
            uint32_t v4 = (static_cast<uint32_t>(b[12]) << 24) |
                          (static_cast<uint32_t>(b[13]) << 16) |
                          (static_cast<uint32_t>(b[14]) << 8) |
                          static_cast<uint32_t>(b[15]);
            return is_disallowed_ipv4_host_order(v4);
        }
        // NAT64 well-known prefix 64:ff9b::/96 and local-use 64:ff9b:1::/48
        if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b) {
            bool nat64_wk = true;
            for (int i = 4; i < 12; ++i) {
                if (b[i] != 0) { nat64_wk = false; break; }
            }
            if (nat64_wk || (b[4] == 0x00 && b[5] == 0x01)) return true;
        }
        // 6to4 2002::/16 (embeds arbitrary IPv4 address in bytes 2..5)
        if (b[0] == 0x20 && b[1] == 0x02) return true;
        // Teredo 2001:0000::/32
        if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x00 && b[3] == 0x00) return true;
        // Discard-Only 100::/64
        if (b[0] == 0x01 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00 &&
            b[4] == 0x00 && b[5] == 0x00 && b[6] == 0x00 && b[7] == 0x00) return true;
        // Benchmarking 2001:2::/48
        if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x00 && b[3] == 0x02 &&
            b[4] == 0x00 && b[5] == 0x00) return true;
        // Unique Local fc00::/7
        if ((b[0] & 0xfe) == 0xfc) return true;
        // Link-local fe80::/10 and deprecated site-local fec0::/10
        if (b[0] == 0xfe && (b[1] & 0xc0) == 0x80) return true;
        if (b[0] == 0xfe && (b[1] & 0xc0) == 0xc0) return true;
        // Multicast ff00::/8
        if (b[0] == 0xff) return true;
        // Documentation 2001:db8::/32
        if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0d && b[3] == 0xb8) return true;
        return false;
    }
    return true;
}

inline bool remote_image_urls_enabled() {
    if (const char* raw = std::getenv("PICO_ALLOW_REMOTE_IMAGE_URLS"); raw && *raw) {
        const std::string v = lower_ascii(trim_ascii(raw));
        return v == "1" || v == "true" || v == "yes" || v == "on";
    }
    return false;
}

inline bool resolve_public_unicast_host(const std::string& host, int port,
                                        std::string& pinned_ip, std::string& err) {
    pinned_ip.clear();
    err.clear();
    if (host.empty() || host.size() > 253) {
        err = "Invalid image URL host";
        return false;
    }
    for (unsigned char c : host) {
        if (c <= 0x20 || c >= 0x7F || c == '@' || c == '/' || c == '?' || c == '#') {
            err = "Invalid characters in image URL host";
            return false;
        }
    }
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_s = std::to_string(port);
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        err = "Cannot resolve image URL host";
        return false;
    }
    bool any_ok = false;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        if (is_disallowed_sockaddr(p->ai_addr)) {
            ::freeaddrinfo(res);
            err = "Remote image URL resolves to a disallowed private/loopback/link-local IP";
            return false;
        }
        if (!any_ok) {
            char ipbuf[INET6_ADDRSTRLEN]{};
            if (p->ai_family == AF_INET) {
                const auto* s4 = reinterpret_cast<const struct sockaddr_in*>(p->ai_addr);
                if (::inet_ntop(AF_INET, &s4->sin_addr, ipbuf, sizeof(ipbuf))) {
                    pinned_ip = ipbuf;
                    any_ok = true;
                }
            } else if (p->ai_family == AF_INET6) {
                const auto* s6 = reinterpret_cast<const struct sockaddr_in6*>(p->ai_addr);
                if (::inet_ntop(AF_INET6, &s6->sin6_addr, ipbuf, sizeof(ipbuf))) {
                    pinned_ip = std::string("[") + ipbuf + "]";
                    any_ok = true;
                }
            }
        }
    }
    ::freeaddrinfo(res);
    if (!any_ok || pinned_ip.empty()) {
        err = "No public unicast address found for image URL host";
        return false;
    }
    return true;
}

}  // namespace pico_sec
