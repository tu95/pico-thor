#include "engine.cuh"
#include "pp_pipeline.cuh"
#define PICO_PP_WIRE_CONFIG_ONLY
#include "pp_wire.hpp"
#include "http/http_server.hpp"
#include "http/pico_engine_runner.cuh"
#include "http/security.hpp"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile sig_atomic_t g_shutdown_requested = 0;
int g_shutdown_pipe_w = -1;

void async_safe_sig_handler(int) {
    g_shutdown_requested = 1;
    int fd = g_shutdown_pipe_w;
    if (fd >= 0) {
        const char b = 1;
        ssize_t r = ::write(fd, &b, 1);
        (void)r;
    }
}

bool validate_token_ids(const std::vector<int32_t>& ids) {
    for (int32_t tid : ids) {
        if (tid < 0 || tid >= pico::kVocab) return false;
    }
    return true;
}

void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --model DIR [options]\n"
        "  --model DIR            Raw HF Qwen4-35B-A3B-NVFP4 safetensors directory\n"
        "  --dflash2 DIR          Raw HF Qwen4-35B-A3B-Dflash2 directory (optional)\n"
        "  --subspace FILE        Optional LoRA-free rank-2 orthogonal subspace safetensors (abliteration_edit.safetensors)\n"
        "  --subspace-alpha F     Optional multiplier on subspace projection strength (default: 1.0)\n"
        "  --no-dflash            Disable DFlash2 speculative decoding\n"
        "  --no-vision            Skip loading model.visual.* ViT weights (pure text mode)\n"
        "  --dense-dtype bf16|fp8 Dense projection dtype in VRAM (default: bf16)\n"
        "  --kv-dtype fp8|bf16    QSA KV cache dtype (default: fp8)\n"
        "  --max-slots N          Max concurrent slots 1..8 (default: 4)\n"
        "  --max-context N        Max context per slot (default: 262144)\n"
        "  --kv-ram-cache-gb F    Optional L2 compact GPU-RAM prefix cache in GiB, 0=off (default: 0)\n"
        "  --kv-ram-min-tokens N  Min checkpoint tokens eligible for L2-RAM offload (default: 4096)\n"
        "  --test-kernels         Run sm_110a PTX kernel self-tests only\n"
        "  --test-prefix-cache    Verify 100%% bit-exact GPU prefix cache (Tip + Anchor + Cancel-Resume)\n"
        "  --test-parity          Verify 100%% greedy token parity DFlash2 ON vs OFF\n"
        "  --test-batch4          Verify 4-way concurrent batched parity & measure agg tok/s\n"
        "  --test-batch8          Verify 8-way concurrent batched parity & measure agg tok/s\n"
        "  --profile              Print per-component CUDA event timing breakdown (prefill/T=1/T=8/DFlash2)\n"
        "  --prompt-ids CSV       Comma-separated prompt token IDs for --bench / --test-parity\n"
        "  --prompt-file PATH     File containing comma-separated prompt token IDs (for 24K-150K prompts)\n"
        "  --bench                Run generation benchmark and print tok/s + AL\n"
        "  --max-tokens N         Generation length for --bench (default: 128)\n"
        "  --serve-sock PATH      Listen on Unix domain socket (legacy IPC)\n"
        "  --serve-http           Run built-in pure C++20 HTTP/SSE API server & Web UI (zero Python)\n"
        "  --host ADDR            HTTP bind host (default: 0.0.0.0)\n"
        "  --port N               HTTP bind port (default: 8000)\n"
        "  --alias NAME           Served model alias (default: qwen4-35b-a3b)\n"
        "  --web-dir DIR          Web UI assets directory (default: web)\n"
        "  --api-key KEY          Optional API key (Authorization: Bearer / x-api-key)\n"
        "  --api-key-file FILE    Optional chmod-600 API key file (250ms mtime hot-reload & WebUI live rotate)\n"
        "  --cors-origin ORIGIN   Optional CORS origin for WebUI/status routes (default: strict same-origin)\n"
        "\n"
        "Dual-Thor PP=2 Pipeline-Parallel Options (2.5GbE / 5GbE / 10GbE):\n"
        "  --pp-stage 0|1|2       0=Single-Thor (default), 1=Stage 1 Worker (L0..20+PLE), 2=Stage 2 Head (L21..39+ViT+DFlash2+HTTP)\n"
        "  --pp-peer HOST[:PORT]  Stage 2 target Stage 1 hostname or IPv4 (default port: --pp-port / 39655)\n"
        "  --pp-bind ADDR         Stage 1 TCP bind address (default: 0.0.0.0)\n"
        "  --pp-port N            Stage 1 TCP port (default: 39655)\n"
        "  --pp-allow-peer IP     Optional Stage 1 peer IPv4 whitelist (default: allow any)\n"
        "  --pp-token SECRET      Optional Stage 1/2 shared SHA-256 handshake token (or PICO_PP_TOKEN)\n"
        "  --pp-split N           Pipeline split layer 20..23 (default: 21, symmetric 5+5 QSA KV)\n"
        "  --pp-chunk N           Prefill chunk unit tokens 512..8192 (default: 3072)\n"
        "  --pp-depth N           Rolling prefill pipeline depth 2..12 (default: 8)\n"
        "  --pp-mixed-chunk N     Mixed prefill+decode chunk tokens 128..2048 (default: 1024)\n"
        "  --pp-wire-mode MODE    Wire codec: gpu (default, 0-bit lossless + MSG_ZEROCOPY), raw, or cpu\n",
        prog);
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    if (s.empty()) return out;
    out.reserve(s.size() / 6 + 16);
    const char* p = s.c_str();
    const char* end = p + s.size();
    while (p < end) {
        while (p < end && (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        if (p >= end) break;
        char* nxt = nullptr;
        long v = std::strtol(p, &nxt, 10);
        if (nxt == p) break;
        out.push_back((int32_t)v);
        p = nxt;
    }
    return out;
}

bool is_fd_disconnected(int fd) {
    if (fd < 0) return true;
    pollfd pfd{fd, POLLIN | POLLHUP | POLLERR, 0};
    int r = ::poll(&pfd, 1, 0);
    if (r < 0) return (errno != EINTR);
    if (r == 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char ch = 0;
        ssize_t n = ::recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

// Triple IPC protocol over Unix socket for server.py:
//   1) Legacy ASCII:  REQ  <req_id> <max_tokens> <temp> <top_p> <top_k> <seed> <stop_csv> <prompt_ids_csv>\n
//   2) Binary fast:   BREQ <req_id> <max_tokens> <temp> <top_p> <top_k> <seed> <pres_pen> <freq_pen> <rep_pen> <n_stop> <n_prompt>\n
//                     followed immediately by (n_stop + n_prompt) * 4 little-endian int32 bytes!
//   3) Multimodal:    VREQ <req_id> <max_tokens> <temp> <top_p> <top_k> <seed> <pres_pen> <freq_pen> <rep_pen> <n_stop> <n_prompt> <n_images>\n
//                     followed by (n_stop + n_prompt) * 4 int32 bytes, then n_images records of:
//                     [int32 token_offset, int32 grid_t, int32 grid_h, int32 grid_w, uint64 content_hash] (24 B)
//                     + (grid_t * grid_h * grid_w * 1536 * 2) bytes raw BF16 patches!
// Response lines:
//   TOK <req_id> <token_id>\n
//   END <req_id> <prompt_toks> <comp_toks> <verify_steps> <prefill_ms> <decode_ms> <finish_reason> <cached_toks>\n
// Health check: PING\n -> PONG\n
void set_nonblock(int fd) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

bool write_all_fd(int fd, const std::string& s) {
    const char* p = s.data();
    size_t rem = s.size();
    while (rem > 0) {
        ssize_t w = ::write(fd, p, rem);
        if (w > 0) {
            p += w;
            rem -= (size_t)w;
        } else if (w < 0 && (errno == EINTR)) {
            continue;
        } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 5000) <= 0) return false;
        } else {
            return false;
        }
    }
    return true;
}

struct QueuedReq {
    int fd = -1;
    std::string req_id;
    pico::SamplingParams sp;
    std::vector<int32_t> prompt_ids;
    std::vector<pico::VisionImageInput> images;
};

struct PendingClient {
    enum class State { HEADER, TOKENS, IMG_HDR, IMG_DATA };
    int fd = -1;
    std::string in_buf;
    State  state             = State::HEADER;
    size_t cursor            = 0;
    int    breq_n_stop       = 0;
    int    breq_n_prompt     = 0;
    int    breq_n_images     = 0;
    size_t total_img_bytes   = 0;
    size_t cur_img_need      = 0;
    size_t cur_img_got       = 0;
    pico::VisionImageInput cur_img;
    QueuedReq breq_pending;
};

struct RunningJob {
    int fd = -1;
    std::string req_id;
    int n_images = 0;
    bool client_dead = false;
    pico::Engine::ActiveSession sess;
};

int run_unix_daemon(pico::Engine& eng, const std::string& sock_path) {
    ::signal(SIGPIPE, SIG_IGN);
    if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un{}.sun_path)) {
        fprintf(stderr, "[pico-qwen4] invalid --serve-sock path length\n");
        return 1;
    }
    struct stat lst{};
    if (::lstat(sock_path.c_str(), &lst) == 0) {
        if (!S_ISSOCK(lst.st_mode)) {
            fprintf(stderr, "[pico-qwen4] refusing to unlink non-socket path: %s\n", sock_path.c_str());
            return 1;
        }
        ::unlink(sock_path.c_str());
    }
    int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    set_nonblock(sfd);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    mode_t old_umask = ::umask(0077);
    int bind_rc = ::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    ::umask(old_umask);
    if (bind_rc < 0) {
        perror("bind");
        ::close(sfd);
        return 1;
    }
    (void)::chmod(sock_path.c_str(), 0600);
    if (::listen(sfd, 64) < 0) {
        perror("listen");
        ::close(sfd);
        return 1;
    }
    fprintf(stderr, "[pico-qwen4] Continuous-batching IPC daemon listening on %s (max_slots=%d, vision=%s)\n",
            sock_path.c_str(), eng.config().max_slots,
            eng.weights().vision.loaded ? "on" : "off");

    std::vector<PendingClient> pending;
    std::deque<QueuedReq> queue;
    std::vector<std::unique_ptr<RunningJob>> running;
    char rbuf[65536];

    const int ctx_margin = (eng.config().enable_dflash && eng.weights().dflash2.loaded) ? pico::kDfBlock : 1;

    auto poll_sockets_and_cancels = [&](bool allow_block) {
        std::vector<pollfd> pfds;
        pfds.reserve(1 + pending.size());
        pfds.push_back(pollfd{sfd, POLLIN, 0});
        for (const auto& c : pending) pfds.push_back(pollfd{c.fd, POLLIN, 0});

        const int timeout_ms = (allow_block && running.empty() && queue.empty()) ? -1 : 0;
        int nready = ::poll(pfds.data(), pfds.size(), timeout_ms);
        if (nready > 0) {
            if (pfds[0].revents & POLLIN) {
                while (true) {
                    int cfd = ::accept(sfd, nullptr, nullptr);
                    if (cfd < 0) break;
                    set_nonblock(cfd);
                    PendingClient nc;
                    nc.fd = cfd;
                    pending.push_back(std::move(nc));
                }
            }
            for (size_t i = 0; i < pfds.size() - 1; ++i) {
                if (!(pfds[i + 1].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                PendingClient& c = pending[i];
                bool eof = false;
                while (true) {
                    ssize_t r = ::read(c.fd, rbuf, sizeof(rbuf));
                    if (r > 0) {
                        c.in_buf.append(rbuf, (size_t)r);
                    } else if (r == 0) {
                        eof = true;
                        break;
                    } else {
                        if (errno == EINTR) continue;
                        if (errno != EAGAIN && errno != EWOULDBLOCK) eof = true;
                        break;
                    }
                }
                if (c.state == PendingClient::State::HEADER) {
                    size_t nl = c.in_buf.find('\n');
                    if ((nl == std::string::npos && c.in_buf.size() > 65536) ||
                        (nl != std::string::npos && nl > 65536)) {
                        write_all_fd(c.fd, "ERR header_too_large\n");
                        ::close(c.fd);
                        c.fd = -1;
                    } else if (nl != std::string::npos) {
                        std::string line = c.in_buf.substr(0, nl);
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        if (line == "PING") {
                            write_all_fd(c.fd, "PONG\n");
                            ::close(c.fd);
                            c.fd = -1;
                        } else if (line.rfind("BREQ ", 0) == 0 || line.rfind("VREQ ", 0) == 0) {
                            const bool is_vreq = (line[0] == 'V');
                            std::istringstream iss(line.substr(5));
                            QueuedReq qr;
                            int n_stop = 0, n_prompt = 0, n_images = 0;
                            bool parsed = (bool)(iss >> qr.req_id >> qr.sp.max_tokens >> qr.sp.temperature
                                                     >> qr.sp.top_p >> qr.sp.top_k >> qr.sp.seed
                                                     >> qr.sp.presence_penalty >> qr.sp.frequency_penalty >> qr.sp.repetition_penalty
                                                     >> n_stop >> n_prompt);
                            if (parsed && is_vreq) parsed = (bool)(iss >> n_images);
                            if (!parsed || n_stop < 0 || n_stop > 1024 || n_prompt < 0
                                || n_prompt > eng.config().max_context + 4096
                                || n_images < 0 || n_images > pico::kMaxImagesPerReq) {
                                write_all_fd(c.fd, "ERR bad_request\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else if (n_images > 0 && !eng.weights().vision.loaded) {
                                write_all_fd(c.fd, "ERR vision_disabled\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else if (n_prompt == 0) {
                                write_all_fd(c.fd, "ERR empty_prompt\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else if (n_prompt + ctx_margin >= eng.config().max_context) {
                                char ebuf[160];
                                int n = std::snprintf(ebuf, sizeof(ebuf),
                                                      "ERR context_length_exceeded prompt=%d max_context=%d\n",
                                                      n_prompt, eng.config().max_context - ctx_margin);
                                write_all_fd(c.fd, std::string(ebuf, (size_t)n));
                                ::close(c.fd);
                                c.fd = -1;
                            } else {
                                c.state           = PendingClient::State::TOKENS;
                                c.cursor          = nl + 1;
                                c.breq_n_stop     = n_stop;
                                c.breq_n_prompt   = n_prompt;
                                c.breq_n_images   = n_images;
                                c.total_img_bytes = 0;
                                c.breq_pending    = std::move(qr);
                                size_t tok_bytes  = (size_t)(n_stop + n_prompt) * sizeof(int32_t);
                                if (c.in_buf.capacity() < c.cursor + tok_bytes) {
                                    c.in_buf.reserve(c.cursor + tok_bytes);
                                }
                            }
                        } else if (line.rfind("REQ ", 0) == 0) {
                            std::istringstream iss(line.substr(4));
                            QueuedReq qr;
                            std::string stop_csv, prompt_csv;
                            if (!(iss >> qr.req_id >> qr.sp.max_tokens >> qr.sp.temperature
                                      >> qr.sp.top_p >> qr.sp.top_k >> qr.sp.seed >> stop_csv >> prompt_csv)) {
                                write_all_fd(c.fd, "ERR bad_request\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else {
                                if (stop_csv != "-") qr.sp.stop_token_ids = parse_csv_ids(stop_csv);
                                qr.prompt_ids = parse_csv_ids(prompt_csv);
                                if (qr.prompt_ids.empty()) {
                                    write_all_fd(c.fd, "ERR empty_prompt\n");
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else if (!validate_token_ids(qr.prompt_ids) ||
                                           !validate_token_ids(qr.sp.stop_token_ids)) {
                                    write_all_fd(c.fd, "ERR invalid_token_id\n");
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else if ((int)qr.prompt_ids.size() + ctx_margin >= eng.config().max_context) {
                                    char ebuf[160];
                                    int n = std::snprintf(ebuf, sizeof(ebuf),
                                                          "ERR context_length_exceeded prompt=%zu max_context=%d\n",
                                                          qr.prompt_ids.size(), eng.config().max_context - ctx_margin);
                                    write_all_fd(c.fd, std::string(ebuf, (size_t)n));
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else {
                                    qr.fd = c.fd;
                                    c.fd = -1; // ownership transferred to queue
                                    queue.push_back(std::move(qr));
                                }
                            }
                        } else {
                            write_all_fd(c.fd, "ERR unknown_cmd\n");
                            ::close(c.fd);
                            c.fd = -1;
                        }
                    } else if (eof) {
                        ::close(c.fd);
                        c.fd = -1;
                    }
                }
                // Incremental streaming parser for BREQ / VREQ binary body
                constexpr size_t kMaxTotalVisionBytes = 512ull << 20;
                while (c.fd >= 0 && c.state != PendingClient::State::HEADER) {
                    if (c.state == PendingClient::State::TOKENS) {
                        const size_t need = (size_t)(c.breq_n_stop + c.breq_n_prompt) * sizeof(int32_t);
                        if (c.in_buf.size() - c.cursor < need) break;
                        const char* p = c.in_buf.data() + c.cursor;
                        c.breq_pending.sp.stop_token_ids.resize((size_t)c.breq_n_stop);
                        if (c.breq_n_stop > 0) {
                            std::memcpy(c.breq_pending.sp.stop_token_ids.data(), p,
                                        (size_t)c.breq_n_stop * sizeof(int32_t));
                            p += (size_t)c.breq_n_stop * sizeof(int32_t);
                        }
                        c.breq_pending.prompt_ids.resize((size_t)c.breq_n_prompt);
                        std::memcpy(c.breq_pending.prompt_ids.data(), p,
                                    (size_t)c.breq_n_prompt * sizeof(int32_t));
                        if (!validate_token_ids(c.breq_pending.prompt_ids) ||
                            !validate_token_ids(c.breq_pending.sp.stop_token_ids)) {
                            write_all_fd(c.fd, "ERR invalid_token_id\n");
                            ::close(c.fd);
                            c.fd = -1;
                            break;
                        }
                        c.cursor += need;
                        if (c.cursor == c.in_buf.size()) {
                            c.in_buf.clear();
                            c.cursor = 0;
                        }
                        if (c.breq_n_images == 0) {
                            c.breq_pending.fd = c.fd;
                            c.fd = -1; // ownership transferred to queue
                            queue.push_back(std::move(c.breq_pending));
                            break;
                        }
                        c.breq_pending.images.reserve((size_t)c.breq_n_images);
                        c.state = PendingClient::State::IMG_HDR;
                    } else if (c.state == PendingClient::State::IMG_HDR) {
                        constexpr size_t kImgHdrBytes = 4 * sizeof(int32_t) + sizeof(uint64_t); // 24 B
                        if (c.in_buf.size() - c.cursor < kImgHdrBytes) break;
                        const char* p = c.in_buf.data() + c.cursor;
                        pico::VisionImageInput img;
                        std::memcpy(&img.token_offset, p + 0,  sizeof(int32_t));
                        std::memcpy(&img.grid_t,       p + 4,  sizeof(int32_t));
                        std::memcpy(&img.grid_h,       p + 8,  sizeof(int32_t));
                        std::memcpy(&img.grid_w,       p + 12, sizeof(int32_t));
                        std::memcpy(&img.content_hash, p + 16, sizeof(uint64_t));
                        c.cursor += kImgHdrBytes;
                        const bool valid_grid =
                            (img.grid_t >= 1 && img.grid_t <= 64) &&
                            (img.grid_h >= pico::kVisSpatialMerge && img.grid_h <= 512 &&
                             (img.grid_h % pico::kVisSpatialMerge) == 0) &&
                            (img.grid_w >= pico::kVisSpatialMerge && img.grid_w <= 512 &&
                             (img.grid_w % pico::kVisSpatialMerge) == 0);
                        const int64_t n_patches = valid_grid ? ((int64_t)img.grid_t * img.grid_h * img.grid_w) : 0;
                        const int64_t n_merged  = valid_grid ? ((int64_t)img.grid_t * (img.grid_h / pico::kVisSpatialMerge) *
                                                                (img.grid_w / pico::kVisSpatialMerge)) : 0;
                        const size_t patch_bytes = valid_grid ? ((size_t)n_patches * pico::kVisPatchDim * sizeof(uint16_t)) : 0;
                        if (!valid_grid || n_patches > 65536 ||
                            img.token_offset < 0 || img.token_offset + n_merged > c.breq_n_prompt ||
                            c.total_img_bytes + patch_bytes > kMaxTotalVisionBytes) {
                            write_all_fd(c.fd, "ERR bad_image_payload\n");
                            ::close(c.fd);
                            c.fd = -1;
                            break;
                        }
                        img.patches_bf16.resize((size_t)n_patches * pico::kVisPatchDim);
                        c.cur_img         = std::move(img);
                        c.cur_img_need    = patch_bytes;
                        c.cur_img_got     = 0;
                        c.total_img_bytes += patch_bytes;
                        c.state           = PendingClient::State::IMG_DATA;
                    } else if (c.state == PendingClient::State::IMG_DATA) {
                        const size_t avail = c.in_buf.size() - c.cursor;
                        if (avail == 0) break;
                        const size_t take = std::min(avail, c.cur_img_need - c.cur_img_got);
                        std::memcpy(reinterpret_cast<char*>(c.cur_img.patches_bf16.data()) + c.cur_img_got,
                                    c.in_buf.data() + c.cursor, take);
                        c.cursor      += take;
                        c.cur_img_got += take;
                        if (c.cursor == c.in_buf.size()) {
                            c.in_buf.clear();
                            c.cursor = 0;
                        }
                        if (c.cur_img_got < c.cur_img_need) break;
                        c.breq_pending.images.push_back(std::move(c.cur_img));
                        if ((int)c.breq_pending.images.size() >= c.breq_n_images) {
                            c.breq_pending.fd = c.fd;
                            c.fd = -1; // ownership transferred to queue
                            queue.push_back(std::move(c.breq_pending));
                            break;
                        }
                        c.state = PendingClient::State::IMG_HDR;
                    }
                }
                if (c.fd >= 0 && eof) {
                    ::close(c.fd);
                    c.fd = -1;
                }
            }
            for (size_t i = 0; i < pending.size(); ) {
                if (pending[i].fd < 0) pending.erase(pending.begin() + (ptrdiff_t)i);
                else ++i;
            }
        }

        // Sweep disconnected queued clients immediately before admitting!
        for (size_t i = 0; i < queue.size(); ) {
            if (is_fd_disconnected(queue[i].fd)) {
                fprintf(stderr, "[pico-qwen4] req=%s cancelled_in_queue prompt=%zu\n",
                        queue[i].req_id.c_str(), queue[i].prompt_ids.size());
                ::close(queue[i].fd);
                queue.erase(queue.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }

        // Sweep disconnected running jobs IMMEDIATELY (kills zombie prefills & decodes within <0.4s!)
        for (size_t i = 0; i < running.size(); ) {
            RunningJob& j = *running[i];
            if (j.client_dead || is_fd_disconnected(j.fd)) {
                j.client_dead = true;
                int pf_done = j.sess.prefill_off;
                eng.cancel_session(j.sess);
                fprintf(stderr, "[pico-qwen4] req=%s slot=%d cancelled prompt=%d cached=%d prefill_done=%d comp=%d\n",
                        j.req_id.c_str(), j.sess.slot_id, j.sess.stats.prompt_tokens,
                        j.sess.stats.cached_tokens, pf_done, j.sess.stats.completion_tokens);
                ::close(j.fd);
                eng.free_slot(j.sess.slot_id);
                running.erase(running.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }
    };

    auto reap_done = [&]() {
        for (size_t i = 0; i < running.size(); ) {
            if (running[i]->sess.phase == pico::Engine::ActiveSession::Phase::DONE) {
                RunningJob& j = *running[i];
                if (!j.client_dead) {
                    char ebuf[256];
                    int n = std::snprintf(ebuf, sizeof(ebuf), "END %s %d %d %d %.2f %.2f %s %d\n",
                                          j.req_id.c_str(), j.sess.stats.prompt_tokens,
                                          j.sess.stats.completion_tokens, j.sess.stats.verify_steps,
                                          j.sess.stats.prefill_ms, j.sess.stats.decode_ms,
                                          j.sess.stats.finish_reason.c_str(),
                                          j.sess.stats.cached_tokens);
                    write_all_fd(j.fd, std::string(ebuf, (size_t)n));
                }
                if (j.n_images > 0) {
                    fprintf(stderr, "[pico-qwen4] req=%s slot=%d prompt=%d cached=%d imgs=%d comp=%d pf=%.1fms dec=%.1fms fin=%s\n",
                            j.req_id.c_str(), j.sess.slot_id, j.sess.stats.prompt_tokens,
                            j.sess.stats.cached_tokens, j.n_images, j.sess.stats.completion_tokens,
                            j.sess.stats.prefill_ms, j.sess.stats.decode_ms,
                            j.client_dead ? "client_closed" : j.sess.stats.finish_reason.c_str());
                } else {
                    fprintf(stderr, "[pico-qwen4] req=%s slot=%d prompt=%d cached=%d comp=%d pf=%.1fms dec=%.1fms fin=%s\n",
                            j.req_id.c_str(), j.sess.slot_id, j.sess.stats.prompt_tokens,
                            j.sess.stats.cached_tokens, j.sess.stats.completion_tokens,
                            j.sess.stats.prefill_ms, j.sess.stats.decode_ms,
                            j.client_dead ? "client_closed" : j.sess.stats.finish_reason.c_str());
                }
                ::close(j.fd);
                eng.free_slot(j.sess.slot_id);
                running.erase(running.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }
    };

    while (true) {
        // 1) Poll sockets, accept requests, answer PING immediately, & abort any disconnected clients!
        poll_sockets_and_cancels(/*allow_block=*/true);

        // 2) Admit queued requests up to max_slots using prefix-aware slot selection!
        while (!queue.empty() && (int)running.size() < eng.config().max_slots) {
            QueuedReq qr = std::move(queue.front());
            queue.pop_front();
            int sid = eng.alloc_slot_for_prompt(qr.prompt_ids, qr.images.empty() ? nullptr : &qr.images);
            if (sid < 0) {
                queue.push_front(std::move(qr));
                break;
            }

            auto job = std::make_unique<RunningJob>();
            job->fd = qr.fd;
            job->req_id = std::move(qr.req_id);
            job->n_images = (int)qr.images.size();
            job->sess.prompt_ids = std::move(qr.prompt_ids);
            job->sess.images = std::move(qr.images);
            job->sess.params = std::move(qr.sp);
            RunningJob* raw_job = job.get();
            job->sess.on_token = [raw_job](int32_t tok) -> bool {
                char buf[128];
                int n = std::snprintf(buf, sizeof(buf), "TOK %s %d\n", raw_job->req_id.c_str(), tok);
                if (!write_all_fd(raw_job->fd, std::string(buf, (size_t)n))) {
                    raw_job->client_dead = true;
                    return false;
                }
                return true;
            };
            eng.start_session(job->sess, sid, /*allow_prefix_cache=*/true);
            running.push_back(std::move(job));
        }

        if (running.empty()) continue;

        // 3) Unified Variable-Length Packed Prefill + Decode (Pillar 2)
        std::vector<pico::Engine::ActiveSession*> prefills, decs;
        prefills.reserve(running.size());
        decs.reserve(running.size());
        for (auto& j : running) {
            if (j->sess.phase == pico::Engine::ActiveSession::Phase::PREFILL)     prefills.push_back(&j->sess);
            else if (j->sess.phase == pico::Engine::ActiveSession::Phase::DECODE) decs.push_back(&j->sess);
        }
        const bool had_decs = !decs.empty();
        const int pf_toks = eng.step_mixed_batch(prefills, decs);
        reap_done();

        // 4) Optional extra pure-decode smoothing ticks after large mixed prefill chunks (>= 1536 tok)
        static const int mixed_extra_dec = []() {
            const char* e = std::getenv("PICO_MIXED_EXTRA_DEC");
            return (e && e[0]) ? std::max(0, std::atoi(e)) : 1;
        }();
        static const int conc_dec_override = []() {
            const char* e = std::getenv("PICO_CONC_DEC_STEPS");
            return (e && e[0]) ? std::max(0, std::atoi(e)) : -1;
        }();
        const int extra_dec_steps = (pf_toks < 1536 || !had_decs) ? 0
            : (conc_dec_override >= 0 ? conc_dec_override : mixed_extra_dec);
        for (int ds = 0; ds < extra_dec_steps; ++ds) {
            poll_sockets_and_cancels(/*allow_block=*/false);
            std::vector<pico::Engine::ActiveSession*> dlist;
            dlist.reserve(running.size());
            for (auto& j : running) {
                if (j->sess.phase == pico::Engine::ActiveSession::Phase::DECODE) {
                    dlist.push_back(&j->sess);
                }
            }
            if (dlist.empty()) break;
            eng.step_decode_batch(dlist);
            reap_done();
        }
    }
    ::close(sfd);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef __GLIBC__
    // Prevent 111-arena glibc RSS/swap bloat on multi-core Thor when launched without wrapper env.
    if (!std::getenv("MALLOC_ARENA_MAX")) {
        ::mallopt(M_ARENA_MAX, 2);
    }
    if (!std::getenv("MALLOC_MMAP_THRESHOLD_")) {
        ::mallopt(M_MMAP_THRESHOLD, 131072);
    }
    if (!std::getenv("MALLOC_TRIM_THRESHOLD_")) {
        ::mallopt(M_TRIM_THRESHOLD, 131072);
    }
#endif
    pico::EngineConfig cfg;
    bool test_kernels = false;
    bool test_prefix  = false;
    bool test_parity  = false;
    bool test_batch4  = false;
    bool test_batch8  = false;
    bool test_mixed   = false;
    bool do_bench     = false;
    bool do_profile   = false;
    int max_tokens    = 128;
    std::string prompt_csv;
    std::string prompt_file;
    std::string serve_sock;
    bool serve_http   = false;
    std::string http_host = "0.0.0.0";
    int http_port     = 8000;
    std::string http_alias = "qwen4-35b-a3b";
    std::string http_web_dir = "web";
    std::string http_api_key;
    std::string http_api_key_file;
    std::string http_cors_origin;
    bool explicit_dense = false;
    bool explicit_kv    = false;
    bool explicit_slots = false;
    auto& pcfg = pico::pp_wire::mutable_pp_config();

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing arg for %s\n", f); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model")            cfg.target_dir = need("--model");
        else if (a == "--dflash2")     cfg.dflash2_dir = need("--dflash2");
        else if (a == "--subspace" || a == "--ablate-subspace") cfg.subspace_path = need("--subspace");
        else if (a == "--subspace-alpha" || a == "--ablate-alpha") cfg.subspace_alpha = std::stof(need("--subspace-alpha"));
        else if (a == "--no-dflash")   cfg.enable_dflash = false;
        else if (a == "--no-vision")   cfg.enable_vision = false;
        else if (a == "--dense-dtype") {
            std::string v = need("--dense-dtype");
            cfg.dense_dtype = (v == "fp8") ? pico::DenseDType::FP8 : pico::DenseDType::BF16;
            explicit_dense = true;
        } else if (a == "--kv-dtype") {
            std::string v = need("--kv-dtype");
            cfg.kv_dtype = (v == "bf16") ? pico::KvDType::BF16 : pico::KvDType::FP8;
            explicit_kv = true;
        }
        else if (a == "--max-slots")    { cfg.max_slots = std::stoi(need("--max-slots")); explicit_slots = true; }
        else if (a == "--max-context")  cfg.max_context = std::stoi(need("--max-context"));
        else if (a == "--kv-ram-cache-gb")   cfg.kv_ram_cache_gb = std::stod(need("--kv-ram-cache-gb"));
        else if (a == "--kv-ram-min-tokens") cfg.kv_ram_min_tokens = std::stoi(need("--kv-ram-min-tokens"));
        else if (a == "--test-kernels") test_kernels = true;
        else if (a == "--test-prefix-cache") test_prefix = true;
        else if (a == "--test-parity")  test_parity = true;
        else if (a == "--test-batch4")  test_batch4 = true;
        else if (a == "--test-batch8")  test_batch8 = true;
        else if (a == "--test-mixed-agent") test_mixed = true;
        else if (a == "--profile")      do_profile = true;
        else if (a == "--bench")        do_bench = true;
        else if (a == "--max-tokens")   max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--prompt-ids")   prompt_csv = need("--prompt-ids");
        else if (a == "--prompt-file")  prompt_file = need("--prompt-file");
        else if (a == "--serve-sock")   serve_sock = need("--serve-sock");
        else if (a == "--serve-http")   serve_http = true;
        else if (a == "--host")         http_host = need("--host");
        else if (a == "--port")         http_port = std::stoi(need("--port"));
        else if (a == "--alias")        http_alias = need("--alias");
        else if (a == "--web-dir")      http_web_dir = need("--web-dir");
        else if (a == "--api-key")      http_api_key = need("--api-key");
        else if (a == "--api-key-file") http_api_key_file = need("--api-key-file");
        else if (a == "--cors-origin")  http_cors_origin = need("--cors-origin");
        else if (a == "--pp-stage") {
            int s = std::stoi(need("--pp-stage"));
            if (s < 0 || s > 2) { fprintf(stderr, "[pico-qwen4] --pp-stage must be 0, 1, or 2\n"); return 1; }
            pcfg.stage = s;
        }
        else if (a == "--pp-peer") {
            pico::pp_wire::parse_host_port(need("--pp-peer"), pcfg.port, pcfg.peer_host, pcfg.peer_port);
        }
        else if (a == "--pp-bind")       pcfg.bind_host = need("--pp-bind");
        else if (a == "--pp-port") {
            int p = std::stoi(need("--pp-port"));
            if (p <= 0 || p > 65535) { fprintf(stderr, "[pico-qwen4] invalid --pp-port %d\n", p); return 1; }
            bool keep_custom_peer_port = (!pcfg.peer_host.empty() && pcfg.peer_port != pcfg.port);
            pcfg.port = p;
            if (!keep_custom_peer_port) pcfg.peer_port = p;
        }
        else if (a == "--pp-allow-peer") pcfg.allow_peer = need("--pp-allow-peer");
        else if (a == "--pp-token")      pcfg.auth_token = need("--pp-token");
        else if (a == "--pp-split") {
            int sp = std::stoi(need("--pp-split"));
            if (sp < 20 || sp > 23) { fprintf(stderr, "[pico-qwen4] --pp-split must be in 20..23\n"); return 1; }
            pcfg.split_layer = sp;
        }
        else if (a == "--pp-chunk") {
            pcfg.chunk_unit = std::clamp(std::stoi(need("--pp-chunk")), 512, 8192);
        }
        else if (a == "--pp-depth") {
            pcfg.rolling_depth = std::clamp(std::stoi(need("--pp-depth")), 2, 12);
        }
        else if (a == "--pp-mixed-chunk") {
            pcfg.mixed_chunk = std::clamp(std::stoi(need("--pp-mixed-chunk")), 128, 2048);
        }
        else if (a == "--pp-wire-mode") {
            std::string wm = need("--pp-wire-mode");
            pcfg.wire_mode = pico::pp_wire::parse_wire_mode_str(wm.c_str());
        }
        else { print_usage(argv[0]); return 1; }
    }

    if (pcfg.stage > 0) {
        ::setenv("PICO_PP_STAGE", std::to_string(pcfg.stage).c_str(), 1);
        ::setenv("PICO_PP_SPLIT", std::to_string(pcfg.split_layer).c_str(), 1);
        if (!explicit_dense) cfg.dense_dtype = pico::DenseDType::FP8;
        if (!explicit_kv)    cfg.kv_dtype = pico::KvDType::FP8;
        if (!explicit_slots) cfg.max_slots = 8;
        if (pcfg.stage == 1) {
            cfg.enable_dflash = false;
            cfg.enable_vision = false;
        } else if (pcfg.stage == 2 && !test_kernels) {
            if (pcfg.peer_host.empty()) {
                fprintf(stderr, "[pico-qwen4] ERROR: --pp-stage 2 requires --pp-peer <STAGE1_HOST[:PORT]> (or PICO_PP_PEER)\n");
                return 1;
            }
            if (!cfg.enable_dflash || cfg.dflash2_dir.empty()) {
                fprintf(stderr, "[pico-qwen4] ERROR: --pp-stage 2 requires --dflash2 <DIR> drafter weights\n");
                return 1;
            }
        }
    }

    if (test_kernels && cfg.target_dir.empty()) {
        pico::Engine dummy;
        return dummy.run_kernel_selftests() ? 0 : 1;
    }

    if (cfg.target_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    pico::Engine eng;
    if (test_kernels && !eng.run_kernel_selftests()) return 1;

    std::string err;
    if (!eng.init(cfg, err)) {
        fprintf(stderr, "[pico-qwen4] init failed: %s\n", err.c_str());
        return 1;
    }

    if (pcfg.stage == 1) {
        signal(SIGPIPE, SIG_IGN);
        pico::PdBench::serve_stage1(eng);
        return 0;
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file);
        if (!ifs) { fprintf(stderr, "cannot open --prompt-file %s\n", prompt_file.c_str()); return 1; }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt_csv = oss.str();
    }

    if (do_profile) {
        eng.run_profile(2048);
        return 0;
    }

    if (test_prefix) {
        return eng.run_prefix_cache_selftest() ? 0 : 2;
    }

    if (test_mixed) {
        return eng.run_mixed_agent_selftest() ? 0 : 2;
    }

    if (test_parity) {
        // Real Qwen4 ChatML prompt ("What is 17 * 23? Answer briefly.")
        std::vector<int32_t> pids = prompt_csv.empty()
            ? std::vector<int32_t>{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
                                   248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
                                   248045, 74455, 198, 248068, 198, 198, 248069, 198, 198}
            : parse_csv_ids(prompt_csv);
        pico::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;

        std::vector<int32_t> toks_on, toks_off;
        eng.set_dflash_enabled(false);
        auto st_off = eng.generate_one(0, pids, sp, [&](int32_t t) { toks_off.push_back(t); return true; });
        fprintf(stderr, "[parity] DFlash2 OFF: %d toks in %.1f ms (%.1f tok/s)\n",
                st_off.completion_tokens, st_off.decode_ms,
                std::max(0, st_off.completion_tokens - 1) / std::max(st_off.decode_ms / 1000.0, 1e-6));

        eng.set_dflash_enabled(true);
        auto st_on = eng.generate_one(0, pids, sp, [&](int32_t t) { toks_on.push_back(t); return true; });
        fprintf(stderr, "[parity] DFlash2 ON : %d toks in %.1f ms (%.1f tok/s, AL=%.2f)\n",
                st_on.completion_tokens, st_on.decode_ms,
                std::max(0, st_on.completion_tokens - 1) / std::max(st_on.decode_ms / 1000.0, 1e-6),
                (double)st_on.completion_tokens / std::max(st_on.verify_steps, 1));

        int n_match = 0;
        size_t n_cmp = std::min(toks_on.size(), toks_off.size());
        for (size_t i = 0; i < n_cmp; ++i) {
            if (toks_on[i] == toks_off[i]) ++n_match;
            else {
                fprintf(stderr, "  MISMATCH at pos %zu: off=%d vs on=%d\n", i, toks_off[i], toks_on[i]);
                break;
            }
        }
        bool pass = (toks_on == toks_off);
        fprintf(stderr, "[parity] %s (%d/%zu exact greedy tokens matched)\n",
                pass ? "PASS 100% BIT-EXACT" : "FAIL", n_match, toks_off.size());
        return pass ? 0 : 2;
    }

    if (test_batch4 || test_batch8) {
        const int NB = test_batch8 ? 8 : 4;
        const char* tag = test_batch8 ? "batch8" : "batch4";
        if (std::getenv("PICO_BATCH_BLK") == nullptr) {
            ::setenv("PICO_BATCH_BLK", eng.config().enable_dflash ? "8" : "1", 0);
            fprintf(stderr, "[%s] PICO_BATCH_BLK unset -> defaulting to blk=%s (override via PICO_BATCH_BLK=auto|1|4|6|8)\n",
                    tag, std::getenv("PICO_BATCH_BLK"));
        }
        if (std::getenv("PICO_DDTREE") == nullptr && eng.config().enable_dflash) {
            ::setenv("PICO_DDTREE", "8", 0);
        }
        // --test-batch4/8 compares greedy decode parity bit-for-bit against solo T=37..40 generate_one():
        // keep solo prefill (PICO_MIXED_BATCH=0) so prefill stays on the same T<=64 kernel path as ref
        // (varlen packed prefill+decode parity is verified separately by --test-mixed-agent).
        if (std::getenv("PICO_MIXED_BATCH") == nullptr) {
            ::setenv("PICO_MIXED_BATCH", "0", 0);
        }
        // Up to 8 DISTINCT prompts to verify 100% cross-slot isolation & measure real batched throughput!
        std::vector<std::vector<int32_t>> all_prompts = {
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 7985, 264, 10815, 315, 264, 4888, 297, 13027, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 7985, 264, 10815, 315, 264, 4888, 297, 6235, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 14924, 1265, 264, 4888, 297, 2997, 264, 5960, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 3710, 369, 220, 18, 20, 348, 220, 19, 17, 30, 21134, 25899, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 7985, 264, 10815, 315, 264, 5960, 297, 13027, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 3710, 369, 220, 24, 16, 348, 220, 16, 21, 30, 21134, 25899, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 14924, 1265, 264, 5960, 297, 2997, 264, 4888, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
        };
        pico::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;

        // 1) Reference solo outputs
        std::vector<std::vector<int32_t>> ref_toks(NB);
        for (int i = 0; i < NB; ++i) {
            eng.generate_one(0, all_prompts[i], sp, [&](int32_t t) { ref_toks[i].push_back(t); return true; });
        }

        // 2) True NB-way batched concurrent run!
        std::vector<pico::Engine::BatchReq> breqs(NB);
        std::vector<std::vector<int32_t>> got_toks(NB);
        for (int i = 0; i < NB; ++i) {
            breqs[i].prompt_ids = all_prompts[i];
            breqs[i].params = sp;
            breqs[i].on_token = [&, i](int32_t t) { got_toks[i].push_back(t); return true; };
        }
        auto t0 = std::chrono::steady_clock::now();
        eng.run_concurrent_batch(breqs);
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        int tot_toks = 0;
        bool all_exact = true;
        for (int i = 0; i < NB; ++i) {
            tot_toks += breqs[i].stats.completion_tokens;
            bool ok = (got_toks[i] == ref_toks[i]);
            if (!ok) {
                all_exact = false;
                size_t mm = 0;
                while (mm < got_toks[i].size() && mm < ref_toks[i].size() && got_toks[i][mm] == ref_toks[i][mm]) ++mm;
                fprintf(stderr, "  [%s] slot %d DIFF at pos %zu (ref=%zu got=%zu)\n",
                        tag, i, mm, ref_toks[i].size(), got_toks[i].size());
            } else {
                fprintf(stderr, "  [%s] slot %d EXACT (%zu/%zu toks, AL=%.2f)\n",
                        tag, i, got_toks[i].size(), ref_toks[i].size(),
                        (double)breqs[i].stats.completion_tokens / std::max(breqs[i].stats.verify_steps, 1));
            }
        }
        fprintf(stderr, "[%s] %s (%d/%d) | wall=%.2fs tot_toks=%d agg=%.1f tok/s\n",
                tag, all_exact ? "PASS 100% BIT-EXACT" : "FAIL", NB, NB, wall_s, tot_toks, tot_toks / std::max(wall_s, 1e-6));
        return all_exact ? 0 : 2;
    }

    if (do_bench) {
        std::vector<int32_t> pids = prompt_csv.empty()
            ? std::vector<int32_t>{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
                                   248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
                                   248045, 74455, 198, 248068, 198, 198, 248069, 198, 198}
            : parse_csv_ids(prompt_csv);
        pico::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;
        int runs = (std::getenv("PICO_BENCH_RUNS") != nullptr) ? std::max(1, std::atoi(std::getenv("PICO_BENCH_RUNS"))) : 1;
        for (int r = 0; r < runs; ++r) {
            std::vector<int32_t> out_ids;
            pico::GenerateStats st;
            if (pcfg.stage == 2) {
                eng.clear_all_prefix_caches();
                int sid = eng.alloc_slot_for_prompt(pids, nullptr);
                pico::Engine::ActiveSession sess;
                sess.prompt_ids = pids;
                sess.params = sp;
                sess.on_token = [&](int32_t t) { out_ids.push_back(t); return true; };
                pico::PdBench::init_session(eng, sess, sid);
                while (sess.phase != pico::Engine::ActiveSession::Phase::DONE) {
                    std::vector<pico::Engine::ActiveSession*> p_vec, d_vec;
                    if (sess.phase == pico::Engine::ActiveSession::Phase::PREFILL) p_vec.push_back(&sess);
                    else if (sess.phase == pico::Engine::ActiveSession::Phase::DECODE) d_vec.push_back(&sess);
                    pico::PdBench::pump(eng, p_vec, d_vec, []() {}, []() { return false; });
                }
                st = sess.stats;
                eng.free_slot(sid);
            } else {
                st = eng.generate_one(0, pids, sp, [&](int32_t t) { out_ids.push_back(t); return true; });
            }
            double pf_tps  = st.prompt_tokens / std::max(st.prefill_ms / 1000.0, 1e-6);
            double dec_tps = std::max(0, st.completion_tokens - 1) / std::max(st.decode_ms / 1000.0, 1e-6);
            double al      = (double)st.completion_tokens / std::max(st.verify_steps, 1);
            printf("BENCH[run=%d] prompt=%d comp=%d steps=%d AL=%.3f prefill_ms=%.1f (%.1f tok/s) decode_ms=%.1f (%.1f tok/s) finish=%s\n",
                   r, st.prompt_tokens, st.completion_tokens, st.verify_steps, al,
                   st.prefill_ms, pf_tps, st.decode_ms, dec_tps, st.finish_reason.c_str());
            if (r + 1 == runs) {
                printf("TOKENS:");
                for (size_t i = 0; i < out_ids.size(); ++i) printf("%s%d", i ? "," : " ", out_ids[i]);
                printf("\n");
            }
        }
        return 0;
    }

    if (serve_http) {
        signal(SIGPIPE, SIG_IGN);

        int sig_pipe[2] = {-1, -1};
        if (::pipe(sig_pipe) == 0) {
            for (int i = 0; i < 2; ++i) {
                int fl = ::fcntl(sig_pipe[i], F_GETFL, 0);
                if (fl >= 0) ::fcntl(sig_pipe[i], F_SETFL, fl | O_NONBLOCK);
                int fdfl = ::fcntl(sig_pipe[i], F_GETFD, 0);
                if (fdfl >= 0) ::fcntl(sig_pipe[i], F_SETFD, fdfl | FD_CLOEXEC);
            }
        }
        g_shutdown_requested = 0;
        g_shutdown_pipe_w = sig_pipe[1];

        struct sigaction sa{};
        sa.sa_handler = async_safe_sig_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        ::sigaction(SIGINT, &sa, nullptr);
        ::sigaction(SIGTERM, &sa, nullptr);

        pico_http::PicoEngineRunner runner(eng, http_alias);
        runner.start();

        pico_http::HttpServerConfig hcfg;
        hcfg.host = http_host;
        hcfg.port = http_port;
        hcfg.model_dir = cfg.target_dir;
        hcfg.alias = http_alias;
        hcfg.web_dir = http_web_dir;
        hcfg.api_key = http_api_key;
        hcfg.api_key_file = http_api_key_file;
        hcfg.cors_allow_origin = http_cors_origin;
        if (hcfg.api_key_file.empty()) {
            if (const char* env_kf = std::getenv("PICO_API_KEY_FILE"); env_kf && *env_kf) {
                hcfg.api_key_file = env_kf;
            }
        }
        if (hcfg.cors_allow_origin.empty()) {
            if (const char* env_co = std::getenv("PICO_CORS_ORIGIN"); env_co && *env_co) {
                hcfg.cors_allow_origin = env_co;
            }
        }
        if (!hcfg.api_key_file.empty()) {
            std::string loaded_key, key_err;
            if (!pico_sec::load_key_file(hcfg.api_key_file, loaded_key, key_err, true)) {
                fprintf(stderr, "[pico-qwen4-http] FATAL: invalid --api-key-file: %s\n", key_err.c_str());
                g_shutdown_pipe_w = -1;
                if (sig_pipe[0] >= 0) ::close(sig_pipe[0]);
                if (sig_pipe[1] >= 0) ::close(sig_pipe[1]);
                runner.stop();
                return 1;
            }
            hcfg.api_key = std::move(loaded_key);
        } else if (hcfg.api_key.empty()) {
            const char* env_key = std::getenv("PICO_API_KEY");
            if (env_key && *env_key) hcfg.api_key = env_key;
        }
        hcfg.max_slots = cfg.max_slots;
        hcfg.max_context = cfg.max_context;

        int rc = 0;
        try {
            pico_http::PicoHttpServer srv(runner, std::move(hcfg));
            std::atomic<bool> watcher_exit{false};
            std::thread sig_watcher([&]() {
                while (!watcher_exit.load(std::memory_order_acquire)) {
                    if (g_shutdown_requested) break;
                    if (sig_pipe[0] >= 0) {
                        pollfd pfd{sig_pipe[0], POLLIN, 0};
                        ::poll(&pfd, 1, 200);
                        char drain[32];
                        while (::read(sig_pipe[0], drain, sizeof(drain)) > 0) {}
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                }
                if (g_shutdown_requested) {
                    // Stop accepting new HTTP connections and wake SSE/non-SSE handlers by cancelling
                    // all active & queued GenStreams cleanly outside signal context.
                    srv.stop();
                    runner.stop();
                }
            });

            rc = srv.run();
            watcher_exit.store(true, std::memory_order_release);
            if (sig_pipe[1] >= 0) {
                const char wake = 1;
                ssize_t r = ::write(sig_pipe[1], &wake, 1);
                (void)r;
            }
            if (sig_watcher.joinable()) sig_watcher.join();
        } catch (const std::exception& e) {
            fprintf(stderr, "[pico-qwen4-http] FATAL: %s\n", e.what());
            rc = 1;
        }
        g_shutdown_pipe_w = -1;
        if (sig_pipe[0] >= 0) ::close(sig_pipe[0]);
        if (sig_pipe[1] >= 0) ::close(sig_pipe[1]);
        runner.stop();
        return rc;
    }

    if (!serve_sock.empty()) {
        return run_unix_daemon(eng, serve_sock);
    }

    return 0;
}
