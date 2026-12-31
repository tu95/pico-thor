#pragma once

#include "common.cuh"
#include "vision.cuh"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace muse {

// ============================================================================
// Zero-Loss Bit-Exact L3 NVMe BF16 KV Prefix Cache for Muse-Glimmer-1.5
// Stores exact Full-Attn BF16 KV [13, len, 2, 128] + SWA ring [39, 4096, 2, 128]
// + DFlash-2 ring [5, 2048, 8, 128] on NVMe (e.g. 14 GiB = 4 extra 262K slots,
// giving 4 GPU + 4 NVMe = 8x262K total zero-loss BF16 KV cache capacity!).
// ============================================================================
class MuseDiskKvCache {
public:
    static constexpr uint32_t kMagic      = 0x4D554B56u; // "MUKV"
    static constexpr uint32_t kVersion    = 1u;
    static constexpr size_t   kIoBufBytes = 16ull << 20; // Reusable 16 MiB chunked IO buffer

    struct FileHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t seq_len;
        uint32_t flags;        // bit 0: has_dflash
        uint64_t vision_hash;
        float    ablate_alpha;
        uint32_t reserved;
        uint64_t payload_bytes;
    };

    struct Entry {
        uint64_t id             = 0;
        std::string path;
        std::vector<int32_t> cached_ids;
        uint64_t vision_hash    = 0;
        float    ablate_alpha   = 0.0f;
        bool     has_dflash     = false;
        size_t   file_bytes     = 0;
        uint64_t last_used_tick = 0;
    };

    bool init(const std::string& dir, size_t max_bytes, int min_tokens = 1024) {
        enabled_ = false;
        entries_.clear();
        total_bytes_ = 0;
        if (dir.empty() || max_bytes < (512ull << 20)) return true;
        dir_        = dir;
        max_bytes_  = max_bytes;
        min_tokens_ = std::max(256, min_tokens);
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            fprintf(stderr, "[MuseL3] Failed to create %s: %s (L3 disabled)\n", dir_.c_str(), ec.message().c_str());
            return false;
        }
        // Clean previous run's cache files so disk budget stays strictly bounded
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            if (de.is_regular_file()) {
                auto fn = de.path().filename().string();
                if (fn.rfind("muse_kv_", 0) == 0) {
                    std::filesystem::remove(de.path(), ec);
                }
            }
        }
        enabled_ = true;
        fprintf(stderr, "[MuseL3] Enabled zero-loss BF16 NVMe KV cache: dir=%s budget=%.2f GiB min_tokens=%d\n",
                dir_.c_str(), (double)max_bytes_ / (1024.0 * 1024.0 * 1024.0), min_tokens_);
        return true;
    }

    ~MuseDiskKvCache() {
        std::error_code ec;
        for (const auto& e : entries_) {
            if (!e.path.empty()) std::filesystem::remove(e.path, ec);
        }
    }

    bool   enabled()      const { return enabled_; }
    size_t budget_bytes() const { return max_bytes_; }
    size_t used_bytes()   const { return total_bytes_; }
    int    num_entries()  const { return (int)entries_.size(); }

    void clear() {
        std::error_code ec;
        for (const auto& e : entries_) {
            if (!e.path.empty()) std::filesystem::remove(e.path, ec);
        }
        entries_.clear();
        total_bytes_ = 0;
    }

    // Check if an exact duplicate sequence is already cached on disk
    bool has_exact(const std::vector<int32_t>& ids, uint64_t vis_hash, float abl_alpha, bool has_df) const {
        for (const auto& e : entries_) {
            if (e.cached_ids.size() == ids.size() && e.vision_hash == vis_hash &&
                std::fabs(e.ablate_alpha - abl_alpha) < 1e-6f && (!has_df || e.has_dflash) &&
                e.cached_ids == ids) {
                return true;
            }
        }
        return false;
    }

    // Save a GPU slot's exact BF16 KV state to NVMe
    bool save_slot(const std::vector<int32_t>& cached_ids,
                   uint64_t vision_hash, float ablate_alpha, bool has_dflash,
                   int max_ctx,
                   const __nv_bfloat16* d_full_k, const __nv_bfloat16* d_full_v,
                   const __nv_bfloat16* d_swa_k,  const __nv_bfloat16* d_swa_v,
                   const __nv_bfloat16* d_df_k,   const __nv_bfloat16* d_df_v,
                   cudaStream_t stream, uint64_t tick) {
        if (!enabled_) return false;
        const int len = (int)cached_ids.size();
        if (len < min_tokens_ || len > max_ctx) return false;
        if (has_exact(cached_ids, vision_hash, ablate_alpha, has_dflash)) return true;

        const size_t full_layer_row_bytes = (size_t)len * kKVHeads * kHeadDim * 2;
        const size_t swa_bytes            = (size_t)kSwaLayers * kSwaRingCap * kKVHeads * kHeadDim * 2;
        const size_t df_bytes             = has_dflash ? ((size_t)kDfLayers * kDfRingCap * kDfKVHeads * kDfHeadDim * 2) : 0;
        const size_t payload_bytes        = 2ull * kFullLayers * full_layer_row_bytes + 2ull * swa_bytes + 2ull * df_bytes;
        const size_t need_bytes           = sizeof(FileHeader) + payload_bytes;
        if (need_bytes > max_bytes_) return false;

        // Evict LRU entries until enough room
        while (total_bytes_ + need_bytes > max_bytes_ && !entries_.empty()) {
            auto it = std::min_element(entries_.begin(), entries_.end(),
                                       [](const Entry& a, const Entry& b) { return a.last_used_tick < b.last_used_tick; });
            std::error_code ec;
            std::filesystem::remove(it->path, ec);
            total_bytes_ -= it->file_bytes;
            entries_.erase(it);
        }

        uint64_t id = ++next_id_;
        std::string path = dir_ + "/muse_kv_" + std::to_string(id) + ".bin";
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return false;

        auto t0 = std::chrono::steady_clock::now();
        ensure_io_buf();

        auto write_all = [&](const void* p, size_t n) -> bool {
            const uint8_t* ptr = static_cast<const uint8_t*>(p);
            while (n > 0) {
                ssize_t w = ::write(fd, ptr, n);
                if (w < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (w == 0) return false;
                ptr += w;
                n -= (size_t)w;
            }
            return true;
        };

        auto dump_gpu = [&](const void* d_ptr, size_t bytes) -> bool {
            const uint8_t* dp = static_cast<const uint8_t*>(d_ptr);
            size_t off = 0;
            while (off < bytes) {
                size_t n = std::min(io_buf_.size(), bytes - off);
                CUDA_CHECK(cudaMemcpyAsync(io_buf_.data(), dp + off, n, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (!write_all(io_buf_.data(), n)) return false;
                off += n;
            }
            return true;
        };

        FileHeader hdr{};
        hdr.magic         = kMagic;
        hdr.version       = kVersion;
        hdr.seq_len       = static_cast<uint32_t>(len);
        hdr.flags         = has_dflash ? 1u : 0u;
        hdr.vision_hash   = vision_hash;
        hdr.ablate_alpha  = ablate_alpha;
        hdr.reserved      = 0u;
        hdr.payload_bytes = static_cast<uint64_t>(payload_bytes);

        bool ok = write_all(&hdr, sizeof(hdr));
        const size_t full_layer_stride = (size_t)max_ctx * kKVHeads * kHeadDim;
        for (int l = 0; l < kFullLayers && ok; ++l) {
            ok = dump_gpu(d_full_k + (size_t)l * full_layer_stride, full_layer_row_bytes);
            if (ok) ok = dump_gpu(d_full_v + (size_t)l * full_layer_stride, full_layer_row_bytes);
        }
        if (ok) ok = dump_gpu(d_swa_k, swa_bytes);
        if (ok) ok = dump_gpu(d_swa_v, swa_bytes);
        if (ok && has_dflash && d_df_k && d_df_v) {
            ok = dump_gpu(d_df_k, df_bytes);
            if (ok) ok = dump_gpu(d_df_v, df_bytes);
        }
        ::close(fd);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
            return false;
        }

        Entry e;
        e.id             = id;
        e.path           = std::move(path);
        e.cached_ids     = cached_ids;
        e.vision_hash    = vision_hash;
        e.ablate_alpha   = ablate_alpha;
        e.has_dflash     = has_dflash;
        e.file_bytes     = need_bytes;
        e.last_used_tick = tick;
        total_bytes_ += need_bytes;
        entries_.push_back(std::move(e));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[MuseL3] Saved entry #%llu (%d tok, %.1f MiB) in %.1f ms (used %.2f/%.2f GiB, %zu entries)\n",
                (unsigned long long)id, len, (double)need_bytes / (1024.0 * 1024.0), ms,
                (double)total_bytes_ / (1024.0 * 1024.0 * 1024.0),
                (double)max_bytes_   / (1024.0 * 1024.0 * 1024.0), entries_.size());
        return true;
    }

    // Find best prefix match on disk (allows up to kSwaRingCap - kSwaWindow = 2048 token rollback
    // so multi-turn chats with stripped <think> still achieve 100% bit-exact prefix cache hits!)
    int find_best_match(const std::vector<int32_t>& prompt_ids, uint64_t vision_hash,
                        float ablate_alpha, bool need_dflash, int* out_hit_len = nullptr) const {
        if (out_hit_len) *out_hit_len = 0;
        if (!enabled_ || entries_.empty()) return -1;
        const int plen = (int)prompt_ids.size();
        const int max_rollback = std::min(kSwaRingCap - kSwaWindow, kDfRingCap - kDfWindow);
        int best_idx = -1;
        int best_len = 0;
        for (int i = 0; i < (int)entries_.size(); ++i) {
            const auto& e = entries_[i];
            const int elen = (int)e.cached_ids.size();
            if (std::fabs(e.ablate_alpha - ablate_alpha) > 1e-6f) continue;
            if (need_dflash && !e.has_dflash) continue;
            const int lim = std::min(elen, plen - 1);
            int p = 0;
            while (p < lim && e.cached_ids[p] == prompt_ids[p]) ++p;
            if (e.vision_hash != vision_hash) {
                for (int k = 0; k < p; ++k) {
                    if (e.cached_ids[k] == kTokPatch) { p = k; break; }
                }
            }
            if (p <= best_len) continue;
            if (elen - p > max_rollback) continue;
            best_len = p;
            best_idx = i;
        }
        if (out_hit_len) *out_hit_len = best_len;
        return best_idx;
    }

    // Restore matched entry into a GPU slot (bit-exact BF16 KV!)
    bool load_entry(int entry_idx, int max_ctx,
                    __nv_bfloat16* d_full_k, __nv_bfloat16* d_full_v,
                    __nv_bfloat16* d_swa_k,  __nv_bfloat16* d_swa_v,
                    __nv_bfloat16* d_df_k,   __nv_bfloat16* d_df_v,
                    std::vector<int32_t>& out_cached_ids,
                    uint64_t& out_vis_hash, float& out_abl_alpha, bool& out_df_valid,
                    cudaStream_t stream, uint64_t tick) {
        if (entry_idx < 0 || entry_idx >= (int)entries_.size()) return false;
        auto& e = entries_[entry_idx];
        const int len = (int)e.cached_ids.size();
        if (len <= 0 || len > max_ctx) return false;

        int fd = ::open(e.path.c_str(), O_RDONLY);
        if (fd < 0) return false;

        auto t0 = std::chrono::steady_clock::now();
        const size_t full_layer_row_bytes = (size_t)len * kKVHeads * kHeadDim * 2;
        const size_t swa_bytes            = (size_t)kSwaLayers * kSwaRingCap * kKVHeads * kHeadDim * 2;
        const size_t df_bytes             = e.has_dflash ? ((size_t)kDfLayers * kDfRingCap * kDfKVHeads * kDfHeadDim * 2) : 0;
        const size_t expected_payload     = 2ull * kFullLayers * full_layer_row_bytes + 2ull * swa_bytes + 2ull * df_bytes;

        ensure_io_buf();

        auto read_all = [&](void* p, size_t n) -> bool {
            uint8_t* ptr = static_cast<uint8_t*>(p);
            while (n > 0) {
                ssize_t r = ::read(fd, ptr, n);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                ptr += r;
                n -= (size_t)r;
            }
            return true;
        };

        FileHeader hdr{};
        if (!read_all(&hdr, sizeof(hdr)) ||
            hdr.magic != kMagic ||
            hdr.version != kVersion ||
            hdr.seq_len != static_cast<uint32_t>(len) ||
            ((hdr.flags & 1u) != 0) != e.has_dflash ||
            hdr.vision_hash != e.vision_hash ||
            std::fabs(hdr.ablate_alpha - e.ablate_alpha) > 1e-6f ||
            hdr.payload_bytes != static_cast<uint64_t>(expected_payload)) {
            ::close(fd);
            return false;
        }

        auto load_gpu = [&](void* d_ptr, size_t bytes) -> bool {
            uint8_t* dp = static_cast<uint8_t*>(d_ptr);
            size_t off = 0;
            while (off < bytes) {
                size_t n = std::min(io_buf_.size(), bytes - off);
                if (!read_all(io_buf_.data(), n)) return false;
                CUDA_CHECK(cudaMemcpyAsync(dp + off, io_buf_.data(), n, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                off += n;
            }
            return true;
        };

        bool ok = true;
        const size_t full_layer_stride = (size_t)max_ctx * kKVHeads * kHeadDim;
        for (int l = 0; l < kFullLayers && ok; ++l) {
            ok = load_gpu(d_full_k + (size_t)l * full_layer_stride, full_layer_row_bytes);
            if (ok) ok = load_gpu(d_full_v + (size_t)l * full_layer_stride, full_layer_row_bytes);
        }
        if (ok) ok = load_gpu(d_swa_k, swa_bytes);
        if (ok) ok = load_gpu(d_swa_v, swa_bytes);
        if (ok && e.has_dflash && d_df_k && d_df_v) {
            ok = load_gpu(d_df_k, df_bytes);
            if (ok) ok = load_gpu(d_df_v, df_bytes);
        }
        ::close(fd);
        if (!ok) return false;

        e.last_used_tick = tick;
        out_cached_ids   = e.cached_ids;
        out_vis_hash     = e.vision_hash;
        out_abl_alpha    = e.ablate_alpha;
        out_df_valid     = e.has_dflash;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[MuseL3] Restored entry #%llu (%d tok, %.1f MiB) in %.1f ms\n",
                (unsigned long long)e.id, len, (double)e.file_bytes / (1024.0 * 1024.0), ms);
        return true;
    }

private:
    void ensure_io_buf() {
        if (io_buf_.size() < kIoBufBytes) io_buf_.resize(kIoBufBytes);
    }

    bool        enabled_     = false;
    std::string dir_;
    size_t      max_bytes_   = 0;
    size_t      total_bytes_ = 0;
    int         min_tokens_  = 1024;
    uint64_t    next_id_     = 0;
    std::vector<Entry>   entries_;
    std::vector<uint8_t> io_buf_;
};

} // namespace muse
