#include "vision_prep.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "stb_image.h"
#include "httplib.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace muse {

namespace {

int env_int_clamped(const char* name, int def_val, int lo, int hi) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return def_val;
    char* end = nullptr;
    long v = std::strtol(raw, &end, 10);
    if (end == raw) return def_val;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}

int default_max_tokens() {
    return env_int_clamped("MUSE_VISION_MAX_TOKENS", kVisMaxImageTokens, 16, kVisMaxImageTokens);
}

size_t max_download_bytes() {
    return static_cast<size_t>(
        env_int_clamped("PICO_VISION_MAX_BYTES", 32 * 1024 * 1024, 65536, 128 * 1024 * 1024));
}

int http_timeout_sec() {
    return env_int_clamped("PICO_VISION_HTTP_TIMEOUT", 15, 1, 120);
}

inline uint16_t f32_to_bf16_rne(float val) {
    uint32_t u32 = 0;
    std::memcpy(&u32, &val, sizeof(u32));
    u32 += 0x7FFFu + ((u32 >> 16) & 1u);
    return static_cast<uint16_t>(u32 >> 16);
}

inline std::string strip_ascii_ws(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Digest128 {
    uint64_t a = 0;
    uint64_t b = 0;
    bool operator==(const Digest128& o) const { return a == o.a && b == o.b; }
};

struct CacheKey {
    Digest128 digest;
    int max_tokens = 0;
    bool operator==(const CacheKey& o) const {
        return digest == o.digest && max_tokens == o.max_tokens;
    }
};

struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const {
        uint64_t x = k.digest.a ^ (k.digest.b * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(k.max_tokens) * 0xbf58476d1ce4e5b9ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        return static_cast<size_t>(x);
    }
};

Digest128 hash128_bytes(const void* ptr, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    uint64_t h1 = 14695981039346656037ULL ^ len;
    uint64_t h2 = 0x243f6a8885a308d3ULL ^ (len * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8);
        h1 = splitmix64(h1 ^ v);
        h2 = splitmix64(h2 + v * 0x9e3779b97f4a7c15ULL);
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        h1 = splitmix64(h1 ^ tail);
        h2 = splitmix64(h2 + tail);
    }
    return {h1, h2};
}

uint64_t hash_patches(int32_t gt, int32_t gh, int32_t gw, const std::vector<uint16_t>& patches) {
    Digest128 d = hash128_bytes(patches.data(), patches.size() * sizeof(uint16_t));
    uint64_t hdr = (static_cast<uint64_t>(gt) << 40) ^ (static_cast<uint64_t>(gh) << 20) ^
                   static_cast<uint64_t>(gw);
    return splitmix64(d.a ^ d.b ^ hdr);
}

std::vector<uint8_t> decode_base64(std::string_view in) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<int8_t>(c - '0' + 52);
        t['+'] = 62;
        t['/'] = 63;
        t['-'] = 62;
        t['_'] = 63;
        return t;
    }();
    const size_t limit = max_download_bytes();
    if ((in.size() * 3) / 4 > limit + 1024) {
        throw VisionInputError("base64 image exceeds max allowed size");
    }
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4 + 4);
    uint32_t val = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        int8_t d = kDec[c];
        if (d < 0) throw VisionInputError("invalid base64 image character");
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFFu));
            if (out.size() > limit) throw VisionInputError("decoded image exceeds max allowed size");
        }
    }
    if (out.empty()) throw VisionInputError("empty base64 image payload");
    return out;
}

int read_jpeg_exif_orientation(const uint8_t* data, size_t len) {
    if (len < 12 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    size_t pos = 2;
    while (pos + 4 <= len) {
        if (data[pos] != 0xFF) break;
        while (pos < len && data[pos] == 0xFF) ++pos;
        if (pos >= len) break;
        uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0xDA) break;
        if (marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > len) break;
        uint16_t seg_len = static_cast<uint16_t>((data[pos] << 8) | data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > len) break;
        if (marker == 0xE1 && seg_len >= 16 && std::memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const uint8_t* tiff = data + pos + 8;
            const size_t tlen = seg_len - 8;
            bool le = (tiff[0] == 'I' && tiff[1] == 'I');
            bool be = (tiff[0] == 'M' && tiff[1] == 'M');
            if (!le && !be) return 1;
            auto rd16 = [&](size_t off) -> uint16_t {
                if (off + 2 > tlen) return 0;
                return le ? static_cast<uint16_t>(tiff[off] | (tiff[off + 1] << 8))
                          : static_cast<uint16_t>((tiff[off] << 8) | tiff[off + 1]);
            };
            auto rd32 = [&](size_t off) -> uint32_t {
                if (off + 4 > tlen) return 0;
                return le ? (uint32_t(tiff[off]) | (uint32_t(tiff[off + 1]) << 8) |
                             (uint32_t(tiff[off + 2]) << 16) | (uint32_t(tiff[off + 3]) << 24))
                          : ((uint32_t(tiff[off]) << 24) | (uint32_t(tiff[off + 1]) << 16) |
                             (uint32_t(tiff[off + 2]) << 8) | uint32_t(tiff[off + 3]));
            };
            uint32_t ifd0 = rd32(4);
            if (ifd0 + 2 > tlen) return 1;
            uint16_t entries = rd16(ifd0);
            for (uint16_t e = 0; e < entries; ++e) {
                size_t eoff = ifd0 + 2 + static_cast<size_t>(e) * 12;
                if (eoff + 12 > tlen) break;
                if (rd16(eoff) == 0x0112) {
                    uint16_t orient = rd16(eoff + 8);
                    return (orient >= 1 && orient <= 8) ? static_cast<int>(orient) : 1;
                }
            }
            return 1;
        }
        pos += seg_len;
    }
    return 1;
}

void apply_exif_orientation_rgb(std::vector<uint8_t>& rgb, int& w, int& h, int orient) {
    if (orient <= 1 || orient > 8) return;
    int nw = (orient >= 5) ? h : w;
    int nh = (orient >= 5) ? w : h;
    std::vector<uint8_t> dst(static_cast<size_t>(nw) * nh * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int dx = x, dy = y;
            switch (orient) {
                case 2: dx = w - 1 - x; dy = y; break;
                case 3: dx = w - 1 - x; dy = h - 1 - y; break;
                case 4: dx = x; dy = h - 1 - y; break;
                case 5: dx = y; dy = x; break;
                case 6: dx = h - 1 - y; dy = x; break;
                case 7: dx = h - 1 - y; dy = w - 1 - x; break;
                case 8: dx = y; dy = w - 1 - x; break;
                default: break;
            }
            const uint8_t* sp = &rgb[(static_cast<size_t>(y) * w + x) * 3];
            uint8_t* dp = &dst[(static_cast<size_t>(dy) * nw + dx) * 3];
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
        }
    }
    rgb.swap(dst);
    w = nw;
    h = nh;
}

inline double bicubic_kernel(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

struct ResampleRow {
    int xmin = 0;
    int count = 0;
    size_t w_off = 0;
};

void build_bicubic_table(int src_len, int dst_len,
                         std::vector<ResampleRow>& rows,
                         std::vector<float>& weights) {
    rows.resize(static_cast<size_t>(dst_len));
    weights.clear();
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_fscale = 1.0 / filter_scale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    weights.reserve(static_cast<size_t>(dst_len) * ksize);

    for (int xx = 0; xx < dst_len; ++xx) {
        const double center = (xx + 0.5) * scale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > src_len) xmax = src_len;
        int cnt = xmax - xmin;

        const size_t w_off = weights.size();
        double wsum = 0.0;
        for (int i = 0; i < cnt; ++i) {
            double w = bicubic_kernel((xmin + i - center + 0.5) * inv_fscale);
            weights.push_back(static_cast<float>(w));
            wsum += w;
        }
        if (wsum != 0.0) {
            const float inv = static_cast<float>(1.0 / wsum);
            for (int i = 0; i < cnt; ++i) weights[w_off + i] *= inv;
        }
        rows[static_cast<size_t>(xx)] = ResampleRow{xmin, cnt, w_off};
    }
}

std::vector<uint8_t> resize_rgb_bicubic(const uint8_t* src, int sw, int sh, int dw, int dh) {
    if (sw == dw && sh == dh) {
        return std::vector<uint8_t>(src, src + static_cast<size_t>(sw) * sh * 3);
    }

    std::vector<ResampleRow> hrows;
    std::vector<float> hweights;
    build_bicubic_table(sw, dw, hrows, hweights);

    std::vector<float> tmp(static_cast<size_t>(sh) * dw * 3);
    for (int y = 0; y < sh; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * sw * 3;
        float* trow = tmp.data() + static_cast<size_t>(y) * dw * 3;
        for (int x = 0; x < dw; ++x) {
            const auto& r = hrows[static_cast<size_t>(x)];
            const float* w = hweights.data() + r.w_off;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            const uint8_t* sp = srow + static_cast<size_t>(r.xmin) * 3;
            for (int k = 0; k < r.count; ++k) {
                float wk = w[k];
                c0 += sp[k * 3 + 0] * wk;
                c1 += sp[k * 3 + 1] * wk;
                c2 += sp[k * 3 + 2] * wk;
            }
            trow[x * 3 + 0] = c0;
            trow[x * 3 + 1] = c1;
            trow[x * 3 + 2] = c2;
        }
    }

    std::vector<ResampleRow> vrows;
    std::vector<float> vweights;
    build_bicubic_table(sh, dh, vrows, vweights);

    std::vector<uint8_t> dst(static_cast<size_t>(dh) * dw * 3);
    for (int y = 0; y < dh; ++y) {
        const auto& r = vrows[static_cast<size_t>(y)];
        const float* w = vweights.data() + r.w_off;
        uint8_t* drow = dst.data() + static_cast<size_t>(y) * dw * 3;
        for (int x = 0; x < dw; ++x) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            for (int k = 0; k < r.count; ++k) {
                float wk = w[k];
                const float* tp = tmp.data() + (static_cast<size_t>(r.xmin + k) * dw + x) * 3;
                c0 += tp[0] * wk;
                c1 += tp[1] * wk;
                c2 += tp[2] * wk;
            }
            auto clamp_u8 = [](float v) -> uint8_t {
                if (v <= 0.0f) return 0;
                if (v >= 255.0f) return 255;
                return static_cast<uint8_t>(std::lround(v));
            };
            drow[x * 3 + 0] = clamp_u8(c0);
            drow[x * 3 + 1] = clamp_u8(c1);
            drow[x * 3 + 2] = clamp_u8(c2);
        }
    }
    return dst;
}

// Exact MuseGlimmerImageProcessor packing:
//   patches shape: (grid_t=1, grid_h, grid_w, dt=2, C=3, ph=14, pw=14) -> [N, 1176]
MuseProcessedImage pack_rgb_to_bf16(const uint8_t* rgb, int w, int h, int max_tokens) {
    auto [h_bar, w_bar] = muse_aspect_preserving_size(h, w, kVisFactor, max_tokens);
    std::vector<uint8_t> resized = resize_rgb_bicubic(rgb, w, h, w_bar, h_bar);

    const int grid_t = 1;
    const int grid_h = h_bar / kVisPatchSize;
    const int grid_w = w_bar / kVisPatchSize;

    static const std::array<uint16_t, 256> kLut = []() {
        std::array<uint16_t, 256> t{};
        for (int i = 0; i < 256; ++i) {
            float norm = (static_cast<float>(i) / 255.0f - 0.5f) * 2.0f;
            t[static_cast<size_t>(i)] = f32_to_bf16_rne(norm);
        }
        return t;
    }();

    const size_t total_u16 = static_cast<size_t>(grid_t) * grid_h * grid_w * kVisPatchDim;
    std::vector<uint16_t> patches(total_u16);
    constexpr int kFrameStride = 3 * kVisPatchSize * kVisPatchSize; // 588

    size_t out_idx = 0;
    for (int gh = 0; gh < grid_h; ++gh) {
        const int r0 = gh * kVisPatchSize;
        for (int gw = 0; gw < grid_w; ++gw) {
            const int c0 = gw * kVisPatchSize;
            uint16_t* frame0 = &patches[out_idx];
            size_t k = 0;
            for (int ch = 0; ch < 3; ++ch) {
                for (int py = 0; py < kVisPatchSize; ++py) {
                    const size_t row_off = static_cast<size_t>(r0 + py) * w_bar;
                    for (int px = 0; px < kVisPatchSize; ++px) {
                        uint8_t val = resized[(row_off + (c0 + px)) * 3 + ch];
                        frame0[k++] = kLut[val];
                    }
                }
            }
            // dt=1 is an identical temporal duplicate of dt=0
            std::memcpy(frame0 + kFrameStride, frame0, kFrameStride * sizeof(uint16_t));
            out_idx += kVisPatchDim;
        }
    }

    MuseProcessedImage img;
    img.grid_t = grid_t;
    img.grid_h = grid_h;
    img.grid_w = grid_w;
    img.content_hash = hash_patches(grid_t, grid_h, grid_w, patches);
    img.patches_bf16 = std::move(patches);
    return img;
}

struct CachedPack {
    int32_t grid_t = 1;
    int32_t grid_h = 0;
    int32_t grid_w = 0;
    uint64_t content_hash = 0;
    std::vector<uint16_t> patches_bf16;
};

class VisionCache {
public:
    static constexpr size_t kMaxItems = 16;
    static constexpr size_t kMaxBytes = 96ULL * 1024 * 1024;

    bool get(const CacheKey& key, MuseProcessedImage& out, int32_t token_offset) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        const auto& v = it->second->second;
        out.token_offset = token_offset;
        out.grid_t = v.grid_t;
        out.grid_h = v.grid_h;
        out.grid_w = v.grid_w;
        out.content_hash = v.content_hash;
        out.patches_bf16 = v.patches_bf16;
        return true;
    }

    bool get_merged_tokens(const CacheKey& key, int32_t& out_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        const auto& v = it->second->second;
        out_tokens = v.grid_t * (v.grid_h / kVisMergeSize) * (v.grid_w / kVisMergeSize);
        return true;
    }

    void put(const CacheKey& key, const MuseProcessedImage& img) {
        const size_t nbytes = img.patches_bf16.size() * sizeof(uint16_t);
        if (nbytes > kMaxBytes) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            total_bytes_ -= it->second->second.patches_bf16.size() * sizeof(uint16_t);
            lru_.erase(it->second);
            map_.erase(it);
        }
        while (!lru_.empty() && (lru_.size() >= kMaxItems || total_bytes_ + nbytes > kMaxBytes)) {
            auto last = std::prev(lru_.end());
            total_bytes_ -= last->second.patches_bf16.size() * sizeof(uint16_t);
            map_.erase(last->first);
            lru_.erase(last);
        }
        CachedPack cp{img.grid_t, img.grid_h, img.grid_w, img.content_hash, img.patches_bf16};
        lru_.emplace_front(key, std::move(cp));
        map_[key] = lru_.begin();
        total_bytes_ += nbytes;
    }

private:
    std::mutex mu_;
    std::list<std::pair<CacheKey, CachedPack>> lru_;
    std::unordered_map<CacheKey, std::list<std::pair<CacheKey, CachedPack>>::iterator, CacheKeyHash> map_;
    size_t total_bytes_ = 0;
};

VisionCache& global_vision_cache() {
    static VisionCache c;
    return c;
}

struct ImageSourceSpec {
    std::string kind;
    std::string value;
    std::string detail;
};

std::string get_str(const nlohmann::json& obj, const char* k) {
    auto it = obj.find(k);
    if (it == obj.end() || !it->is_string()) return "";
    return it->get<std::string>();
}

ImageSourceSpec extract_image_source(const nlohmann::json& spec) {
    if (!spec.is_object()) throw VisionInputError("image content block must be an object");
    std::string bt = get_str(spec, "type");
    std::string detail = get_str(spec, "detail");

    auto classify = [&](std::string val) -> ImageSourceSpec {
        val = strip_ascii_ws(val);
        if (val.empty()) throw VisionInputError("image block missing non-empty url/data");
        if (val.rfind("data:", 0) == 0) return {"data_url", std::move(val), detail};
        if (val.rfind("http://", 0) == 0 || val.rfind("https://", 0) == 0) return {"url", std::move(val), detail};
        if (val.rfind("file://", 0) == 0) return {"file", val.substr(7), detail};
        return {"base64", std::move(val), detail};
    };

    if (bt == "image_url" || bt == "input_image") {
        auto iu = spec.find("image_url");
        if (iu != spec.end() && iu->is_object()) {
            std::string d2 = get_str(*iu, "detail");
            if (!d2.empty()) detail = d2;
            return classify(get_str(*iu, "url"));
        }
        if (iu != spec.end() && iu->is_string()) return classify(iu->get<std::string>());
        return classify(get_str(spec, "url"));
    }

    if (bt == "image") {
        auto src = spec.find("source");
        if (src != spec.end() && src->is_object()) {
            std::string st = strip_ascii_ws(get_str(*src, "type"));
            std::transform(st.begin(), st.end(), st.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (st == "base64") {
                std::string d = strip_ascii_ws(get_str(*src, "data"));
                if (d.empty()) throw VisionInputError("Anthropic image source.data is empty");
                return {"base64", std::move(d), detail};
            }
            if (st == "url") return classify(get_str(*src, "url"));
            throw VisionInputError("unsupported Anthropic image source.type: " + st);
        }
        for (const char* k : {"image", "url", "image_url"}) {
            auto it = spec.find(k);
            if (it != spec.end()) {
                if (it->is_object()) return classify(get_str(*it, "url"));
                if (it->is_string()) return classify(it->get<std::string>());
            }
        }
        throw VisionInputError("image block missing source/image/url");
    }

    throw VisionInputError("unsupported image block type: " + bt);
}

std::vector<uint8_t> fetch_http_url(const std::string& url) {
    if (url.rfind("https://", 0) == 0) {
        throw VisionInputError("https:// remote image URLs require base64 data URI in offline pure-C++ mode");
    }
    if (url.rfind("http://", 0) != 0) {
        throw VisionInputError("unsupported image URL scheme");
    }
    size_t slash = url.find('/', 7);
    std::string host_port = (slash == std::string::npos) ? url.substr(7) : url.substr(7, slash - 7);
    std::string path = (slash == std::string::npos) ? "/" : url.substr(slash);

    httplib::Client cli("http://" + host_port);
    int to = http_timeout_sec();
    cli.set_connection_timeout(to, 0);
    cli.set_read_timeout(to, 0);
    cli.set_follow_location(true);
    auto res = cli.Get(path);
    if (!res) throw VisionInputError("failed to fetch remote image URL");
    if (res->status < 200 || res->status >= 300) {
        throw VisionInputError("remote image URL returned HTTP " + std::to_string(res->status));
    }
    if (res->body.empty() || res->body.size() > max_download_bytes()) {
        throw VisionInputError("remote image size invalid or exceeds max limit");
    }
    return std::vector<uint8_t>(res->body.begin(), res->body.end());
}

std::vector<uint8_t> load_raw_bytes(const ImageSourceSpec& src) {
    if (src.kind == "data_url") {
        size_t comma = src.value.find(',');
        if (comma == std::string::npos) throw VisionInputError("malformed data: URL (missing comma)");
        std::string hdr = src.value.substr(0, comma);
        std::transform(hdr.begin(), hdr.end(), hdr.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (hdr.find(";base64") == std::string::npos) {
            throw VisionInputError("only base64 data: URLs are supported for images");
        }
        return decode_base64(std::string_view(src.value).substr(comma + 1));
    }
    if (src.kind == "base64") return decode_base64(src.value);
    if (src.kind == "url") return fetch_http_url(src.value);
    if (src.kind == "file") {
        const char* allow = std::getenv("PICO_ALLOW_LOCAL_IMAGE_PATHS");
        if (!allow || std::strcmp(allow, "1") != 0) {
            throw VisionInputError("local file:// image paths are disabled (set PICO_ALLOW_LOCAL_IMAGE_PATHS=1 to enable)");
        }
        std::ifstream f(src.value, std::ios::binary | std::ios::ate);
        if (!f) throw VisionInputError("local image file not found: " + src.value);
        auto sz = static_cast<size_t>(f.tellg());
        if (sz == 0 || sz > max_download_bytes()) throw VisionInputError("local image file size invalid");
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(sz);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        return buf;
    }
    throw VisionInputError("unknown image source kind: " + src.kind);
}

int effective_max_tokens(const std::string& detail, int max_tokens) {
    int base = (max_tokens > 0) ? max_tokens : default_max_tokens();
    std::string d = strip_ascii_ws(detail);
    std::transform(d.begin(), d.end(), d.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (d == "low") return std::min(base, 512);
    return base;
}

} // namespace

std::pair<int, int> muse_aspect_preserving_size(int height, int width, int factor, int max_tokens) {
    if (height <= 0 || width <= 0) throw VisionInputError("invalid image dimensions");
    if (static_cast<double>(std::max(height, width)) / static_cast<double>(std::min(height, width)) > 200.0) {
        throw VisionInputError("image aspect ratio exceeds 200:1");
    }
    if (max_tokens <= 0) max_tokens = default_max_tokens();
    max_tokens = std::max(1, std::min(kVisMaxImageTokens, max_tokens));

    double ideal_h = static_cast<double>(height) / factor;
    double ideal_w = static_cast<double>(width) / factor;
    const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }

    const int h_cands[2] = {static_cast<int>(std::floor(ideal_h)), static_cast<int>(std::ceil(ideal_h))};
    const int w_cands[2] = {static_cast<int>(std::floor(ideal_w)), static_cast<int>(std::ceil(ideal_w))};
    const double orig_ratio = static_cast<double>(height) / static_cast<double>(width);

    bool found = false;
    int best_h = 0, best_w = 0;
    double best_err = 1e30;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int ph = h_cands[i];
            int pw = w_cands[j];
            if (ph < 1 || pw < 1 || ph * pw > max_tokens) continue;
            double err = std::fabs(static_cast<double>(ph) / pw - orig_ratio);
            if (!found || err < best_err) {
                found = true;
                best_err = err;
                best_h = ph;
                best_w = pw;
            }
        }
    }
    if (!found) {
        best_h = std::max(1, static_cast<int>(std::lround(ideal_h)));
        best_w = std::max(1, static_cast<int>(std::lround(ideal_w)));
    }
    return {best_h * factor, best_w * factor};
}

MuseProcessedImage preprocess_image_bytes(const uint8_t* data, size_t len,
                                          int32_t token_offset, int max_tokens) {
    if (!data || len == 0 || len > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw VisionInputError("invalid image buffer");
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* rgba = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 4);
    if (!rgba || w <= 0 || h <= 0) {
        if (rgba) stbi_image_free(rgba);
        throw VisionInputError("failed to decode image bytes (supported: PNG, JPEG, BMP, GIF, TGA)");
    }

    const size_t npix = static_cast<size_t>(w) * h;
    std::vector<uint8_t> rgb(npix * 3);
    const bool has_alpha = (comp == 2 || comp == 4);
    for (size_t i = 0; i < npix; ++i) {
        const uint8_t r = rgba[i * 4 + 0];
        const uint8_t g = rgba[i * 4 + 1];
        const uint8_t b = rgba[i * 4 + 2];
        const uint8_t a = rgba[i * 4 + 3];
        if (!has_alpha || a == 255) {
            rgb[i * 3 + 0] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
        } else if (a == 0) {
            rgb[i * 3 + 0] = 255;
            rgb[i * 3 + 1] = 255;
            rgb[i * 3 + 2] = 255;
        } else {
            const uint32_t inv_a = 255u - a;
            rgb[i * 3 + 0] = static_cast<uint8_t>((r * a + 255u * inv_a + 127u) / 255u);
            rgb[i * 3 + 1] = static_cast<uint8_t>((g * a + 255u * inv_a + 127u) / 255u);
            rgb[i * 3 + 2] = static_cast<uint8_t>((b * a + 255u * inv_a + 127u) / 255u);
        }
    }
    stbi_image_free(rgba);

    int orient = read_jpeg_exif_orientation(data, len);
    if (orient != 1) {
        apply_exif_orientation_rgb(rgb, w, h, orient);
    }

    MuseProcessedImage out = pack_rgb_to_bf16(rgb.data(), w, h, max_tokens);
    out.token_offset = token_offset;
    return out;
}

MuseProcessedImage preprocess_image_spec(const nlohmann::json& spec,
                                         int32_t token_offset, int max_tokens) {
    ImageSourceSpec src = extract_image_source(spec);
    const int eff_max = effective_max_tokens(src.detail, max_tokens);

    CacheKey key;
    key.max_tokens = eff_max;
    bool have_src_key = false;
    if (src.kind == "data_url" || src.kind == "base64") {
        key.digest = hash128_bytes(src.value.data(), src.value.size());
        have_src_key = true;
        MuseProcessedImage cached;
        if (global_vision_cache().get(key, cached, token_offset)) return cached;
    }

    std::vector<uint8_t> raw = load_raw_bytes(src);
    if (!have_src_key) {
        key.digest = hash128_bytes(raw.data(), raw.size());
        MuseProcessedImage cached;
        if (global_vision_cache().get(key, cached, token_offset)) return cached;
    }

    MuseProcessedImage out = preprocess_image_bytes(raw.data(), raw.size(), token_offset, eff_max);
    global_vision_cache().put(key, out);
    return out;
}

int32_t estimate_image_tokens(const nlohmann::json& spec, int max_tokens) {
    ImageSourceSpec src = extract_image_source(spec);
    const int eff_max = effective_max_tokens(src.detail, max_tokens);
    if (src.kind == "data_url" || src.kind == "base64") {
        CacheKey key{hash128_bytes(src.value.data(), src.value.size()), eff_max};
        int32_t cached_toks = 0;
        if (global_vision_cache().get_merged_tokens(key, cached_toks)) return cached_toks;
    }
    MuseProcessedImage img = preprocess_image_spec(spec, 0, eff_max);
    return img.num_merged_tokens();
}

} // namespace muse
