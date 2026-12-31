#include "tokenizer.hpp"
#include "unicode_o200k.hpp"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>

namespace muse {
namespace {

inline size_t decode_utf8(const char* s, size_t n, size_t pos, uint32_t& cp) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) { cp = b0; return 1; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (v >= 0x80u) { cp = v; return 2; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) { cp = v; return 3; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; return 4; }
        }
    }
    cp = 0xFFFDu;
    return 1;
}

inline std::array<int, 512> make_gpt2_unicode_to_byte() {
    std::array<int, 512> u2b{};
    u2b.fill(-1);
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::array<bool, 256> present{};
    for (int b : bs) { present[b] = true; u2b[b] = b; }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!present[b]) {
            u2b[256 + n] = b;
            ++n;
        }
    }
    return u2b;
}

inline std::string decode_bytelevel_str(const std::string& s, const std::array<int, 512>& u2b) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        uint32_t cp = 0;
        size_t adv = decode_utf8(s.data(), s.size(), i, cp);
        if (cp < 512 && u2b[cp] >= 0) {
            out.push_back(static_cast<char>(u2b[cp]));
        } else {
            out.append(s.data() + i, adv);
        }
        i += adv;
    }
    return out;
}

inline char alower(char c) { return (c >= 'A' && c <= 'Z') ? char(c + 32) : c; }

// Match optional English contraction (?i:'s|'t|'re|'ve|'m|'ll|'d)
inline size_t match_contraction(const char* s, size_t n, size_t pos) {
    if (pos + 1 >= n || s[pos] != '\'') return 0;
    char c1 = alower(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < n) {
        char c2 = alower(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Exact 7-branch o200k_base pre-tokenizer regex scanner
void pretokenize_o200k(std::string_view text, std::vector<std::pair<size_t, size_t>>& spans) {
    spans.clear();
    const char* s = text.data();
    const size_t n = text.size();
    struct Tok { uint32_t cp; size_t off; size_t len; };
    std::vector<Tok> cps;
    cps.reserve(n);
    for (size_t i = 0; i < n;) {
        uint32_t cp = 0;
        size_t adv = decode_utf8(s, n, i, cp);
        cps.push_back({cp, i, adv});
        i += adv;
    }
    const size_t M = cps.size();
    size_t i = 0;
    while (i < M) {
        const size_t start_byte = cps[i].off;
        auto try_word = [&](bool require_upper_first) -> size_t {
            size_t j = i;
            uint32_t c0 = cps[j].cp;
            // Optional [^\r\n\p{L}\p{N}]?
            if (c0 != '\r' && c0 != '\n' && !muse_uni::is_L(c0) && !muse_uni::is_N(c0)) {
                ++j;
                if (j >= M) return 0;
            }
            if (!require_upper_first) {
                // Branch 1: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
                size_t p = j;
                bool seen_pure_lower = false;
                size_t best = 0;
                while (p < M) {
                    uint32_t c = cps[p].cp;
                    bool is_up_pure = muse_uni::is_upper(c);
                    bool is_lo_pure = muse_uni::is_lower(c);
                    bool is_both    = muse_uni::is_lother(c) || muse_uni::is_mark(c);
                    if (!is_up_pure && !is_lo_pure && !is_both) break;
                    if (is_up_pure && seen_pure_lower) break;
                    if (is_lo_pure) seen_pure_lower = true;
                    ++p;
                    if (is_lo_pure || is_both) best = p;
                }
                if (best == 0) return 0;
                // If we took the optional prefix, ensure best > j
                size_t end_byte = cps[best - 1].off + cps[best - 1].len;
                end_byte += match_contraction(s, n, end_byte);
                return end_byte - start_byte;
            } else {
                // Branch 2: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
                // Every char in (Lu|Lt|Ll|Lm|Lo|M), first char in upper_cat, no pure Lu/Lt after pure Ll!
                if (!muse_uni::is_upper_cat(cps[j].cp)) return 0;
                size_t p = j + 1;
                bool seen_pure_lower = false;
                while (p < M) {
                    uint32_t c = cps[p].cp;
                    bool is_up_pure = muse_uni::is_upper(c);
                    bool is_lo_pure = muse_uni::is_lower(c);
                    bool is_both    = muse_uni::is_lother(c) || muse_uni::is_mark(c);
                    if (!is_up_pure && !is_lo_pure && !is_both) break;
                    if (is_up_pure && seen_pure_lower) break;
                    if (is_lo_pure) seen_pure_lower = true;
                    ++p;
                }
                size_t end_byte = cps[p - 1].off + cps[p - 1].len;
                end_byte += match_contraction(s, n, end_byte);
                return end_byte - start_byte;
            }
        };

        // Branch 1
        size_t mlen = try_word(false);
        if (mlen > 0) {
            spans.push_back({start_byte, mlen});
            size_t target = start_byte + mlen;
            while (i < M && cps[i].off < target) ++i;
            continue;
        }
        // Branch 2
        mlen = try_word(true);
        if (mlen > 0) {
            spans.push_back({start_byte, mlen});
            size_t target = start_byte + mlen;
            while (i < M && cps[i].off < target) ++i;
            continue;
        }
        // Branch 3: \p{N}{1,3}
        if (muse_uni::is_N(cps[i].cp)) {
            size_t j = i + 1;
            while (j < M && (j - i) < 3 && muse_uni::is_N(cps[j].cp)) ++j;
            size_t eb = cps[j - 1].off + cps[j - 1].len;
            spans.push_back({start_byte, eb - start_byte});
            i = j;
            continue;
        }
        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t j = i;
            if (cps[j].cp == ' ') ++j;
            if (j < M && !muse_uni::is_S(cps[j].cp) && !muse_uni::is_L(cps[j].cp) && !muse_uni::is_N(cps[j].cp)) {
                ++j;
                while (j < M && !muse_uni::is_S(cps[j].cp) && !muse_uni::is_L(cps[j].cp) && !muse_uni::is_N(cps[j].cp)) ++j;
                while (j < M && (cps[j].cp == '\r' || cps[j].cp == '\n' || cps[j].cp == '/')) ++j;
                size_t eb = cps[j - 1].off + cps[j - 1].len;
                spans.push_back({start_byte, eb - start_byte});
                i = j;
                continue;
            }
        }
        // Branch 5: \s*[\r\n]+
        if (muse_uni::is_S(cps[i].cp)) {
            size_t j = i;
            size_t last_nl = 0;
            while (j < M && muse_uni::is_S(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j + 1;
                ++j;
            }
            if (last_nl > 0) {
                size_t eb = cps[last_nl - 1].off + cps[last_nl - 1].len;
                spans.push_back({start_byte, eb - start_byte});
                i = last_nl;
                continue;
            }
            // Branch 6: \s+(?!\S)
            if (j < M && j > i + 1) {
                size_t end_ws = j - 1; // leave 1 space for next non-space token
                size_t eb = cps[end_ws - 1].off + cps[end_ws - 1].len;
                spans.push_back({start_byte, eb - start_byte});
                i = end_ws;
                continue;
            }
            // Branch 7: \s+
            size_t eb = cps[j - 1].off + cps[j - 1].len;
            spans.push_back({start_byte, eb - start_byte});
            i = j;
            continue;
        }
        // Fallback single codepoint
        spans.push_back({start_byte, cps[i].len});
        ++i;
    }
}

} // namespace

std::string IncrementalUTF8Decoder::feed(std::string_view bytes) {
    if (bytes.empty()) return {};
    buf_.append(bytes.data(), bytes.size());
    std::string out;
    out.reserve(buf_.size());
    size_t i = 0, n = buf_.size();
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(buf_[i]);
        if (b0 < 0x80u) { out.push_back(static_cast<char>(b0)); ++i; continue; }
        size_t need = ((b0 & 0xE0u) == 0xC0u) ? 2 : (((b0 & 0xF0u) == 0xE0u) ? 3 : (((b0 & 0xF8u) == 0xF0u) ? 4 : 0));
        if (need == 0) { out.append("\xEF\xBF\xBD", 3); ++i; continue; }
        if (i + need > n) break;
        uint32_t cp = 0;
        size_t adv = decode_utf8(buf_.data(), n, i, cp);
        if (adv == need && cp != 0xFFFDu) { out.append(buf_.data() + i, need); i += need; }
        else { out.append("\xEF\xBF\xBD", 3); ++i; }
    }
    if (i > 0) buf_.erase(0, i);
    return out;
}

std::string IncrementalUTF8Decoder::flush() {
    if (buf_.empty()) return {};
    buf_.clear();
    return "\xEF\xBF\xBD";
}

bool MuseTokenizer::load(const std::string& model_dir, std::string& err) {
    const std::string path = model_dir + "/tokenizer.json";
    std::ifstream in(path);
    if (!in) { err = "Cannot open " + path; return false; }

    nlohmann::json j;
    try { in >> j; } catch (const std::exception& e) { err = std::string("JSON parse error: ") + e.what(); return false; }

    auto u2b = make_gpt2_unicode_to_byte();
    std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);

    const auto& model = j.at("model");
    ignore_merges_ = model.value("ignore_merges", false);
    const auto& vocab = model.at("vocab");
    std::unordered_map<std::string, int32_t> tok_to_id;
    tok_to_id.reserve(vocab.size() * 2);
    piece_to_id_.clear();
    if (ignore_merges_) piece_to_id_.reserve(vocab.size() * 2);

    int32_t max_id = 0;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        int32_t id = it.value().get<int32_t>();
        if (id > max_id) max_id = id;
    }
    if (j.contains("added_tokens")) {
        for (const auto& at : j["added_tokens"]) {
            int32_t id = at.at("id").get<int32_t>();
            if (id > max_id) max_id = id;
        }
    }

    id_to_bytes_.assign(static_cast<size_t>(max_id) + 1, "");
    is_special_.assign(static_cast<size_t>(max_id) + 1, 0);

    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const std::string& k = it.key();
        int32_t id = it.value().get<int32_t>();
        tok_to_id[k] = id;
        std::string raw = decode_bytelevel_str(k, u2b);
        if (raw.size() == 1) {
            byte_to_id_[static_cast<uint8_t>(raw[0])] = id;
        }
        if (ignore_merges_) {
            piece_to_id_.emplace(raw, id);
        }
        id_to_bytes_[static_cast<size_t>(id)] = std::move(raw);
    }

    const auto& merges = j.at("model").at("merges");
    merges_.clear();
    merges_.reserve(merges.size() * 2);
    int32_t rank = 0;
    for (const auto& m : merges) {
        std::string a, b;
        if (m.is_array() && m.size() == 2) {
            a = m[0].get<std::string>();
            b = m[1].get<std::string>();
        } else if (m.is_string()) {
            const std::string s = m.get<std::string>();
            size_t sp = s.find(' ');
            if (sp == std::string::npos) { ++rank; continue; }
            a = s.substr(0, sp);
            b = s.substr(sp + 1);
        }
        auto ia = tok_to_id.find(a);
        auto ib = tok_to_id.find(b);
        auto ic = tok_to_id.find(a + b);
        if (ia != tok_to_id.end() && ib != tok_to_id.end() && ic != tok_to_id.end()) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32)
                         | static_cast<uint32_t>(ib->second);
            merges_.emplace(key, MergeVal{rank, ic->second});
        }
        ++rank;
    }

    specials_.clear();
    specials_by_first_.assign(256, {});
    if (j.contains("added_tokens")) {
        for (const auto& at : j["added_tokens"]) {
            int32_t id = at.at("id").get<int32_t>();
            std::string content = at.at("content").get<std::string>();
            bool sp = at.value("special", true);
            id_to_bytes_[static_cast<size_t>(id)] = content;
            if (sp) is_special_[static_cast<size_t>(id)] = 1;
            if (!content.empty()) specials_.push_back({std::move(content), id});
        }
    }
    // Longest special token first for greedy match
    std::sort(specials_.begin(), specials_.end(),
              [](const SpecialTok& x, const SpecialTok& y) { return x.text.size() > y.text.size(); });
    for (size_t idx = 0; idx < specials_.size(); ++idx) {
        specials_by_first_[static_cast<uint8_t>(specials_[idx].text[0])].push_back(idx);
    }

    fprintf(stderr, "[MuseTokenizer] Loaded vocab=%zu merges=%zu specials=%zu ignore_merges=%d\n",
            id_to_bytes_.size(), merges_.size(), specials_.size(), ignore_merges_ ? 1 : 0);
    return true;
}

void MuseTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (ignore_merges_) {
        auto it = piece_to_id_.find(piece);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    if (piece.size() == 1) {
        int32_t id = byte_to_id_[static_cast<unsigned char>(piece[0])];
        if (id >= 0) out.push_back(id);
        return;
    }

    // Fast stack-buffered path for short pieces (<= 64 bytes: 99.9% of words, 0 heap allocs!)
    if (piece.size() <= 64) {
        int32_t ids[64];
        size_t len = 0;
        for (unsigned char c : piece) {
            int32_t id = byte_to_id_[c];
            if (id >= 0) ids[len++] = id;
        }
        while (len >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            int32_t best_merged = -1;
            size_t best_pos = 0;
            for (size_t i = 0; i + 1 < len; ++i) {
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) << 32)
                             | static_cast<uint32_t>(ids[i + 1]);
                auto it = merges_.find(key);
                if (it != merges_.end() && it->second.rank < best_rank) {
                    best_rank = it->second.rank;
                    best_merged = it->second.merged_id;
                    best_pos = i;
                }
            }
            if (best_merged < 0) break;
            ids[best_pos] = best_merged;
            for (size_t i = best_pos + 1; i + 1 < len; ++i) ids[i] = ids[i + 1];
            --len;
        }
        out.insert(out.end(), ids, ids + len);
        return;
    }

    // O(L log L) doubly-linked-list + min-heap BPE for long symbol/token runs (100% bit-exact tie-breaking: min rank, leftmost index)
    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool    alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(piece.size());
    for (unsigned char c : piece) {
        int32_t id = byte_to_id_[c];
        if (id >= 0) {
            int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(Node{id, idx - 1, idx + 1, true});
        }
    }
    const int32_t L = static_cast<int32_t>(nodes.size());
    if (L == 0) return;
    nodes.back().next = -1;
    if (L == 1) {
        out.push_back(nodes[0].id);
        return;
    }

    struct HeapEntry {
        int32_t rank;
        int32_t left;
        int32_t right;
        int32_t exp_l;
        int32_t exp_r;
        int32_t merged_id;
        bool operator>(const HeapEntry& o) const noexcept {
            return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
        }
    };
    std::vector<HeapEntry> heap_buf;
    heap_buf.reserve(static_cast<size_t>(L));
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq(
        std::greater<HeapEntry>{}, std::move(heap_buf));

    auto try_push = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(nodes[l].id)) << 32)
                     | static_cast<uint32_t>(nodes[r].id);
        auto it = merges_.find(key);
        if (it != merges_.end()) {
            pq.push(HeapEntry{it->second.rank, l, r, nodes[l].id, nodes[r].id, it->second.merged_id});
        }
    };

    for (int32_t i = 0; i + 1 < L; ++i) try_push(i, i + 1);

    while (!pq.empty()) {
        HeapEntry e = pq.top();
        pq.pop();
        if (!nodes[e.left].alive || !nodes[e.right].alive) continue;
        if (nodes[e.left].next != e.right) continue;
        if (nodes[e.left].id != e.exp_l || nodes[e.right].id != e.exp_r) continue;

        nodes[e.left].id = e.merged_id;
        int32_t rr = nodes[e.right].next;
        nodes[e.left].next = rr;
        if (rr >= 0) nodes[rr].prev = e.left;
        nodes[e.right].alive = false;

        try_push(nodes[e.left].prev, e.left);
        try_push(e.left, rr);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (nodes[cur].alive) out.push_back(nodes[cur].id);
    }
}

void MuseTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    std::vector<std::pair<size_t, size_t>> spans;
    pretokenize_o200k(text, spans);
    for (const auto& sp : spans) {
        bpe_encode_piece(text.substr(sp.first, sp.second), out);
    }
}

std::vector<int32_t> MuseTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special || specials_.empty()) {
        encode_ordinary(text, out);
        return out;
    }
    size_t pos = 0, seg_start = 0;
    const size_t n = text.size();
    while (pos < n) {
        const auto& cands = specials_by_first_[static_cast<uint8_t>(text[pos])];
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (size_t idx : cands) {
            const auto& sp = specials_[idx];
            if (pos + sp.text.size() <= n && std::memcmp(text.data() + pos, sp.text.data(), sp.text.size()) == 0) {
                matched_id = sp.id;
                matched_len = sp.text.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) encode_ordinary(text.substr(seg_start, pos - seg_start), out);
            out.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (n > seg_start) encode_ordinary(text.substr(seg_start, n - seg_start), out);
    return out;
}

std::string MuseTokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return {};
    return id_to_bytes_[static_cast<size_t>(id)];
}

bool MuseTokenizer::is_special(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[static_cast<size_t>(id)] != 0;
}

std::string MuseTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        out += decode_token(id);
    }
    return out;
}

} // namespace muse
