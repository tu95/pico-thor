#pragma once
// Zero-Loss Pairwise-DDTree + Online Suffix Automaton + Dynamic Tree Width
// for Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 on NVIDIA Thor (sm_110a).
//
// Precision guarantee: 100% ZERO target-model precision loss.
//   - Greedy (T <= 0): exact argmax walk along verified tree -> 100% BIT-EXACT vs bare M=1.
//   - Stochastic (T > 0): exact reordered-CDF lossless tree sampling -> mathematically
//     identical marginal distribution p(x) (0.000 KL divergence) for ANY deterministic tree.
//
// Suffix automaton & Empirical-Bayes lookup prior table adapted from
// Splash (Apache-2.0, github.com/incoai/splash) / pico-thor-qwen4.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace muse {

inline constexpr int kMaxTreeNodes = 48; // supports B=16, 24, 32, 48 (bitmask fits uint64_t)
inline constexpr int kMaxTreeDepth = 31; // max continuation depth (<= 15 for DFlash-2, <= 31 for Suffix)
inline constexpr int kTreeDfDrafts = 15; // DFlash-2 predicts 15 draft positions per block
inline constexpr int kTreeDfTopK   = 16; // DFlash-2 selector top-K candidates per position

inline float  g_tree_gamma = 0.97f;
inline double g_tree_cal32 = 0.88;
inline double g_tree_cal48 = 0.44;

struct MuseTreePlan {
    int      n_nodes = 1;
    int32_t  tok[kMaxTreeNodes]       = {};
    int8_t   parent[kMaxTreeNodes]    = {}; // parent[0] = -1, 0 <= parent[i] < i
    int32_t  depth[kMaxTreeNodes]     = {}; // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint64_t anc_mask[kMaxTreeNodes]  = {}; // bit r set iff r is ancestor of i (including i)
    float    node_prob[kMaxTreeNodes] = {}; // joint acceptance probability from root
    int8_t   cand_idx[kMaxTreeNodes]  = {}; // DFlash-2 candidate slot 0..15 (-1 if root/suffix-only)
    uint8_t  src[kMaxTreeNodes]       = {}; // 0=root, 1=dflash, 2=suffix, 3=both
};

// ============================================================================
// 1. Pairwise-DDTree Builder from DFlash-2 Exact Neural Pairwise Markov Matrix
// ============================================================================
// Builds a strictly topologically sorted best-first tree (n_nodes <= max_nodes)
// from DFlash-2's exact candidate IDs [15, 16], depth-1 probs p0[16], and
// pairwise transition probs ptrans[14][16][16] (P(cand[e][c] | cand[e-1][p])).
inline void build_pairwise_ddtree(int32_t anchor_tok,
                                  const int32_t* cand_ids,  // [15 * 16]
                                  const float*   p0,        // [16]
                                  const float*   ptrans,    // [14 * 16 * 16]
                                  int max_nodes,
                                  int max_depth,
                                  MuseTreePlan& out) {
    out = MuseTreePlan{};
    max_nodes = std::max(1, std::min(max_nodes, kMaxTreeNodes));
    max_depth = std::max(1, std::min(max_depth, kTreeDfDrafts));

    out.n_nodes      = 1;
    out.tok[0]       = anchor_tok;
    out.parent[0]    = -1;
    out.depth[0]     = 0;
    out.anc_mask[0]  = 1ULL;
    out.node_prob[0] = 1.0f;
    out.cand_idx[0]  = -1;
    out.src[0]       = 0;

    if (max_nodes == 1 || !cand_ids || !p0 || !ptrans) return;

    struct FrontierItem {
        int8_t  parent;
        int8_t  depth;
        int8_t  cand_c;
        int32_t tok;
        float   prob;
    };
    std::array<FrontierItem, kMaxTreeNodes * kTreeDfTopK> frontier;
    int f_sz = 0;

    auto push_children = [&](int parent_idx, int child_depth, const float* probs, const int32_t* cids) {
        if (child_depth > max_depth) return;
        const float pp = out.node_prob[parent_idx] * ((child_depth >= 2) ? g_tree_gamma : 1.0f);
        for (int c = 0; c < kTreeDfTopK; ++c) {
            const float cp = probs[c];
            if (cp <= 1e-6f) continue;
            const float jp = pp * cp;
            if (f_sz < (int)frontier.size()) {
                frontier[f_sz++] = FrontierItem{
                    static_cast<int8_t>(parent_idx),
                    static_cast<int8_t>(child_depth),
                    static_cast<int8_t>(c),
                    cids[c],
                    jp
                };
            }
        }
    };

    push_children(0, 1, p0, cand_ids);

    while (out.n_nodes < max_nodes && f_sz > 0) {
        int best_k = -1;
        float best_p = -1.0f;
        for (int k = 0; k < f_sz; ++k) {
            if (frontier[k].prob > best_p) {
                best_p = frontier[k].prob;
                best_k = k;
            }
        }
        if (best_k < 0 || best_p <= 1e-6f) break;

        FrontierItem item = frontier[best_k];
        frontier[best_k] = frontier[--f_sz];

        // Deduplicate identical (parent, tok)
        bool dup = false;
        for (int i = item.parent + 1; i < out.n_nodes; ++i) {
            if (out.parent[i] == item.parent && out.tok[i] == item.tok) {
                if (item.prob > out.node_prob[i]) out.node_prob[i] = item.prob;
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const int idx = out.n_nodes++;
        out.tok[idx]       = item.tok;
        out.parent[idx]    = item.parent;
        out.depth[idx]     = item.depth;
        out.anc_mask[idx]  = out.anc_mask[item.parent] | (1ULL << idx);
        out.node_prob[idx] = std::clamp(item.prob, 0.0f, 1.0f);
        out.cand_idx[idx]  = item.cand_c;
        out.src[idx]       = 1;

        if (item.depth < max_depth && out.n_nodes < max_nodes) {
            const int e_next = item.depth; // 1..14 -> ptrans index (e_next - 1)
            const float* row_p = ptrans + ((e_next - 1) * kTreeDfTopK + item.cand_c) * kTreeDfTopK;
            const int32_t* row_c = cand_ids + e_next * kTreeDfTopK;
            push_children(idx, item.depth + 1, row_p, row_c);
        }
    }
}

// ============================================================================
// 2. Online Suffix Automaton + Empirical-Bayes Acceptance Prior
// ============================================================================
class SuffixLookupIndex {
public:
    static constexpr int kMinMatch       = 3;
    static constexpr int kMinFreqMatch2  = 3; // Splash-SAM: allow 2-token suffix when count >= 3 & P >= 0.75
    static constexpr int kMaxMatch       = 64;
    static constexpr int kMaxTokens      = 32768;
    static constexpr int kCompactTarget  = kMaxTokens - 4096; // 4K hysteresis avoids per-step SAM rebuilds past 32K
    static constexpr int kHeadKeep       = 8192; // Preserve system prompt + tool JSON schemas across 262K sessions!
    static constexpr int32_t kBreakSentinel = -2;

    struct Edge {
        int32_t tok;
        int32_t next;
        int32_t cnt;
        int32_t last_pos;
    };
    struct State {
        int32_t len;
        int32_t link;
        int32_t recent;
        int32_t total_out;
        int32_t k0, v0, c0, p0;
        int32_t k1, v1, c1, p1;
        int32_t ov_idx;
    };

    SuffixLookupIndex() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        overflow_edges_.clear();
        states_.push_back(State{0, -1, -1, 0, -1, -1, 0, -1, -1, -1, 0, -1, -1});
        last_        = 0;
        capped_      = 0;
        match_len_   = 0;
        match_end_   = 0;
        match_freq_  = 0;
        match_total_ = 0;
    }

    void init_from_prompt(const int32_t* toks, int n) {
        reset();
        if (!toks || n <= 0) return;
        if (n <= kMaxTokens) {
            tokens_.reserve(n + 256);
            states_.reserve((size_t)n * 2 + 512);
            for (int i = 0; i < n; ++i) {
                if (toks[i] == kBreakSentinel) append_break();
                else append_one(toks[i]);
            }
            return;
        }
        // Long prompt (> 32K): keep first kHeadKeep (system + tool defs) + sentinel + latest tail
        // with 4K hysteresis headroom (kCompactTarget) so subsequent appends do not rebuild every step!
        const int tail_n = kCompactTarget - kHeadKeep - 1;
        tokens_.reserve(kMaxTokens + 256);
        states_.reserve((size_t)kMaxTokens * 2 + 512);
        for (int i = 0; i < kHeadKeep; ++i) {
            if (toks[i] == kBreakSentinel) append_break();
            else append_one(toks[i]);
        }
        append_break();
        const int tail_start = n - tail_n;
        for (int i = tail_start; i < n; ++i) {
            if (toks[i] == kBreakSentinel) append_break();
            else append_one(toks[i]);
        }
    }

    void append(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        if ((int)tokens_.size() + n > kMaxTokens) {
            std::vector<int32_t> combined;
            const int target = kCompactTarget;
            combined.reserve(target);
            if ((int)tokens_.size() >= kHeadKeep && n < target - kHeadKeep - 1) {
                combined.insert(combined.end(), tokens_.begin(), tokens_.begin() + kHeadKeep);
                combined.push_back(kBreakSentinel);
                const int tail_cap = target - kHeadKeep - 1;
                const int take_old = std::max(0, std::min((int)tokens_.size() - kHeadKeep, tail_cap - n));
                if (take_old > 0) {
                    combined.insert(combined.end(), tokens_.end() - take_old, tokens_.end());
                }
                combined.insert(combined.end(), toks, toks + n);
            } else {
                const int take_new = std::min(n, target);
                const int take_old = std::min((int)tokens_.size(), target - take_new);
                if (take_old > 0) {
                    combined.insert(combined.end(), tokens_.end() - take_old, tokens_.end());
                }
                combined.insert(combined.end(), toks + (n - take_new), toks + n);
            }
            init_from_prompt(combined.data(), (int)combined.size());
            return;
        }
        for (int i = 0; i < n; ++i) append_one(toks[i]);
    }

    int match_len() const   { return match_len_; }
    int match_freq() const  { return match_freq_; }
    int match_total() const { return match_total_; }
    int size() const        { return (int)tokens_.size(); }

    // Fill up to max_count proposed continuation tokens AFTER the matched suffix occurrence.
    int proposals(int32_t* out_chain, int max_count) const {
        if (match_len_ <= 0 || !out_chain || max_count <= 0) return 0;
        const int begin = match_end_ + 1;
        const int total = (int)tokens_.size();
        if (begin < 0 || begin >= total) return 0;
        const int lim = std::min(max_count, total - begin);
        int cnt = 0;
        for (int i = 0; i < lim; ++i) {
            if (tokens_[begin + i] < 0) break;
            out_chain[cnt++] = tokens_[begin + i];
        }
        return cnt;
    }

    // Read-only O(1) Depth-1 Lookahead SAM Probe:
    // Checks if appending DFlash-2 depth-1 candidate `next_tok` to the current suffix
    // matches a >=3-token historical pattern in SuffixLookupIndex (without mutating state!),
    // returning up to `max_count` continuation tokens AFTER `next_tok`!
    int probe_after_one(int32_t next_tok, int32_t* out_chain, int max_count,
                        int& out_mlen, int& out_freq, int& out_tot) const {
        out_mlen = 0; out_freq = 0; out_tot = 0;
        if (next_tok < 0 || !out_chain || max_count <= 0 || states_.empty()) return 0;
        int32_t st = capped_;
        while (st >= 0 && find_edge(st, next_tok) < 0) {
            st = states_[st].link;
        }
        if (st < 0) return 0;
        const int32_t nxt  = find_edge(st, next_tok);
        const int32_t mlen = std::min<int32_t>(kMaxMatch, states_[st].len + 1);
        if (nxt < 0 || mlen < kMinMatch) return 0;

        int32_t best_pos = -1, tot = 0;
        const int32_t best_c = best_out_continuation(nxt, best_pos, tot);
        int32_t end_pos = -1;
        if (best_c >= 2 && best_pos >= 0) {
            end_pos  = best_pos;
            out_freq = best_c;
            out_tot  = tot;
        } else if (mlen >= 4 && states_[nxt].recent >= 0 && states_[nxt].recent + 1 < (int32_t)tokens_.size()) {
            end_pos  = states_[nxt].recent;
            out_freq = std::max<int32_t>(1, best_c);
            out_tot  = std::max<int32_t>(1, tot);
        } else {
            return 0;
        }

        const int begin = end_pos + 1;
        const int total = (int)tokens_.size();
        if (begin < 0 || begin >= total) return 0;
        const int lim = std::min(max_count, total - begin);
        int cnt = 0;
        for (int i = 0; i < lim; ++i) {
            if (tokens_[begin + i] < 0) break;
            out_chain[cnt++] = tokens_[begin + i];
        }
        if (cnt <= 0) return 0;
        out_mlen = mlen;
        return cnt;
    }

private:
    int32_t find_edge(int32_t st, int32_t tok) const {
        const State& s = states_[st];
        if (s.k0 == tok) return s.v0;
        if (s.k1 == tok) return s.v1;
        if (s.ov_idx >= 0) {
            for (const Edge& e : overflow_edges_[s.ov_idx]) {
                if (e.tok == tok) return e.next;
            }
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t nxt) {
        State& s = states_[st];
        if (s.k0 == tok) { s.v0 = nxt; return; }
        if (s.k0 == -1)  { s.k0 = tok; s.v0 = nxt; s.c0 = 0; s.p0 = -1; return; }
        if (s.k1 == tok) { s.v1 = nxt; return; }
        if (s.k1 == -1)  { s.k1 = tok; s.v1 = nxt; s.c1 = 0; s.p1 = -1; return; }
        if (s.ov_idx < 0) {
            s.ov_idx = (int32_t)overflow_edges_.size();
            overflow_edges_.emplace_back();
            overflow_edges_.back().reserve(4);
            overflow_edges_.back().push_back(Edge{tok, nxt, 0, -1});
            return;
        }
        auto& vec = overflow_edges_[s.ov_idx];
        for (Edge& e : vec) {
            if (e.tok == tok) { e.next = nxt; return; }
        }
        vec.push_back(Edge{tok, nxt, 0, -1});
    }

    // Record observed continuation `tok` immediately following suffix state `st` ending at `prev_pos`
    void record_out_freq(int32_t st, int32_t tok, int32_t prev_pos) {
        State& s = states_[st];
        if (s.k0 == tok) { ++s.c0; s.p0 = prev_pos; ++s.total_out; return; }
        if (s.k1 == tok) { ++s.c1; s.p1 = prev_pos; ++s.total_out; return; }
        if (s.ov_idx >= 0) {
            for (Edge& e : overflow_edges_[s.ov_idx]) {
                if (e.tok == tok) { ++e.cnt; e.last_pos = prev_pos; ++s.total_out; return; }
            }
        }
    }

    // Query dominant outgoing continuation from state `st` (returns best_cnt, sets best_prev_pos & total)
    int32_t best_out_continuation(int32_t st, int32_t& best_prev_pos, int32_t& total_out) const {
        const State& s = states_[st];
        total_out = s.total_out;
        int32_t best_c = 0;
        int32_t best_p = -1;
        auto consider = [&](int32_t k, int32_t c, int32_t p) {
            if (k >= 0 && c > 0 && p >= 0) {
                if (c > best_c || (c == best_c && p > best_p)) {
                    best_c = c;
                    best_p = p;
                }
            }
        };
        consider(s.k0, s.c0, s.p0);
        consider(s.k1, s.c1, s.p1);
        if (s.ov_idx >= 0) {
            for (const Edge& e : overflow_edges_[s.ov_idx]) {
                consider(e.tok, e.cnt, e.last_pos);
            }
        }
        best_prev_pos = best_p;
        return best_c;
    }

    void append_break() {
        append_one(kBreakSentinel);
        capped_      = 0;
        match_len_   = 0;
        match_end_   = 0;
        match_freq_  = 0;
        match_total_ = 0;
    }

    void append_one(int32_t tok) {
        const int32_t pos = (int32_t)tokens_.size();
        const int32_t prev_capped = capped_;
        tokens_.push_back(tok);

        const int32_t cur = (int32_t)states_.size();
        states_.push_back(State{states_[last_].len + 1, 0, pos, 0, -1, -1, 0, -1, -1, -1, 0, -1, -1});

        int32_t st = last_;
        while (st != -1 && find_edge(st, tok) < 0) {
            set_edge(st, tok, cur);
            st = states_[st].link;
        }
        if (st != -1) {
            const int32_t nxt = find_edge(st, tok);
            if (states_[st].len + 1 == states_[nxt].len) {
                states_[cur].link = nxt;
            } else {
                const int32_t clone = (int32_t)states_.size();
                State c = states_[nxt];
                c.len = states_[st].len + 1;
                if (c.ov_idx >= 0) {
                    const int32_t new_ov = (int32_t)overflow_edges_.size();
                    auto ov_copy = overflow_edges_[c.ov_idx];
                    overflow_edges_.push_back(std::move(ov_copy));
                    c.ov_idx = new_ov;
                }
                states_.push_back(c);
                while (st != -1 && find_edge(st, tok) == nxt) {
                    set_edge(st, tok, clone);
                    st = states_[st].link;
                }
                states_[nxt].link = clone;
                states_[cur].link = clone;
            }
        }
        last_ = cur;

        // Splash-SAM online transition frequency update for suffixes ending at pos - 1 (len >= 2)
        if (pos > 0) {
            int32_t fw = prev_capped;
            while (fw >= 0 && states_[fw].len >= 2) {
                record_out_freq(fw, tok, pos - 1);
                fw = states_[fw].link;
            }
        }

        if (pos < kMaxMatch) {
            capped_ = cur;
        } else {
            int32_t held = prev_capped;
            while (states_[held].link >= 0 && states_[states_[held].link].len >= kMaxMatch) {
                held = states_[held].link;
            }
            if (states_[held].link >= 0 && states_[states_[held].link].len == kMaxMatch - 1) {
                held = states_[held].link;
            }
            const int32_t e = find_edge(held, tok);
            capped_ = (e >= 0) ? e : cur;
        }

        const int32_t rep  = states_[cur].link;
        const int32_t rlen = (rep >= 0) ? states_[rep].len : 0;
        match_freq_  = 0;
        match_total_ = 0;
        if (rlen >= kMinMatch) {
            match_len_ = (rlen > kMaxMatch) ? kMaxMatch : rlen;
            const int32_t src_st = (rlen > kMaxMatch) ? capped_ : rep;
            int32_t best_pos = -1, tot = 0;
            const int32_t best_c = best_out_continuation(src_st, best_pos, tot);
            if (best_c >= 2 && best_pos >= 0) {
                // Frequency-dominant occurrence wins over a noisy one-off recent collision!
                match_end_   = best_pos;
                match_freq_  = best_c;
                match_total_ = tot;
            } else {
                match_end_   = states_[src_st].recent;
                match_freq_  = std::max<int32_t>(1, best_c);
                match_total_ = std::max<int32_t>(1, tot);
            }
        } else if (rlen == 2) {
            // Splash-SAM high-confidence 2-token suffix trigger (cnt >= 3 and P >= 0.75, or exact 2/2 unambiguous match!)
            int32_t best_pos = -1, tot = 0;
            const int32_t best_c = best_out_continuation(rep, best_pos, tot);
            if (best_pos >= 0 && ((best_c >= kMinFreqMatch2 && best_c * 4 >= tot * 3) || (best_c == 2 && tot == 2))) {
                match_len_   = 2;
                match_end_   = best_pos;
                match_freq_  = best_c;
                match_total_ = tot;
            } else {
                match_len_ = 0;
                match_end_ = 0;
            }
        } else {
            match_len_ = 0;
            match_end_ = 0;
        }

        int32_t walk = capped_;
        while (walk >= 0 && states_[walk].len >= 2) {
            states_[walk].recent = pos;
            walk = states_[walk].link;
        }
    }

    std::vector<int32_t>           tokens_;
    std::vector<State>             states_;
    std::vector<std::vector<Edge>> overflow_edges_;
    int32_t last_        = 0;
    int32_t capped_      = 0;
    int32_t match_len_   = 0;
    int32_t match_end_   = 0;
    int32_t match_freq_  = 0;
    int32_t match_total_ = 0;
};

struct LookupAcceptanceModel {
    static constexpr float kPriorLabels = 4.0f;
    static constexpr float kHalfLife    = 4096.0f;

    static constexpr float kPrior[6][6][4] = {
        { {0.966f, 0.214f, 0.125f, 0.648f}, {0.973f, 0.307f, 0.232f, 0.709f},
          {0.980f, 0.516f, 0.559f, 0.787f}, {0.979f, 0.652f, 0.732f, 0.830f},
          {0.973f, 0.569f, 0.551f, 0.856f}, {0.979f, 0.634f, 0.617f, 0.911f} },
        { {0.975f, 0.249f, 0.153f, 0.749f}, {0.980f, 0.349f, 0.276f, 0.798f},
          {0.985f, 0.564f, 0.614f, 0.857f}, {0.984f, 0.694f, 0.775f, 0.888f},
          {0.980f, 0.616f, 0.607f, 0.906f}, {0.984f, 0.678f, 0.670f, 0.943f} },
        { {0.981f, 0.307f, 0.163f, 0.812f}, {0.985f, 0.419f, 0.292f, 0.851f},
          {0.989f, 0.634f, 0.633f, 0.897f}, {0.988f, 0.753f, 0.789f, 0.920f},
          {0.985f, 0.682f, 0.626f, 0.933f}, {0.989f, 0.738f, 0.688f, 0.960f} },
        { {0.987f, 0.327f, 0.220f, 0.867f}, {0.990f, 0.441f, 0.374f, 0.896f},
          {0.992f, 0.655f, 0.714f, 0.929f}, {0.992f, 0.770f, 0.844f, 0.946f},
          {0.990f, 0.702f, 0.708f, 0.955f}, {0.992f, 0.756f, 0.761f, 0.973f} },
        { {0.995f, 0.648f, 0.439f, 0.935f}, {0.996f, 0.750f, 0.624f, 0.950f},
          {0.997f, 0.878f, 0.874f, 0.967f}, {0.997f, 0.927f, 0.937f, 0.975f},
          {0.996f, 0.899f, 0.871f, 0.979f}, {0.997f, 0.921f, 0.898f, 0.988f} },
        { {0.999f, 0.955f, 0.859f, 0.993f}, {1.000f, 0.972f, 0.928f, 0.995f},
          {1.000f, 0.988f, 0.982f, 0.997f}, {1.000f, 0.993f, 0.992f, 0.997f},
          {1.000f, 0.990f, 0.981f, 0.998f}, {1.000f, 0.993f, 0.986f, 0.999f} },
    };

    float accepted[6][6][4] = {};
    float labels[6][6][4]   = {};

    void reset() {
        std::memset(accepted, 0, sizeof(accepted));
        std::memset(labels, 0, sizeof(labels));
    }

    static int bit_len(int x) { int b = 0; while (x > 0) { x >>= 1; ++b; } return b; }
    static int length_bucket(int len) { return std::max(0, std::min(5, bit_len(len) - 2)); }
    static int depth_bucket(int d)    { return std::max(0, std::min(5, bit_len(d))); }

    float rate(int match_len, int depth, int agreement) const {
        const int lb = length_bucket(match_len);
        const int db = depth_bucket(depth);
        const int ag = std::max(0, std::min(3, agreement));
        return (accepted[lb][db][ag] + kPriorLabels * kPrior[lb][db][ag]) /
               (labels[lb][db][ag] + kPriorLabels);
    }

    void observe(int match_len, const uint8_t* agreements, int chain_len, int n_chain_accepted) {
        if (match_len < 2 || !agreements || chain_len <= 0) return;
        const int lb = length_bucket(match_len);
        const int count = std::min(n_chain_accepted + 1, chain_len);
        const float decay = std::pow(2.0f, -(float)count / kHalfLife);
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 4; ++k) {
                    accepted[i][j][k] *= decay;
                    labels[i][j][k]   *= decay;
                }
        for (int d = 0; d < count; ++d) {
            const int db = depth_bucket(d);
            const int ag = std::min<int>(3, agreements[d]);
            const float val = (d < n_chain_accepted) ? 1.0f : 0.0f;
            accepted[lb][db][ag] += val;
            labels[lb][db][ag]   += 1.0f;
            if (ag != 3) {
                accepted[lb][db][3] += val;
                labels[lb][db][3]   += 1.0f;
            }
        }
    }
};

struct LookupTraceMeta {
    bool    active    = false;
    int     match_len = 0;
    int     chain_len = 0;
    int32_t chain[kMaxTreeDepth] = {};
    uint8_t agree[kMaxTreeDepth] = {};
};

// Best-first fusion of Pairwise-DDTree (df_in) and Suffix Automaton continuation chain.
// Preserves strict topological order, valid anc_mask, zero duplicate (parent, tok), and
// best-first probability order so any prefix [0..N-1] is itself an optimal valid subtree!
inline void fuse_suffix_into_muse_tree(const MuseTreePlan& df_in,
                                       const SuffixLookupIndex& lookup,
                                       const LookupAcceptanceModel& model,
                                       int max_nodes,
                                       int max_depth,
                                       MuseTreePlan& out,
                                       LookupTraceMeta& trace_out) {
    trace_out = LookupTraceMeta{};
    max_nodes = std::max(1, std::min(max_nodes, kMaxTreeNodes));
    max_depth = std::max(1, std::min(max_depth, kMaxTreeDepth));

    const int mlen = lookup.match_len();
    int32_t chain[kMaxTreeDepth] = {};
    const int clen = (mlen >= 2)
                     ? lookup.proposals(chain, std::min(max_depth, kMaxTreeDepth))
                     : 0;

    // Depth-1 Lookahead SAM Grafting: probe top-4 DFlash-2 depth-1 children of root!
    struct D1Graft {
        int32_t d1_tok   = -1;
        float   d1_prob  = 0.0f;
        int     clen     = 0;
        int32_t chain[12]= {};
        float   joint[12]= {};
    };
    D1Graft grafts[4];
    int n_grafts = 0;
    if (max_depth >= 2 && df_in.n_nodes > 1) {
        int probed = 0;
        for (int i = 1; i < df_in.n_nodes && probed < 4; ++i) {
            if (df_in.parent[i] != 0) continue;
            ++probed;
            const int32_t d1_tok = df_in.tok[i];
            // Skip if identical to Depth-0 SAM chain[0] (already covered by primary chain)
            if (clen > 0 && chain[0] == d1_tok) continue;
            int g_mlen = 0, g_freq = 0, g_tot = 0;
            int32_t g_chain[12] = {};
            const int lim_d1 = std::min(12, max_depth - 1);
            const int g_clen = lookup.probe_after_one(d1_tok, g_chain, lim_d1, g_mlen, g_freq, g_tot);
            if (g_clen <= 0 || (g_mlen < 4 && g_freq < 3)) continue;

            D1Graft& g = grafts[n_grafts++];
            g.d1_tok  = d1_tok;
            g.d1_prob = std::clamp(df_in.node_prob[i], 0.0f, 1.0f);
            g.clen    = g_clen;
            const float fp = (g_freq >= 2 && g_tot > 0) ? ((float)g_freq + 1.0f) / ((float)g_tot + 2.0f) : 0.0f;
            float cp = g.d1_prob;
            for (int d = 0; d < g_clen; ++d) {
                g.chain[d] = g_chain[d];
                float r = model.rate(g_mlen, d, 3);
                if (d == 0 && fp > 0.0f) r = std::max(r, 0.5f * r + 0.5f * fp);
                cp *= std::clamp(r, 0.0f, 1.0f);
                g.joint[d] = cp;
            }
        }
    }

    if (clen <= 0 && n_grafts == 0) {
        out = df_in;
        out.n_nodes = std::min(df_in.n_nodes, max_nodes);
        return;
    }

    // Empirical-Bayes frequency prior from Splash-SAM outgoing count (c + 1) / (total + 2)
    const float freq_prior = (clen > 0 && lookup.match_freq() >= 2 && lookup.match_total() > 0)
        ? ((float)lookup.match_freq() + 1.0f) / ((float)lookup.match_total() + 2.0f)
        : 0.0f;

    // Classify agreement of each lookup token against DFlash-2 tree along matching prefix
    uint8_t agreements[kMaxTreeDepth] = {};
    float   chain_joint[kMaxTreeDepth] = {};
    int     df_cur = 0;
    float   cum_p  = 1.0f;
    for (int d = 0; d < clen; ++d) {
        uint8_t ag = 3;
        float top1_p = 0.0f;
        int next_df = -1;
        if (d < kTreeDfDrafts && df_cur >= 0) {
            int first_child = -1;
            float best_cp = -1.0f;
            float parent_p = std::max(df_in.node_prob[df_cur], 1e-6f);
            for (int i = df_cur + 1; i < df_in.n_nodes; ++i) {
                if (df_in.parent[i] == df_cur) {
                    const float cp = std::clamp(df_in.node_prob[i] / parent_p, 0.0f, 1.0f);
                    if (cp > best_cp) { best_cp = cp; first_child = i; }
                    if (df_in.tok[i] == chain[d]) next_df = i;
                }
            }
            if (first_child >= 0) {
                top1_p = best_cp;
                if (next_df == first_child) ag = 0;
                else if (next_df >= 0)      ag = 1;
                else                        ag = 2;
            }
        }
        agreements[d] = ag;
        float r = model.rate(mlen, d, ag);
        if (d == 0 && freq_prior > 0.0f) {
            r = std::max(r, 0.5f * r + 0.5f * freq_prior);
        }
        if (ag != 3 && mlen >= 8) {
            const float r_unk = model.rate(mlen, d, 3);
            r = std::max(r, r_unk * (1.0f - top1_p));
        }
        cum_p *= std::clamp(r, 0.0f, 1.0f);
        chain_joint[d] = cum_p;
        df_cur = next_df;
    }

    if (clen > 0) {
        trace_out.active    = true;
        trace_out.match_len = mlen;
        trace_out.chain_len = clen;
        for (int d = 0; d < clen; ++d) {
            trace_out.chain[d] = chain[d];
            trace_out.agree[d] = agreements[d];
        }
    }

    out = MuseTreePlan{};
    out.n_nodes      = 1;
    out.tok[0]       = df_in.tok[0];
    out.parent[0]    = -1;
    out.depth[0]     = 0;
    out.anc_mask[0]  = 1ULL;
    out.node_prob[0] = 1.0f;
    out.cand_idx[0]  = -1;
    out.src[0]       = 0;

    int8_t df_to_out[kMaxTreeNodes];
    for (int i = 0; i < kMaxTreeNodes; ++i) df_to_out[i] = -1;
    df_to_out[0] = 0;

    int8_t chain_to_out[kMaxTreeDepth + 1];
    for (int i = 0; i <= kMaxTreeDepth; ++i) chain_to_out[i] = -1;
    chain_to_out[0] = 0;
    int next_chain_d = 0;

    int8_t graft_to_out[4][13];
    int    next_graft_d[4] = {0, 0, 0, 0};
    for (int g = 0; g < 4; ++g)
        for (int j = 0; j < 13; ++j) graft_to_out[g][j] = -1;

    auto find_child = [&](int out_parent, int32_t tok) -> int {
        for (int i = out_parent + 1; i < out.n_nodes; ++i) {
            if (out.parent[i] == out_parent && out.tok[i] == tok) return i;
        }
        return -1;
    };

    while (out.n_nodes < max_nodes) {
        // Bind any newly materialized root child to matching Depth-1 SAM graft
        for (int g = 0; g < n_grafts; ++g) {
            if (graft_to_out[g][0] < 0) {
                const int d1_node = find_child(0, grafts[g].d1_tok);
                if (d1_node >= 0) graft_to_out[g][0] = static_cast<int8_t>(d1_node);
            }
        }

        int   best_df_i = -1;
        float best_df_p = -1.0f;
        for (int i = 1; i < df_in.n_nodes; ++i) {
            if (df_to_out[i] >= 0) continue;
            const int dp = df_in.parent[i];
            if (dp < 0 || df_to_out[dp] < 0) continue;
            if (df_in.depth[i] > max_depth) continue;
            const float p = std::clamp(df_in.node_prob[i], 0.0f, 1.0f);
            if (p > best_df_p) { best_df_p = p; best_df_i = i; }
        }

        float chain_p = -1.0f;
        int   chain_parent_out = -1;
        while (next_chain_d < clen && next_chain_d < max_depth) {
            const int cp = chain_to_out[next_chain_d];
            if (cp < 0) break;
            const int existing = find_child(cp, chain[next_chain_d]);
            if (existing >= 0) {
                out.node_prob[existing] = std::max(out.node_prob[existing], chain_joint[next_chain_d]);
                out.src[existing] |= 2;
                chain_to_out[next_chain_d + 1] = static_cast<int8_t>(existing);
                ++next_chain_d;
                continue;
            }
            chain_parent_out = cp;
            chain_p = chain_joint[next_chain_d];
            break;
        }

        int   best_g = -1;
        float best_gp = -1.0f;
        int   best_g_parent = -1;
        for (int g = 0; g < n_grafts; ++g) {
            int& gd = next_graft_d[g];
            while (gd < grafts[g].clen && (gd + 2) <= max_depth) {
                const int gp = graft_to_out[g][gd];
                if (gp < 0) break;
                const int existing = find_child(gp, grafts[g].chain[gd]);
                if (existing >= 0) {
                    out.node_prob[existing] = std::max(out.node_prob[existing], grafts[g].joint[gd]);
                    out.src[existing] |= 2;
                    graft_to_out[g][gd + 1] = static_cast<int8_t>(existing);
                    ++gd;
                    continue;
                }
                if (grafts[g].joint[gd] > best_gp) {
                    best_gp       = grafts[g].joint[gd];
                    best_g        = g;
                    best_g_parent = gp;
                }
                break;
            }
        }

        if (best_df_i < 0 && chain_parent_out < 0 && best_g < 0) break;

        const bool allow_graft = (best_g >= 0) && (out.n_nodes >= 12 || (best_df_i < 0 && chain_parent_out < 0));
        const float eff_gp = allow_graft ? best_gp : -1.0f;

        if (chain_parent_out >= 0 && chain_p >= best_df_p && chain_p >= eff_gp) {
            const int32_t tok = chain[next_chain_d];
            const int idx = out.n_nodes++;
            out.tok[idx]       = tok;
            out.parent[idx]    = static_cast<int8_t>(chain_parent_out);
            out.depth[idx]     = next_chain_d + 1;
            out.anc_mask[idx]  = out.anc_mask[chain_parent_out] | (1ULL << idx);
            out.node_prob[idx] = chain_p;
            out.cand_idx[idx]  = -1;
            out.src[idx]       = 2;
            chain_to_out[next_chain_d + 1] = static_cast<int8_t>(idx);
            for (int i = 1; i < df_in.n_nodes; ++i) {
                if (df_to_out[i] < 0 && df_in.parent[i] >= 0 &&
                    df_to_out[df_in.parent[i]] == chain_parent_out && df_in.tok[i] == tok) {
                    df_to_out[i] = static_cast<int8_t>(idx);
                    out.node_prob[idx] = std::max(out.node_prob[idx], std::clamp(df_in.node_prob[i], 0.0f, 1.0f));
                    out.src[idx] |= 1;
                }
            }
            ++next_chain_d;
        } else if (allow_graft && best_gp >= best_df_p) {
            const int gd = next_graft_d[best_g];
            const int32_t tok = grafts[best_g].chain[gd];
            const int idx = out.n_nodes++;
            out.tok[idx]       = tok;
            out.parent[idx]    = static_cast<int8_t>(best_g_parent);
            out.depth[idx]     = out.depth[best_g_parent] + 1;
            out.anc_mask[idx]  = out.anc_mask[best_g_parent] | (1ULL << idx);
            out.node_prob[idx] = best_gp;
            out.cand_idx[idx]  = -1;
            out.src[idx]       = 2;
            graft_to_out[best_g][gd + 1] = static_cast<int8_t>(idx);
            for (int i = 1; i < df_in.n_nodes; ++i) {
                if (df_to_out[i] < 0 && df_in.parent[i] >= 0 &&
                    df_to_out[df_in.parent[i]] == best_g_parent && df_in.tok[i] == tok) {
                    df_to_out[i] = static_cast<int8_t>(idx);
                    out.node_prob[idx] = std::max(out.node_prob[idx], std::clamp(df_in.node_prob[i], 0.0f, 1.0f));
                    out.src[idx] |= 1;
                }
            }
            ++next_graft_d[best_g];
        } else if (best_df_i >= 0) {
            const int op = df_to_out[df_in.parent[best_df_i]];
            const int existing = find_child(op, df_in.tok[best_df_i]);
            if (existing >= 0) {
                df_to_out[best_df_i] = static_cast<int8_t>(existing);
                out.node_prob[existing] = std::max(out.node_prob[existing], best_df_p);
            } else {
                const int idx = out.n_nodes++;
                out.tok[idx]       = df_in.tok[best_df_i];
                out.parent[idx]    = static_cast<int8_t>(op);
                out.depth[idx]     = out.depth[op] + 1;
                out.anc_mask[idx]  = out.anc_mask[op] | (1ULL << idx);
                out.node_prob[idx] = best_df_p;
                out.cand_idx[idx]  = df_in.cand_idx[best_df_i];
                out.src[idx]       = 1;
                df_to_out[best_df_i] = static_cast<int8_t>(idx);
            }
        } else {
            break;
        }
    }
}

// ============================================================================
// 3. Per-Step Dynamic Tree Width Selector (N* in {16, 32, 48})
// ============================================================================
// Picks between B=16, B=32, and B=48 persistent CUDA Graphs maximizing E[tokens(B)] / cost_ms(B).
// Neural DFlash-2 top-16 softmax probabilities overestimate outer-branch (i>=16) target acceptance
// slightly due to finite top-16 support, so pure neural outer nodes use 0.65 calibration factor
// while Empirical-Bayes Suffix Automaton nodes (src & 2) use 1.00.
inline int pick_muse_tree_width(const MuseTreePlan& plan,
                                int max_n,
                                float cost16_ms = 78.0f,
                                float cost32_ms = 86.0f,
                                float cost48_ms = 91.3f) {
    if (max_n <= 16 || plan.n_nodes <= 16) return 16;
    auto cal_p = [&](int i) -> double {
        const double p = std::clamp((double)plan.node_prob[i], 0.0, 1.0);
        if (i < 16 || (plan.src[i] & 2) != 0) return p;
        return (i < 32) ? (g_tree_cal32 * p) : (g_tree_cal48 * p);
    };
    double e16 = 1.0;
    for (int i = 1; i < 16 && i < plan.n_nodes; ++i) e16 += cal_p(i);

    int    best_b    = 16;
    double best_rate = e16 / std::max((double)cost16_ms, 1.0);

    double e32 = e16;
    const int lim32 = std::min(plan.n_nodes, std::min(max_n, 32));
    for (int i = 16; i < lim32; ++i) e32 += cal_p(i);
    const double r32 = e32 / std::max((double)cost32_ms, 1.0);
    if (r32 > best_rate) {
        best_rate = r32;
        best_b    = 32;
    }

    if (max_n >= 48 && plan.n_nodes > 32) {
        double e48 = e32;
        const int lim48 = std::min(plan.n_nodes, std::min(max_n, 48));
        for (int i = 32; i < lim48; ++i) e48 += cal_p(i);
        const double r48 = e48 / std::max((double)cost48_ms, 1.0);
        if (r48 > best_rate) {
            best_rate = r48;
            best_b    = 48;
        }
    }
    return best_b;
}

// ============================================================================
// 4. Lossless Tree Verification (Greedy 100% Bit-Exact & Stochastic Exact CDF)
// ============================================================================
struct TreeVerifyResult {
    int     n_accept = 0;                  // accepted draft count (excluding root anchor)
    int32_t accept_nodes[kMaxTreeNodes] = {}; // [0..n_accept]: accept_nodes[0]=0, then accepted tree indices
    int32_t accept_toks[kMaxTreeNodes]  = {}; // [0..n_accept-1]: accepted draft tokens
    int32_t bonus_tok = 0;                 // next token sampled from target at accept_nodes[n_accept]
};

inline TreeVerifyResult verify_tree_greedy(const MuseTreePlan& plan,
                                           int active_n,
                                           const int32_t* argmax_ids) {
    TreeVerifyResult res{};
    res.accept_nodes[0] = 0;
    int cur = 0;
    while (true) {
        const int32_t t_tok = argmax_ids[cur];
        int match = -1;
        for (int i = cur + 1; i < active_n; ++i) {
            if (plan.parent[i] == cur && plan.tok[i] == t_tok) {
                match = i;
                break;
            }
        }
        if (match >= 0) {
            res.accept_toks[res.n_accept] = t_tok;
            ++res.n_accept;
            res.accept_nodes[res.n_accept] = match;
            cur = match;
        } else {
            res.bonus_tok = t_tok;
            break;
        }
    }
    return res;
}

// Exact Reordered-CDF Lossless Tree Sampling:
// For ANY deterministic tree topology (Pairwise-DDTree + Suffix Automaton), given exact
// target probability vector p(0..V-1) for node `cur`, puts distinct children {t_1..t_k}
// first in the inverse-CDF interval [0, 1):
//   - P(accept child j) = p(t_j)  (total accept prob = sum_j p(t_j), optimal coupling!)
//   - P(emit bonus x not in children) = p(x)
// Mathematically 100.000% identical to drawing directly from p(.).
inline TreeVerifyResult verify_tree_stochastic(
    const MuseTreePlan& plan,
    int active_n,
    int vocab_size,
    const std::function<void(int node_idx, std::vector<float>& probs)>& get_target_probs,
    const std::function<float()>& next_u01,
    std::vector<float>& probs_buf) {

    TreeVerifyResult res{};
    res.accept_nodes[0] = 0;
    int cur = 0;
    int children[kMaxTreeNodes];

    while (true) {
        get_target_probs(cur, probs_buf);

        int n_ch = 0;
        for (int i = cur + 1; i < active_n; ++i) {
            if (plan.parent[i] == cur) children[n_ch++] = i;
        }

        const double u = static_cast<double>(next_u01());
        double cdf = 0.0;
        int matched = -1;
        for (int j = 0; j < n_ch; ++j) {
            const int cid = children[j];
            const int32_t tok = plan.tok[cid];
            const double pv = (tok >= 0 && tok < vocab_size) ? (double)probs_buf[tok] : 0.0;
            cdf += pv;
            if (u < cdf) {
                matched = cid;
                break;
            }
        }

        if (matched >= 0) {
            res.accept_toks[res.n_accept] = plan.tok[matched];
            ++res.n_accept;
            res.accept_nodes[res.n_accept] = matched;
            cur = matched;
            continue;
        }

        // Rejected all children: continue the EXACT same inverse-CDF walk over V \ children!
        for (int j = 0; j < n_ch; ++j) {
            const int32_t tok = plan.tok[children[j]];
            if (tok >= 0 && tok < vocab_size) probs_buf[tok] = 0.0f;
        }
        int32_t pick = -1;
        int32_t last_nz = 0;
        for (int32_t v = 0; v < vocab_size; ++v) {
            const float pv = probs_buf[v];
            if (pv > 0.0f) {
                last_nz = v;
                cdf += (double)pv;
                if (u < cdf) { pick = v; break; }
            }
        }
        if (pick < 0) {
            // Floating-point tail safety: if all prob mass sat in children (sum==1.0 and u>=1-eps)
            if (n_ch > 0 && last_nz == 0 && probs_buf[0] <= 0.0f) {
                res.bonus_tok = plan.tok[children[n_ch - 1]];
            } else {
                res.bonus_tok = last_nz;
            }
        } else {
            res.bonus_tok = pick;
        }
        break;
    }
    return res;
}

// Sparse Top-K (K <= 256) zero-stall exact target distribution (sorted by ascending token id!)
struct SparseProbDist {
    static constexpr int kMaxK = 256;
    int     n = 0;
    int32_t id[kMaxK];
    float   p[kMaxK];

    float lookup(int32_t tok) const {
        int lo = 0, hi = n - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            int32_t mid_id = id[mid];
            if (mid_id == tok) return p[mid];
            if (mid_id < tok) lo = mid + 1;
            else hi = mid - 1;
        }
        return 0.0f;
    }
};

// Mathematically 100.000% identical to verify_tree_stochastic over full [kVocab] when support <= 256!
inline TreeVerifyResult verify_tree_stochastic_sparse(
    const MuseTreePlan& plan,
    int active_n,
    const std::function<void(int node_idx, SparseProbDist& dist)>& get_sparse_probs,
    const std::function<float()>& next_u01) {

    TreeVerifyResult res{};
    res.accept_nodes[0] = 0;
    int cur = 0;
    int children[kMaxTreeNodes];
    SparseProbDist dist;

    while (true) {
        get_sparse_probs(cur, dist);

        int n_ch = 0;
        for (int i = cur + 1; i < active_n; ++i) {
            if (plan.parent[i] == cur) children[n_ch++] = i;
        }

        const double u = static_cast<double>(next_u01());
        double cdf = 0.0;
        int matched = -1;
        for (int j = 0; j < n_ch; ++j) {
            const int cid = children[j];
            const double pv = static_cast<double>(dist.lookup(plan.tok[cid]));
            cdf += pv;
            if (u < cdf) {
                matched = cid;
                break;
            }
        }

        if (matched >= 0) {
            res.accept_toks[res.n_accept] = plan.tok[matched];
            ++res.n_accept;
            res.accept_nodes[res.n_accept] = matched;
            cur = matched;
            continue;
        }

        // Zero out children in ascending-id sparse support and continue exact inverse-CDF walk!
        for (int j = 0; j < n_ch; ++j) {
            const int32_t ctok = plan.tok[children[j]];
            for (int i = 0; i < dist.n; ++i) {
                if (dist.id[i] == ctok) { dist.p[i] = 0.0f; break; }
            }
        }
        int32_t pick = -1;
        int32_t last_nz = -1;
        for (int i = 0; i < dist.n; ++i) {
            const float pv = dist.p[i];
            if (pv > 0.0f) {
                last_nz = dist.id[i];
                cdf += static_cast<double>(pv);
                if (u < cdf) { pick = dist.id[i]; break; }
            }
        }
        if (pick < 0) {
            if (last_nz >= 0) res.bonus_tok = last_nz;
            else if (n_ch > 0) res.bonus_tok = plan.tok[children[n_ch - 1]];
            else res.bonus_tok = (dist.n > 0) ? dist.id[0] : 0;
        } else {
            res.bonus_tok = pick;
        }
        break;
    }
    return res;
}

} // namespace muse
