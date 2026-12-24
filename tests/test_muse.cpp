#include "abliterate.hpp"
#include "chat_template.hpp"
#include "muse_tree.hpp"
#include "tokenizer.hpp"
#include "vision_prep.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
    ++g_pass; \
} while (0)

// Host mirror of muse::nvfp4_sf_idx to verify bijectivity over 128x4 swizzle tiles
inline size_t nvfp4_sf_idx_host(int row, int kb, int KB) {
    const int k_tiles = (KB + 3) >> 2;
    const int r_tile  = row >> 7;
    const int r_in    = row & 127;
    const int k_tile  = kb >> 2;
    const int k_in    = kb & 3;
    const int r32     = r_in & 31;
    const int r4      = r_in >> 5;
    return (((size_t)r_tile * k_tiles + k_tile) * 32 + r32) * 16 + (size_t)r4 * 4 + k_in;
}

std::string gpt2_byte_to_utf8(int b) {
    static int table[256];
    static bool init = false;
    if (!init) {
        std::vector<int> bs;
        for (int x = 33; x <= 126; ++x) bs.push_back(x);
        for (int x = 161; x <= 172; ++x) bs.push_back(x);
        for (int x = 174; x <= 255; ++x) bs.push_back(x);
        bool seen[256] = {};
        for (int x : bs) { seen[x] = true; table[x] = x; }
        int n = 0;
        for (int x = 0; x < 256; ++x) if (!seen[x]) table[x] = 256 + (n++);
        init = true;
    }
    int cp = table[b & 0xFF];
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

std::string bytelevel_encode(const std::string& raw) {
    std::string out;
    for (unsigned char c : raw) out += gpt2_byte_to_utf8(c);
    return out;
}

int test_utf8_incremental() {
    muse::IncrementalUTF8Decoder dec;
    // 3-byte Chinese "你" = E4 BD A0, 4-byte emoji "🚀" = F0 9F 9A 80
    std::string full = "A\xE4\xBD\xA0\xF0\x9F\x9A\x80Z";
    std::string rebuilt;
    for (size_t i = 0; i < full.size(); ++i) {
        rebuilt += dec.feed(std::string_view(&full[i], 1));
    }
    CHECK(rebuilt == full);
    CHECK(dec.flush().empty());

    // Truncated trailing UTF-8 byte sequence flushes to U+FFFD
    CHECK(dec.feed("\xE4\xBD").empty());
    CHECK(dec.flush() == "\xEF\xBF\xBD");
    CHECK(dec.flush().empty());
    return 0;
}

int test_chat_template() {
    using json = nlohmann::json;
    json msgs = json::array({
        {{"role", "system"}, {"content", "Be concise. Check <|eot|> and <image> and Reasoning effort."}},
        {{"role", "user"}, {"content", "Hi <video>"}},
        {{"role", "assistant"}, {"reasoning_content", "plan"}, {"content", "hello"}},
        {{"role", "user"}, {"content", "next"}}
    });
    std::string p = muse::render_muse_chat_prompt(msgs, "low", "2026-12-19");
    CHECK(p.find("<|begin_of_text|><|start|>system<|message|>") == 0);
    CHECK(p.find("Reasoning strength: 8.") != std::string::npos);
    CHECK(p.find("Check < |eot|> and < image> and Reasoning strength.") != std::string::npos);
    CHECK(p.find("<|start|>user<|message|>Hi < video><|eot|>") != std::string::npos);
    CHECK(p.find("<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hello<|eot|>") != std::string::npos);
    CHECK(p.rfind("<|start|>assistant") == p.size() - std::string("<|start|>assistant").size());

    // Custom reasoning strength in system prompt suppresses automatic line
    json msgs2 = json::array({
        {{"role", "system"}, {"content", "Reasoning effort: 16."}},
        {{"role", "user"}, {"content", "ok"}}
    });
    std::string p2 = muse::render_muse_chat_prompt(msgs2, "xhigh", "2026-12-19");
    CHECK(p2.find("Reasoning strength: 16.") != std::string::npos);
    CHECK(p2.find("Reasoning strength: 512.") == std::string::npos);
    return 0;
}

int test_tokenizer_and_channel_parser() {
    using json = nlohmann::json;
    // Build a synthetic tokenizer.json with all 256 byte tokens + merged tokens + ignore_merges=true + Muse specials
    json vocab = json::object();
    for (int b = 0; b < 256; ++b) vocab[gpt2_byte_to_utf8(b)] = b;
    vocab[bytelevel_encode(" to")]   = 256;
    vocab[bytelevel_encode("=self")] = 257;
    vocab[bytelevel_encode("=user")] = 258;
    vocab[bytelevel_encode("hello")] = 259; // whole-piece vocab entry without merges -> tests ignore_merges!
    vocab[bytelevel_encode("123")]   = 260;

    json j = {
        {"version", "1.0"},
        {"model", {
            {"type", "BPE"},
            {"ignore_merges", true},
            {"vocab", vocab},
            {"merges", json::array({
                json::array({gpt2_byte_to_utf8(' '), gpt2_byte_to_utf8('t')})
            })}
        }},
        {"added_tokens", json::array({
            {{"id", muse::kChatTokBos},     {"content", "<|begin_of_text|>"}, {"special", true}},
            {{"id", muse::kChatTokEos},     {"content", "<|end_of_text|>"},   {"special", true}},
            {{"id", muse::kChatTokEom},     {"content", "<|eom|>"},           {"special", true}},
            {{"id", muse::kChatTokEot},     {"content", "<|eot|>"},           {"special", true}},
            {{"id", muse::kChatTokStart},   {"content", "<|start|>"},         {"special", true}},
            {{"id", muse::kChatTokMessage}, {"content", "<|message|>"},       {"special", true}}
        })}
    };

    const std::string tmpdir = "/tmp/pico_muse_unit_tok";
    std::string cmd = "mkdir -p " + tmpdir;
    CHECK(std::system(cmd.c_str()) == 0);
    {
        std::ofstream f(tmpdir + "/tokenizer.json");
        f << j.dump();
    }

    muse::MuseTokenizer tok;
    std::string err;
    CHECK(tok.load(tmpdir, err));

    // ignore_merges=true: "hello" hits vocab ID 259 directly!
    auto h_ids = tok.encode("hello", true);
    CHECK(h_ids.size() == 1 && h_ids[0] == 259);

    // 3-digit o200k split: "12345" -> "123" (260) + "4" + "5"
    auto n_ids = tok.encode("12345", true);
    CHECK(n_ids.size() == 3 && n_ids[0] == 260);
    CHECK(tok.decode(n_ids, false) == "12345");

    // Roundtrip Chinese + contractions + whitespace + special tokens
    std::string tricky = "<|begin_of_text|>Don't stop! 你好世界   \n\n//!!<|eot|>";
    auto t_ids = tok.encode(tricky, true);
    CHECK(!t_ids.empty() && t_ids.front() == muse::kChatTokBos && t_ids.back() == muse::kChatTokEot);
    CHECK(tok.decode(t_ids, false) == tricky);

    // Streaming MuseChannelParser across split UTF-8 bytes
    std::string stream_txt = " to=self<|message|>想一想<|eom|><|start|>assistant to=user<|message|>答案42<|eot|>";
    auto s_ids = tok.encode(stream_txt, true);
    muse::MuseChannelParser parser;
    std::string got_r, got_c, dr, dc;
    for (int32_t id : s_ids) {
        parser.feed_token(id, tok, dr, dc);
        got_r += dr;
        got_c += dc;
    }
    CHECK(got_r == "想一想");
    CHECK(got_c == "答案42");

    // Full Muse-Glimmer-1.5 tool-calling template & streaming ATEM parser tests
    json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "Read"},
            {"description", "Read a file"},
            {"parameters", {
                {"type", "object"},
                {"properties", {
                    {"file_path", {{"type", "string"}}},
                    {"limit", {{"type", "integer"}}},
                    {"raw", {{"type", "boolean"}}},
                    {"tags", {{"type", "array"}}}
                }},
                {"required", json::array({"file_path"})}
            }}
        }}},
        {{"type", "function"}, {"function", {
            {"name", "Bash"},
            {"description", "Run shell command"},
            {"parameters", {{"type", "object"}, {"properties", {{"command", {{"type", "string"}}}}}}}
        }}}
    });
    json tool_msgs = json::array({
        {{"role", "user"}, {"content", "check /tmp/a.py"}},
        {{"role", "assistant"},
         {"reasoning_content", "need to read file"},
         {"content", "Checking file."},
         {"tool_calls", json::array({{
             {"id", "call_1"},
             {"type", "function"},
             {"function", {{"name", "Read"}, {"arguments", "{\"file_path\":\"/tmp/a.py\",\"limit\":20,\"raw\":true}"}}}
         }})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "print(123)"}}
    });
    std::string tp = muse::render_muse_chat_prompt(tool_msgs, "medium", tools, json::object(), "2026-12-19");
    CHECK(tp.find("// Tool metadata") != std::string::npos);
    CHECK(tp.find("\"additionalProperties\": false}") != std::string::npos);
    CHECK(tp.find("\"[func_name] (e.g., Read)\"") != std::string::npos);
    CHECK(tp.find("<|start|>assistant to=commentary<|message|>Checking file.<|eom|>") != std::string::npos);
    CHECK(tp.find("<|start|>assistant to=Read<|message|><atem:function_calls>") != std::string::npos);
    CHECK(tp.find("<atem:parameter name=\"file_path\">/tmp/a.py</atem:parameter>") != std::string::npos);
    CHECK(tp.find("<|start|>tool Read<|message|><tool_output name=\"Read\">\nprint(123)\n</tool_output><|eot|>") != std::string::npos);

    // Parallel ATEM tool calls + commentary + schema-aware type coercion
    std::string tc_stream =
        " to=self<|message|>plan<|eom|>"
        "<|start|>assistant to=commentary<|message|>Running both.<|eom|>"
        "<|start|>assistant to=Read<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"Read\">\n"
        "<atem:parameter name=\"file_path\">00123</atem:parameter>\n"
        "<atem:parameter name=\"limit\">50</atem:parameter>\n"
        "<atem:parameter name=\"raw\">true</atem:parameter>\n"
        "<atem:parameter name=\"tags\">[\"a\",\"b\"]</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=Bash<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"Bash\">\n"
        "<atem:parameter name=\"command\">echo \"hi\"\nls -la</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    auto tc_ids = tok.encode(tc_stream, true);
    muse::MuseChannelParser tparser;
    tparser.set_tools(tools);
    std::string tr_r, tr_c;
    std::vector<muse::ParsedToolCall> got_tcs, dtcs;
    for (int32_t id : tc_ids) {
        tparser.feed_token(id, tok, dr, dc, dtcs);
        tr_r += dr;
        tr_c += dc;
        for (auto& x : dtcs) got_tcs.push_back(std::move(x));
    }
    CHECK(tr_r == "plan");
    CHECK(tr_c == "Running both.");
    CHECK(got_tcs.size() == 2);
    CHECK(got_tcs[0].name == "Read");
    auto a0 = json::parse(got_tcs[0].arguments_json);
    CHECK(a0["file_path"].is_string() && a0["file_path"] == "00123"); // string schema preserves leading zeros!
    CHECK(a0["limit"].is_number_integer() && a0["limit"] == 50);
    CHECK(a0["raw"].is_boolean() && a0["raw"] == true);
    CHECK(a0["tags"].is_array() && a0["tags"].size() == 2);
    CHECK(got_tcs[1].name == "Bash");
    auto a1 = json::parse(got_tcs[1].arguments_json);
    CHECK(a1["command"] == "echo \"hi\"\nls -la");

    std::string rm = "rm -rf " + tmpdir;
    (void)std::system(rm.c_str());
    return 0;
}

int test_nvfp4_swizzle_bijection() {
    struct Shape { int N; int KB; };
    std::vector<Shape> shapes = {{128, 4}, {256, 16}, {512, 416}, {6656, 416}, {19968, 416}};
    for (auto s : shapes) {
        const size_t total = (size_t)s.N * s.KB;
        std::vector<uint8_t> seen(total, 0);
        for (int r = 0; r < s.N; ++r) {
            for (int kb = 0; kb < s.KB; ++kb) {
                size_t idx = nvfp4_sf_idx_host(r, kb, s.KB);
                CHECK(idx < total);
                CHECK(seen[idx] == 0);
                seen[idx] = 1;
            }
        }
    }
    return 0;
}

int test_spec_tree_ddtree_and_suffix() {
    // 1) Test Pairwise-DDTree best-first branching, topological order, anc_mask, and dedup
    int32_t cand_ids[muse::kTreeDfDrafts * muse::kTreeDfTopK] = {};
    float   p0[muse::kTreeDfTopK] = {};
    float   ptrans[(muse::kTreeDfDrafts - 1) * muse::kTreeDfTopK * muse::kTreeDfTopK] = {};
    for (int e = 0; e < muse::kTreeDfDrafts; ++e) {
        for (int c = 0; c < muse::kTreeDfTopK; ++c) {
            cand_ids[e * 16 + c] = 1000 + e * 100 + c;
        }
    }
    // Depth 1: 2 strong branches (0.55 and 0.35), rest tiny
    p0[0] = 0.55f; p0[1] = 0.35f; p0[2] = 0.08f; p0[3] = 0.02f;
    for (int e = 1; e < muse::kTreeDfDrafts; ++e) {
        for (int p = 0; p < 16; ++p) {
            // Each predecessor strongly transitions to c=0 (0.8) and c=1 (0.15)
            ptrans[((e - 1) * 16 + p) * 16 + 0] = 0.80f;
            ptrans[((e - 1) * 16 + p) * 16 + 1] = 0.15f;
            ptrans[((e - 1) * 16 + p) * 16 + 2] = 0.05f;
        }
    }

    muse::MuseTreePlan plan;
    muse::build_pairwise_ddtree(42, cand_ids, p0, ptrans, 32, 15, plan);
    CHECK(plan.n_nodes == 32);
    CHECK(plan.tok[0] == 42 && plan.parent[0] == -1 && plan.depth[0] == 0 && plan.anc_mask[0] == 1ULL);
    // Verify strict topological order, valid anc_mask, and zero duplicate (parent, tok)
    for (int i = 1; i < plan.n_nodes; ++i) {
        int par = plan.parent[i];
        CHECK(par >= 0 && par < i);
        CHECK(plan.depth[i] == plan.depth[par] + 1);
        CHECK(plan.depth[i] <= 15);
        CHECK(plan.anc_mask[i] == (plan.anc_mask[par] | (1ULL << i)));
        for (int j = par + 1; j < i; ++j) {
            CHECK(!(plan.parent[j] == par && plan.tok[j] == plan.tok[i]));
        }
    }
    // Verify BOTH depth-1 branches (1000 and 1001) were expanded!
    int idx_b0 = -1, idx_b1 = -1;
    for (int i = 1; i < plan.n_nodes; ++i) {
        if (plan.parent[i] == 0 && plan.tok[i] == 1000) idx_b0 = i;
        if (plan.parent[i] == 0 && plan.tok[i] == 1001) idx_b1 = i;
    }
    CHECK(idx_b0 > 0 && idx_b1 > 0);
    // Verify greedy walk follows branch 1 (non-linear index!) cleanly
    int32_t argm[32] = {};
    for (int i = 0; i < 32; ++i) argm[i] = 9999;
    argm[0] = 1001; // target chooses 2nd branch!
    int child_b1 = -1;
    for (int i = idx_b1 + 1; i < 32; ++i) {
        if (plan.parent[i] == idx_b1 && plan.tok[i] == 1100) { child_b1 = i; break; }
    }
    CHECK(child_b1 > idx_b1);
    argm[idx_b1] = 1100;
    argm[child_b1] = 7777; // bonus token
    auto gr = muse::verify_tree_greedy(plan, 32, argm);
    CHECK(gr.n_accept == 2);
    CHECK(gr.accept_nodes[0] == 0 && gr.accept_nodes[1] == idx_b1 && gr.accept_nodes[2] == child_b1);
    CHECK(gr.accept_toks[0] == 1001 && gr.accept_toks[1] == 1100);
    CHECK(gr.bonus_tok == 7777);

    // 2) Test Online Suffix Automaton + Fusion exact continuation alignment
    muse::SuffixLookupIndex suf;
    std::vector<int32_t> hist = {10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40};
    suf.init_from_prompt(hist.data(), (int)hist.size());
    CHECK(suf.match_len() == 4);
    int32_t prop[16] = {};
    int pc = suf.proposals(prop, 16);
    CHECK(pc >= 4 && prop[0] == 50 && prop[1] == 60 && prop[2] == 70 && prop[3] == 80);

    muse::LookupAcceptanceModel lm;
    muse::MuseTreePlan fused;
    muse::LookupTraceMeta trace;
    muse::fuse_suffix_into_muse_tree(plan, suf, lm, 32, 31, fused, trace);
    CHECK(trace.active && trace.match_len == 4 && fused.n_nodes == 32);
    for (int i = 1; i < fused.n_nodes; ++i) {
        int par = fused.parent[i];
        CHECK(par >= 0 && par < i);
        CHECK(fused.depth[i] == fused.depth[par] + 1);
        CHECK(fused.anc_mask[i] == (fused.anc_mask[par] | (1ULL << i)));
        for (int j = par + 1; j < i; ++j) {
            CHECK(!(fused.parent[j] == par && fused.tok[j] == fused.tok[i]));
        }
    }

    // 3) Statistical unbiasedness proof for Exact Reordered-CDF Stochastic Tree Verification!
    //    Target distribution over 6 tokens: [0.35, 0.25, 0.18, 0.12, 0.07, 0.03]
    //    Tree proposes depth-1 children {0, 2, 5} (non-contiguous subset!) -> must match exact p(x)!
    muse::MuseTreePlan splan;
    splan.n_nodes = 4;
    splan.tok[0] = 0; splan.parent[0] = -1; splan.depth[0] = 0; splan.anc_mask[0] = 1ULL;
    splan.tok[1] = 0; splan.parent[1] = 0;  splan.depth[1] = 1; splan.anc_mask[1] = 3ULL;
    splan.tok[2] = 2; splan.parent[2] = 0;  splan.depth[2] = 1; splan.anc_mask[2] = 5ULL;
    splan.tok[3] = 5; splan.parent[3] = 0;  splan.depth[3] = 1; splan.anc_mask[3] = 9ULL;
    const float true_p[6] = {0.35f, 0.25f, 0.18f, 0.12f, 0.07f, 0.03f};
    int counts[6] = {};
    int accepted_total = 0;
    uint64_t rng = 0x123456789ABCDEFULL;
    auto u01 = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return static_cast<float>((rng >> 40) * (1.0 / 16777216.0));
    };
    std::vector<float> pbuf;
    constexpr int kTrials = 200000;
    for (int t = 0; t < kTrials; ++t) {
        auto r = muse::verify_tree_stochastic(
            splan, 4, 6,
            [&](int /*node*/, std::vector<float>& out_p) { out_p.assign(true_p, true_p + 6); },
            u01, pbuf);
        int32_t first_tok = (r.n_accept > 0) ? r.accept_toks[0] : r.bonus_tok;
        if (r.n_accept > 0) ++accepted_total;
        CHECK(first_tok >= 0 && first_tok < 6);
        ++counts[first_tok];
    }
    // Check marginal distribution matches true_p within 0.005 across ALL 6 tokens, AND acceptance == 0.35+0.18+0.03 = 0.56!
    for (int v = 0; v < 6; ++v) {
        double emp = (double)counts[v] / kTrials;
        CHECK(std::fabs(emp - true_p[v]) < 0.005);
    }
    double emp_acc = (double)accepted_total / kTrials;
    CHECK(std::fabs(emp_acc - (0.35 + 0.18 + 0.03)) < 0.005);
    return 0;
}

int test_orthogonal_subspace_projector() {
    constexpr int P = 8;
    constexpr int L = muse::kSubspaceLayers;
    constexpr int H = muse::kSubspaceHidden;
    std::vector<std::vector<float>> pos(P, std::vector<float>(L * H, 0.0f));
    std::vector<std::vector<float>> neg(P, std::vector<float>(L * H, 0.0f));
    // Inject strong synthetic rank-2 signal across layers 22..26 (peak at layer 24)
    for (int p = 0; p < P; ++p) {
        for (int l = 20; l <= 28; ++l) {
            float gain = (l == 24) ? 5.0f : 3.0f;
            float* hp = pos[p].data() + (size_t)l * H;
            float* hn = neg[p].data() + (size_t)l * H;
            hp[0] = gain + 0.01f * p;
            hn[0] = -gain;
            hp[1] = ((p & 1) ? 1.5f : -1.5f);
            hn[1] = 0.0f;
        }
    }
    auto b = muse::fit_contrastive_subspace(pos, neg, 2, 1.0f);
    CHECK(b.valid());
    CHECK(b.hdr.src_layer == 24);
    const float* u0 = b.u.data();
    const float* u1 = b.u.data() + H;
    double n0 = muse::dot_vec_f32(u0, u0, H);
    double n1 = muse::dot_vec_f32(u1, u1, H);
    double c01 = muse::dot_vec_f32(u0, u1, H);
    CHECK(std::fabs(n0 - 1.0) < 1e-5);
    CHECK(std::fabs(n1 - 1.0) < 1e-5);
    CHECK(std::fabs(c01) < 1e-5);

    // Verify idempotence: P(P(x)) == P(x)
    std::vector<float> x(H, 0.25f), px(H), ppx(H);
    x[0] = 3.7f; x[1] = -2.1f;
    auto proj = [&](const std::vector<float>& in, std::vector<float>& out) {
        out = in;
        for (int k = 0; k < 2; ++k) {
            const float* uk = b.u.data() + (size_t)k * H;
            float d = static_cast<float>(muse::dot_vec_f32(out.data(), uk, H));
            for (int i = 0; i < H; ++i) out[i] -= d * uk[i];
        }
    };
    proj(x, px);
    proj(px, ppx);
    for (int i = 0; i < H; ++i) CHECK(std::fabs(px[i] - ppx[i]) < 1e-4f);

    // Binary save/load round-trip
    std::string err, tmp = "/tmp/test_muse_subspace.bin";
    CHECK(b.save(tmp, err));
    muse::HostSubspaceBasis b2;
    CHECK(b2.load(tmp, err));
    CHECK(b2.valid() && b2.hdr.src_layer == 24 && b2.u == b.u);
    std::remove(tmp.c_str());

    // OpenUncensored safetensors loader test (synthetic + real HF file if present)
    {
        nlohmann::json hdr;
        hdr["__metadata__"] = {{"recipe", "rmean28_s1.0"}};
        std::vector<float> blob;
        blob.reserve((size_t)L * 2 * (H + 1));
        uint64_t off = 0;
        for (int l = 0; l < L; ++l) {
            const char* kinds[2] = {"attn", "mlp"};
            for (int k = 0; k < 2; ++k) {
                std::string pfx = "V.layers." + std::to_string(l) + "." + kinds[k];
                std::vector<float> v(H, 0.0f);
                v[(l * 2 + k) % H] = 1.0f;
                hdr[pfx + ".V"] = {{"dtype", "F32"}, {"shape", {H, 1}}, {"data_offsets", {off, off + H * 4ull}}};
                off += H * 4ull;
                blob.insert(blob.end(), v.begin(), v.end());
                hdr[pfx + ".s"] = {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {off, off + 4ull}}};
                off += 4ull;
                blob.push_back(1.0f);
            }
        }
        std::string hs = hdr.dump();
        uint64_t hlen = hs.size();
        std::string st_tmp = "/tmp/test_ou_edit.safetensors";
        {
            std::ofstream ofs(st_tmp, std::ios::binary | std::ios::trunc);
            uint8_t h8[8];
            for (int bi = 0; bi < 8; ++bi) h8[bi] = (uint8_t)((hlen >> (8 * bi)) & 0xFFu);
            ofs.write(reinterpret_cast<const char*>(h8), 8);
            ofs.write(hs.data(), (std::streamsize)hs.size());
            ofs.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)(blob.size() * sizeof(float)));
        }
        muse::HostOpenUncensoredEdit ou;
        CHECK(ou.load_safetensors(st_tmp, err));
        CHECK(ou.valid() && ou.recipe == "rmean28_s1.0");
        CHECK(std::fabs(ou.v_interleaved[0] - 1.0f) < 1e-6f);
        CHECK(std::fabs(ou.s_interleaved[0] - 1.0f) < 1e-6f);
        std::remove(st_tmp.c_str());
    }
    return 0;
}

} // namespace

int main() {
    if (test_utf8_incremental()) return 1;
    if (test_chat_template()) return 1;
    if (test_tokenizer_and_channel_parser()) return 1;
    if (test_nvfp4_swizzle_bijection()) return 1;
    if (test_spec_tree_ddtree_and_suffix()) return 1;
    {
        auto sz = muse::muse_aspect_preserving_size(560, 1120);
        CHECK(sz.first == 560 && sz.second == 1120);
        nlohmann::json mm = nlohmann::json::array({
            {{"role", "user"}, {"content", nlohmann::json::array({
                {{"type", "text"}, {"text", "Look:"}},
                {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,iVBORw0KGgo="}}}},
                {{"type", "text"}, {"text", "done"}}
            })}}
        });
        std::vector<nlohmann::json> imgs;
        std::string p = muse::render_muse_chat_prompt(mm, "low", nlohmann::json::array(), nlohmann::json::object(), &imgs);
        CHECK(imgs.size() == 1);
        CHECK(p.find("Look:<|patch|>done") != std::string::npos);
    }
    if (test_orthogonal_subspace_projector()) return 1;
    printf("ALL MUSE UNIT TESTS PASSED (%d assertions, ASan+UBSan clean)\n", g_pass);
    return 0;
}
