#pragma once

#include "common.cuh"
#include "safetensors.hpp"

#include <string>
#include <vector>

namespace muse {

// ModelOpt NVFP4 matrix: W_f32[n, k] = e2m1(codes[n, k/2]) * fp8_e4m3(scales[n, k/16]) * scale2
struct Nvfp4Mat {
    uint8_t*       codes       = nullptr; // [N, K/2] U8 (256B aligned)
    uint8_t*       scales      = nullptr; // [N, K/16] F8_E4M3 (linear layout)
    uint8_t*       scales_swiz = nullptr; // optional pre-swizzled 128x4 layout for cuBLASLt W4A4
    __nv_bfloat16* bf16_cache  = nullptr; // optional zero-loss memoized BF16 prefill weights (e2m1*e4m3)
    float          scale2      = 1.0f;    // per-tensor FP32 scale (amax / 2688.0)
    float          input_scale = 0.0f;    // optional static W4A4 activation scale (MLP only)
    int            N           = 0;
    int            K           = 0;
};

struct Mxfp8Mat {
    __nv_fp8_e4m3* w      = nullptr; // [N, K] row-major
    uint8_t*       scales = nullptr; // [N, K/32] E8M0 exponents
    int            N      = 0;
    int            K      = 0;
};

struct VisionLayerWeights {
    __nv_bfloat16* norm1_w   = nullptr;
    __nv_bfloat16* norm1_b   = nullptr;
    __nv_bfloat16* norm2_w   = nullptr;
    __nv_bfloat16* norm2_b   = nullptr;
    Mxfp8Mat       q_proj;
    Mxfp8Mat       k_proj;
    Mxfp8Mat       v_proj;
    Mxfp8Mat       proj;
    __nv_bfloat16* q_bias    = nullptr;
    __nv_bfloat16* k_bias    = nullptr;
    __nv_bfloat16* v_bias    = nullptr;
    __nv_bfloat16* proj_bias = nullptr;
    Nvfp4Mat       fc1;
    __nv_bfloat16* fc1_bias  = nullptr;
    Mxfp8Mat       fc2;
    __nv_bfloat16* fc2_bias  = nullptr;
};

struct MuseVisionWeights {
    bool               loaded      = false;
    __nv_bfloat16*     patch_emb   = nullptr; // [1536, 1176]
    __nv_bfloat16*     pos_emb     = nullptr; // [1024, 1536]
    __nv_bfloat16*     ln_pre_w    = nullptr;
    __nv_bfloat16*     ln_pre_b    = nullptr;
    __nv_bfloat16*     ln_post_w   = nullptr;
    __nv_bfloat16*     ln_post_b   = nullptr;
    VisionLayerWeights layers[kVisLayers];
    __nv_bfloat16*     adapter_fc1 = nullptr; // [4096, 6144]
    __nv_bfloat16*     adapter_fc2 = nullptr; // [4096, 4096]
    __nv_bfloat16*     projection  = nullptr; // [6656, 4096]
};

struct TargetLayerWeights {
    __nv_bfloat16* input_ln        = nullptr; // [6656] (+1 folded!)
    __nv_bfloat16* post_attn_ln    = nullptr; // [6656] (+1 folded, eps=1e-8)
    __nv_bfloat16* pre_ffn_ln      = nullptr; // [6656] (+1 folded, eps=1e-5)
    __nv_bfloat16* post_ffn_ln     = nullptr; // [6656] (+1 folded, eps=1e-8)

    Nvfp4Mat qkvg_proj; // [8704, 6656] fused [Q(4096), K(256), V(256), Gate(4096)] (shared scale2!)
    Nvfp4Mat o_proj;    // [6656, 4096]

    Nvfp4Mat mlp_gu;    // [39936, 6656] fused [mlp.gate_proj, mlp.up_proj] (shared scale2 + swizzled scales!)
    Nvfp4Mat mlp_down;  // [6656, 19968] (+ pre-swizzled scales_swiz)
};

struct DfConvWeights {
    __nv_bfloat16* base_kernel = nullptr; // [2, 2, 6656]
    __nv_bfloat16* kernel_proj = nullptr; // [1664, 6656]
};

struct DfLayerWeights {
    __nv_bfloat16* input_ln     = nullptr; // [6656] plain
    __nv_bfloat16* post_attn_ln = nullptr; // [6656] plain
    DfConvWeights  attn_conv;
    DfConvWeights  mlp_conv;

    __nv_bfloat16* q_norm = nullptr; // [128] plain
    __nv_bfloat16* k_norm = nullptr; // [128] plain
    Nvfp4Mat qkv_proj;  // [6144, 6656] fused [Q(4096), K(1024), V(1024)] (shared scale2!)
    Nvfp4Mat kv_proj;   // [2048, 6656] zero-copy view of [K(1024), V(1024)] inside qkv_proj
    Nvfp4Mat o_proj;    // [6656, 4096]

    Nvfp4Mat mlp_gate;  // [19968, 6656]
    Nvfp4Mat mlp_up;    // [19968, 6656]
    Nvfp4Mat mlp_down;  // [6656, 19968]
};

struct DFlashWeights {
    bool loaded = false;
    Nvfp4Mat       fc;           // [6656, 33280]
    __nv_bfloat16* hidden_norm = nullptr; // [6656] plain
    __nv_bfloat16* norm        = nullptr; // [6656] plain
    DfLayerWeights layers[kDfLayers];

    __nv_bfloat16* sel_hidden_proj = nullptr; // [256, 6656]
    __nv_bfloat16* sel_pred_cb     = nullptr; // [202048, 256]
    __nv_bfloat16* sel_succ_cb     = nullptr; // [202048, 256]
};

class MuseWeights {
public:
    MuseWeights() = default;
    ~MuseWeights();
    MuseWeights(const MuseWeights&) = delete;
    MuseWeights& operator=(const MuseWeights&) = delete;

    bool load_target(const std::string& model_dir, std::string& err);
    bool load_dflash(const std::string& draft_dir, std::string& err);
    bool load_vision(const std::string& model_dir, std::string& err);

    Nvfp4Mat           embed_tokens;       // [202048, 6656]
    __nv_bfloat16*     final_norm = nullptr; // [6656] plain (NO +1)
    Nvfp4Mat           lm_head;            // [202048, 6656]
    TargetLayerWeights layers[kLayers];
    DFlashWeights      df;
    MuseVisionWeights  vis;

    size_t total_vram_bytes() const { return total_bytes_; }
    void*  alloc_extra_gpu(size_t bytes) { return alloc_gpu(bytes); }

private:
    void* alloc_gpu(size_t bytes);
    __nv_bfloat16* load_bf16(const pico::SafetensorsRepo& repo, const std::string& name,
                             bool add_one, std::string& err);
    bool load_mxfp8(const pico::SafetensorsRepo& repo, const std::string& prefix,
                    Mxfp8Mat& out, std::string& err);
    bool load_nvfp4(const pico::SafetensorsRepo& repo, const std::string& prefix,
                    Nvfp4Mat& out, bool load_input_scale, bool pre_swizzle, std::string& err);
    bool load_nvfp4_fused_n(const pico::SafetensorsRepo& repo,
                            const std::vector<std::string>& prefixes,
                            Nvfp4Mat& out, bool pre_swizzle, std::string& err);

    std::vector<void*> allocs_;
    size_t total_bytes_ = 0;
};

} // namespace muse
