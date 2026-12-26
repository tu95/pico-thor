#pragma once

#include "common.cuh"
#include "safetensors.hpp"

#include <string>
#include <vector>

namespace muse {

enum class WeightFormat : uint8_t {
    NVFP4        = 0, // ModelOpt NVFP4: codes[N, K/2] U8 + scales[N, K/16] E4M3 + scale2 F32
    BF16         = 1, // Native BF16: bf16[N, K] (zero-loss; bf16_cache aliases bf16)
    FP8_BLOCK128 = 2, // Native 128x128 block-wise FP8 E4M3: fp8[N, K] + fp8_scale_inv[N/128, K/128] F32
};

// ModelOpt NVFP4 / Native BF16 / Native 128x128 Block-FP8 matrix:
//   NVFP4:        W_f32[n, k] = e2m1(codes[n, k/2]) * fp8_e4m3(scales[n, k/16]) * scale2
//   BF16:         W_f32[n, k] = bf16[n, k]
//   FP8_BLOCK128: W_f32[n, k] = fp8_e4m3(fp8[n, k]) * fp8_scale_inv[n/128, k/128]
struct Nvfp4Mat {
    WeightFormat   fmt           = WeightFormat::NVFP4;
    uint8_t*       codes         = nullptr; // NVFP4: [N, K/2] U8 (256B aligned)
    uint8_t*       scales        = nullptr; // NVFP4: [N, K/16] F8_E4M3 (linear layout)
    uint8_t*       scales_swiz   = nullptr; // NVFP4: optional pre-swizzled 128x4 layout for cuBLASLt W4A4
    __nv_bfloat16* bf16          = nullptr; // BF16: [N, K]
    uint8_t*       fp8           = nullptr; // FP8_BLOCK128: [N, K] F8_E4M3
    float*         fp8_scale_inv = nullptr; // FP8_BLOCK128: [(N+127)/128, (K+127)/128] F32
    __nv_bfloat16* bf16_cache    = nullptr; // optional zero-loss memoized BF16 prefill weights (or alias of bf16)
    float          scale2        = 1.0f;    // per-tensor FP32 scale (NVFP4; 1.0f for BF16/FP8)
    float          input_scale   = 0.0f;    // optional static W4A4 activation scale (MLP only)
    int            N             = 0;
    int            K             = 0;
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

    Nvfp4Mat mlp_gu;    // [39936, 6656] fused [mlp.gate_proj, mlp.up_proj]
    Nvfp4Mat mlp_gate;  // [19968, 6656] zero-copy view of [0..19968) inside mlp_gu
    Nvfp4Mat mlp_up;    // [19968, 6656] zero-copy view of [19968..39936) inside mlp_gu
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

    Nvfp4Mat           embed_tokens;       // [202048, 6656]
    __nv_bfloat16*     final_norm = nullptr; // [6656] plain (NO +1)
    Nvfp4Mat           lm_head;            // [202048, 6656]
    TargetLayerWeights layers[kLayers];
    DFlashWeights      df;

    size_t total_vram_bytes() const { return total_bytes_; }
    void*  alloc_extra_gpu(size_t bytes) { return alloc_gpu(bytes); }

private:
    void* alloc_gpu(size_t bytes);
    __nv_bfloat16* load_bf16(const pico::SafetensorsRepo& repo, const std::string& name,
                             bool add_one, std::string& err);
    bool load_nvfp4(const pico::SafetensorsRepo& repo, const std::string& prefix,
                    Nvfp4Mat& out, bool load_input_scale, bool pre_swizzle, std::string& err);
    bool load_nvfp4_fused_n(const pico::SafetensorsRepo& repo,
                            const std::vector<std::string>& prefixes,
                            Nvfp4Mat& out, bool pre_swizzle, std::string& err);

    std::vector<void*> allocs_;
    size_t total_bytes_ = 0;
};

} // namespace muse
