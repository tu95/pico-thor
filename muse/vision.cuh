#pragma once

#include "common.cuh"
#include "weights.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace muse {

// ============================================================================
// Meta Muse-Glimmer-1.5 Native BF16 Vision Tower (ViT-G/14, 50L, Zero-Loss)
// Exact port of HuggingFace transformers modeling_muse_glimmer.py + PR #52262
// (use_ij_pos_encoding, Lanczos-3 smart_resize, 2D Axial RoPE, 32x32 Window
//  + Full Attention, 2x2 permuted pixel_shuffle, double-GELU adapter, RMSNorm)
// ============================================================================
constexpr int   kVisLayers          = 50;
constexpr int   kVisHidden          = 1536;
constexpr int   kVisInter           = 8960;
constexpr int   kVisHeads           = 16;
constexpr int   kVisHeadDim         = 96;   // 1536 / 16
constexpr int   kVisPatchSize       = 14;
constexpr int   kVisTemporal        = 2;
constexpr int   kVisPatchDim        = kVisTemporal * 3 * kVisPatchSize * kVisPatchSize; // 1176
constexpr int   kVisPosSide         = 32;
constexpr int   kVisPosEntries      = kVisPosSide * kVisPosSide; // 1024
constexpr int   kVisMerge           = 2;
constexpr int   kVisOutDim          = kVisHidden * kVisMerge * kVisMerge; // 6144
constexpr int   kVisProjHidden      = 4096;
constexpr float kVisLnEps           = 1e-5f;
constexpr float kVisRopeTheta       = 10000.0f;
constexpr int   kVisMaxImageTokens  = 4096; // max merged tokens per image (16384 raw patches)

constexpr int32_t kTokImgStart      = 200080; // <|image_start|>
constexpr int32_t kTokImgEnd        = 200081; // <|image_end|>
constexpr int32_t kTokVideo         = 200091; // <|video|>
constexpr int32_t kTokPatch         = 200092; // <|patch|>

inline constexpr bool is_vis_full_layer(int l) {
    return ((l + 1) % 4 == 0) || (l == kVisLayers - 1);
}

struct PreprocessedImage {
    int grid_t = 1;
    int grid_h = 0; // multiple of 2
    int grid_w = 0; // multiple of 2
    int num_patches() const { return grid_t * grid_h * grid_w; }
    int num_merged_tokens() const { return (grid_t * grid_h * grid_w) / (kVisMerge * kVisMerge); }
    uint64_t hash = 0;
    // Flat [num_patches, 1176] stored as uint16_t raw BF16 bits
    std::vector<uint16_t> patches_bf16;
};

struct VisionInput {
    const __nv_bfloat16* d_embeds = nullptr; // [num_tokens, kHidden] BF16 on device
    int      num_tokens           = 0;
    uint64_t content_hash         = 0;
};

struct VisionLayerWeights {
    const __nv_bfloat16* norm1_w = nullptr; // [1536]
    const __nv_bfloat16* norm1_b = nullptr; // [1536]
    const __nv_bfloat16* norm2_w = nullptr; // [1536]
    const __nv_bfloat16* norm2_b = nullptr; // [1536]
    const __nv_bfloat16* qkv_w   = nullptr; // [4608, 1536] fused [q; k; v]
    const __nv_bfloat16* qkv_b   = nullptr; // [4608]
    const __nv_bfloat16* proj_w  = nullptr; // [1536, 1536]
    const __nv_bfloat16* proj_b  = nullptr; // [1536]
    const __nv_bfloat16* fc1_w   = nullptr; // [8960, 1536]
    const __nv_bfloat16* fc1_b   = nullptr; // [8960]
    const __nv_bfloat16* fc2_w   = nullptr; // [1536, 8960]
    const __nv_bfloat16* fc2_b   = nullptr; // [1536]
};

class MuseVisionEncoder {
public:
    MuseVisionEncoder() = default;
    ~MuseVisionEncoder();
    MuseVisionEncoder(const MuseVisionEncoder&) = delete;
    MuseVisionEncoder& operator=(const MuseVisionEncoder&) = delete;

    // Load all 809 BF16 vision tensors from model_dir if present.
    // Returns true even if the checkpoint has no vision weights (loaded() == false).
    bool load(const std::string& model_dir, std::string& err);

    bool   loaded() const { return loaded_; }
    bool   use_ij_pos_encoding() const { return use_ij_pos_; }
    size_t vram_bytes() const { return vram_bytes_; }

    // CPU decode + Lanczos-3 smart_resize + normalize + patchify (zero loss, thread-safe)
    static bool preprocess_image_bytes(const uint8_t* data, size_t len,
                                       PreprocessedImage& out, std::string& err,
                                       int max_image_tokens = kVisMaxImageTokens);
    static bool preprocess_image_url_or_path(const std::string& url_or_path,
                                             PreprocessedImage& out, std::string& err,
                                             int max_image_tokens = kVisMaxImageTokens,
                                             bool allow_local_file = false);
    static bool decode_base64(const std::string& b64, std::vector<uint8_t>& out);

    // Encode a batch of preprocessed images into contiguous [total_merged, 6656] BF16 on GPU.
    // Allocates/resizes `out_buf` to hold the exact output embeddings.
    // Optional pre-allocated scratch arenas (`ws1`, `ws2`) eliminate per-request cudaMalloc/cudaFree.
    bool encode(const std::vector<PreprocessedImage>& images,
                GpuBuf& out_buf, int& out_total_tokens,
                cudaStream_t stream, std::string& err,
                void* ws1 = nullptr, size_t ws1_bytes = 0,
                void* ws2 = nullptr, size_t ws2_bytes = 0);

    // Pre-autotune shared cuBLASLt BF16 plans for ViT-G/14 shapes during engine warmup.
    void warmup(cudaStream_t stream, void* scratch, size_t scratch_bytes);

private:
    bool   loaded_     = false;
    bool   use_ij_pos_ = true;
    size_t vram_bytes_ = 0;

    std::vector<void*>  owned_ptrs_;

    const __nv_bfloat16* patch_embed_w_  = nullptr; // [1536, 1176]
    const __nv_bfloat16* pos_emb_table_  = nullptr; // [1024, 1536]
    const __nv_bfloat16* ln_pre_w_       = nullptr; // [1536]
    const __nv_bfloat16* ln_pre_b_       = nullptr; // [1536]
    const __nv_bfloat16* ln_post_w_      = nullptr; // [1536]
    const __nv_bfloat16* ln_post_b_      = nullptr; // [1536]
    VisionLayerWeights   layers_[kVisLayers]{};
    const __nv_bfloat16* adapter_fc1_w_  = nullptr; // [4096, 6144]
    const __nv_bfloat16* adapter_fc2_w_  = nullptr; // [4096, 4096]
    const __nv_bfloat16* projection_w_   = nullptr; // [6656, 4096]
};

} // namespace muse
