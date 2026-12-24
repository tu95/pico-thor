#pragma once

#include "common.cuh"
#include "weights.cuh"
#include "vision_prep.hpp"

#include <cstddef>
#include <string>

namespace muse {

// Encodes preprocessed images through Muse-Glimmer-1.5's 50-layer ViT-G/14 (MXFP8 + NVFP4),
// 2x2 channel-outer pixel shuffle, 2-layer GeLU-erf adapter, projection [4096->6656], and
// weightless perception_emb_norm (RMSNorm eps=1e-5).
class MuseVisionEncoder {
public:
    MuseVisionEncoder() = default;
    ~MuseVisionEncoder();
    MuseVisionEncoder(const MuseVisionEncoder&) = delete;
    MuseVisionEncoder& operator=(const MuseVisionEncoder&) = delete;

    bool init(const MuseVisionWeights& weights, std::string& err);
    bool is_ready() const { return ready_; }
    size_t workspace_bytes() const { return ws_bytes_; }

    // Encodes `img` into `d_out[img.num_merged_tokens(), kHidden]` (already perception_emb_normed).
    bool encode_image(const MuseProcessedImage& img,
                      __nv_bfloat16* d_out,
                      cudaStream_t st);

private:
    const MuseVisionWeights* w_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    bool ready_ = false;

    static constexpr int kMaxPatches = kVisMaxImageTokens * 4; // 16384
    static constexpr int kMaxMerged  = kVisMaxImageTokens;     // 4096
    static constexpr size_t kAttnSPBudget = 64ull << 20;       // 64 MiB S(FP32)+P(BF16)

    // Reusable GPU buffers (allocated once in init)
    __nv_bfloat16* x_hidden_  = nullptr; // [kMaxPatches, 1536]
    __nv_bfloat16* x_norm_    = nullptr; // [kMaxPatches, 1536]
    __nv_bfloat16* q_buf_     = nullptr; // [16, kMaxPatches, 96] (also reused for patches/shuffled)
    __nv_bfloat16* k_buf_     = nullptr; // [16, kMaxPatches, 96] (also reused for adapter h1)
    __nv_bfloat16* v_buf_     = nullptr; // [16, kMaxPatches, 96] (also reused for adapter h2)
    __nv_bfloat16* attn_out_  = nullptr; // [kMaxPatches, 1536]
    __nv_bfloat16* w_scratch_ = nullptr; // [8960, 1536] dequant buffer (26.25 MiB)
    __nv_bfloat16* mlp_mid_   = nullptr; // [4096, 8960] chunked MLP buffer (70.0 MiB)
    void*          attn_sp_   = nullptr; // 64 MiB (S FP32 + P BF16)

    // Small index buffers in window order
    int32_t* d_inv_perm_  = nullptr; // [kMaxPatches]: raster_idx -> win_sorted_idx
    int32_t* d_row_win_   = nullptr; // [kMaxPatches]: patch row in raster for each win_sorted_idx
    int32_t* d_col_win_   = nullptr; // [kMaxPatches]: patch col in raster for each win_sorted_idx

    size_t ws_bytes_ = 0;
};

// Runs standalone mathematical self-tests comparing GPU vision kernels against CPU FP64/FP32 refs:
//   MXFP8 dequant, NVFP4 dequant, ij bilinear pos_emb, LayerNorm (1e-5), NeoX 2D RoPE,
//   head-major multi-head attention (window + full), exact GeLU-erf, pixel shuffle, perception_emb_norm.
bool vision_self_test();

} // namespace muse
