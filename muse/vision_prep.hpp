#pragma once

#include "json.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace muse {

constexpr int kVisPatchSize         = 14;
constexpr int kVisTemporalPatchSize = 2;
constexpr int kVisMergeSize         = 2;
constexpr int kVisFactor            = kVisPatchSize * kVisMergeSize; // 28
constexpr int kVisMaxImageTokens    = 4096;  // merged tokens -> max 16384 raw patches
constexpr int kVisPatchDim          = kVisTemporalPatchSize * 3 * kVisPatchSize * kVisPatchSize; // 1176

class VisionInputError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct MuseProcessedImage {
    int32_t token_offset = 0;
    int32_t grid_t       = 1;
    int32_t grid_h       = 0;
    int32_t grid_w       = 0;
    uint64_t content_hash = 0;
    // Length == grid_t * grid_h * grid_w * 1176 (little-endian BF16 values)
    std::vector<uint16_t> patches_bf16;

    int32_t num_patches() const { return grid_t * grid_h * grid_w; }
    int32_t num_merged_tokens() const {
        return grid_t * (grid_h / kVisMergeSize) * (grid_w / kVisMergeSize);
    }
};

// Exact MuseGlimmerImageProcessor get_aspect_ratio_preserving_size returning (resized_h, resized_w).
std::pair<int, int> muse_aspect_preserving_size(int height, int width,
                                                int factor = kVisFactor,
                                                int max_tokens = kVisMaxImageTokens);

// Decode, EXIF-orient, alpha-composite onto white, bicubic resize, and pack BF16 patches.
MuseProcessedImage preprocess_image_spec(const nlohmann::json& spec,
                                         int32_t token_offset = 0,
                                         int max_tokens = kVisMaxImageTokens);

// Fast header-only token count estimator for /v1/messages/count_tokens.
int32_t estimate_image_tokens(const nlohmann::json& spec,
                              int max_tokens = kVisMaxImageTokens);

// Direct raw-bytes helper.
MuseProcessedImage preprocess_image_bytes(const uint8_t* data, size_t len,
                                          int32_t token_offset = 0,
                                          int max_tokens = kVisMaxImageTokens);

} // namespace muse
