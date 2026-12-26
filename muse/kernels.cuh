#pragma once

#include "common.cuh"
#include "weights.cuh"

namespace muse {

// Shared cuBLASLt context for sm_110a BF16 & Native NVFP4 W4A4 prefill GEMMs
void lt_init();
void lt_set_tuning_phase(bool active);
void nvfp4_dequant_to_bf16(const Nvfp4Mat& W, __nv_bfloat16* dst, cudaStream_t st);
void profile_mlp_subkernels(const TargetLayerWeights& lw,
                            const __nv_bfloat16* next_in,
                            __nv_bfloat16* x_nrm,
                            __nv_bfloat16* x_res,
                            __nv_bfloat16* tmp_gu,
                            int T,
                            void* scratch,
                            cudaStream_t st);

// Embedding lookup from NVFP4 embed_tokens[V, 6656] + optional weightless RMSNorm + optional fused Layer-0 InputNorm!
void nvfp4_embed_lookup(const Nvfp4Mat& emb,
                        const int32_t* d_ids,
                        __nv_bfloat16* d_out,
                        int T,
                        bool apply_rms_norm,
                        cudaStream_t st,
                        const __nv_bfloat16* w_in0 = nullptr,
                        __nv_bfloat16* norm0_out = nullptr);

// NVFP4 linear: Y[M, N] = X[M, K] @ W[N, K]^T
//   - M == 1:    256-bit v8.u32 W4A16 GEMV (~255 GB/s on Thor)
//   - M == 2..64: W4A16 mma_f16 Tensor Core split-K inline dequant
//   - M > 64:    if use_w4a4_nvfp4 -> native sm_110a tcgen05 cuBLASLt W4A4 NVFP4 (336 TFLOPS)
//                else -> exact chunked dequant + cuBLASLt BF16 Tensor Core (exact W4A16)
void nvfp4_linear(const Nvfp4Mat& W,
                  const __nv_bfloat16* X,
                  __nv_bfloat16* Y,
                  int M,
                  void* scratch,
                  size_t scratch_bytes,
                  bool use_w4a4_nvfp4,
                  cudaStream_t st,
                  bool allow_pad128 = false,
                  bool use_alt_ws = false);

// Fused Target Attention-Out -> PostAttnNorm -> Residual -> PreFFNNorm -> PTX NVFP4 Quant
//   -> W4A4 MLP Gate+Up -> Fused SiLU+PTX NVFP4 Quant (0 m_mid DRAM!) -> W4A4 MLP Down
//   -> Fused Scale + PostFFNNorm + Residual + optional Next InputNorm
void target_fused_attn_to_mlp_to_next(const __nv_bfloat16* attn_out_proj,
                                      const __nv_bfloat16* w_post_attn,
                                      const __nv_bfloat16* w_pre_ffn,
                                      const Nvfp4Mat& Wgu,
                                      const Nvfp4Mat& Wdn,
                                      const __nv_bfloat16* w_post_ffn,
                                      const __nv_bfloat16* w_next_in,
                                      __nv_bfloat16* residual,
                                      __nv_bfloat16* next_norm_out,
                                      __nv_bfloat16* tmp_gu,
                                      int T,
                                      void* scratch,
                                      size_t scratch_bytes,
                                      cudaStream_t st,
                                      __nv_bfloat16* aux_concat_base = nullptr,
                                      int aux_tap_idx = -1,
                                      int aux_row_off = 0,
                                      const float* abl_u = nullptr,
                                      int abl_rank = 0,
                                      float abl_alpha = 0.0f,
                                      const float* d_abl_alpha = nullptr,
                                      const float* abl_v_attn = nullptr,
                                      float abl_s_attn = 0.0f,
                                      const float* abl_v_mlp = nullptr,
                                      float abl_s_mlp = 0.0f);

// Fused NVFP4 SwiGLU Gate+Up from a single fused [2*N, K] matrix (Meta QAT W4A4 tcgen05 or W4A16)
void nvfp4_silu_gate_up_fused(const Nvfp4Mat& Wgu,
                              const __nv_bfloat16* X,
                              __nv_bfloat16* Y,
                              __nv_bfloat16* tmp_gu, // [M_pad, 2*N]
                              int M,
                              void* scratch,
                              size_t scratch_bytes,
                              bool use_w4a4_nvfp4,
                              cudaStream_t st);

// Fused NVFP4 SwiGLU Gate+Up from separate Wg/Wu matrices (for DFlash-2 W4A16)
void nvfp4_silu_gate_up(const Nvfp4Mat& Wg,
                        const Nvfp4Mat& Wu,
                        const __nv_bfloat16* X,
                        __nv_bfloat16* Y,
                        __nv_bfloat16* tmp_gate_up,
                        int M,
                        void* scratch,
                        size_t scratch_bytes,
                        bool use_w4a4_nvfp4,
                        cudaStream_t st);

// NVFP4 LM Head -> FP32 logits[M, kVocab], with optional (output_multiplier + softcap=20.0)
void nvfp4_lm_head_f32(const Nvfp4Mat& W_lm,
                       const __nv_bfloat16* X,
                       float* logits,
                       int M,
                       void* scratch,
                       bool apply_transform,
                       cudaStream_t st);

// Zero-Logits-DRAM Fused Greedy LM Head + Exact Argmax (M = 1..48):
// Eliminates writing & reading 38.8 MB FP32 logits while producing 100.000% 0-bit identical argmax!
void nvfp4_lm_head_greedy_argmax(const Nvfp4Mat& W_lm,
                                 const __nv_bfloat16* X,
                                 int32_t* out_ids,
                                 int M,
                                 void* scratch,
                                 cudaStream_t st);

// Pure BF16 linear: Y[M, N] = X[M, K] @ W[N, K]^T (for DFlash2 conv_proj & selector hidden_proj)
void bf16_linear(const __nv_bfloat16* W,
                 const __nv_bfloat16* X,
                 __nv_bfloat16* Y,
                 int M, int N, int K,
                 cudaStream_t st);

// RMSNorm: Y = rmsnorm(X, eps) * (W ? W : 1)
void rmsnorm_bf16(const __nv_bfloat16* X,
                  const __nv_bfloat16* W,
                  __nv_bfloat16* Y,
                  int T, int H, float eps,
                  cudaStream_t st);

// Post-norm residual update: residual += rmsnorm(sub_out, w_post, post_eps)
void post_norm_residual_add(const __nv_bfloat16* sub_out,
                            const __nv_bfloat16* w_post,
                            __nv_bfloat16* residual,
                            int T, int H, float post_eps,
                            cudaStream_t st);

// Pre-norm helper fused with post-norm residual:
//   residual += rmsnorm(sub_out, w_post, post_eps);
//   norm_out  = rmsnorm(residual, w_next, next_eps);
void post_norm_add_pre_norm(const __nv_bfloat16* sub_out,
                            const __nv_bfloat16* w_post,
                            __nv_bfloat16* residual,
                            const __nv_bfloat16* w_next,
                            __nv_bfloat16* norm_out,
                            int T, int H, float post_eps, float next_eps,
                            cudaStream_t st);

// Target attention prep from fused QKVGate[T, 8704]:
//   weightless QK RMSNorm (eps=1e-5) + NeoX RoPE (if !is_full) + write Q[T,4096] & KV cache
void target_qk_norm_rope_store_fused(const __nv_bfloat16* qkvg_in, // [T, 8704]
                                     __nv_bfloat16* q_out,         // [T, 4096]
                                     __nv_bfloat16* k_cache,       // [cap, 2, 128]
                                     __nv_bfloat16* v_cache,       // [cap, 2, 128]
                                     int T, int pos_start, int cap,
                                     bool is_full,
                                     cudaStream_t st,
                                     const int* d_pos = nullptr,
                                     const int32_t* d_tree_depths = nullptr);

// Target GQA-16:1 FlashAttention (32 Q / 2 KV, head_dim=128, scale=kAttnScale)
//   - SWA layers (is_full=false): circular ring of size cap=4096, attends [max(0, pq-2047), pq]
//   - Global layers (is_full=true): linear buffer [0..pos_start+T-1], attends [0, pq]
//   - Optional tree verify mode (d_tree_depths & d_tree_masks != nullptr): exact ancestor mask!
void target_gqa_attention(const __nv_bfloat16* q,       // [T, 32, 128]
                          const __nv_bfloat16* k_cache, // [cap, 2, 128]
                          const __nv_bfloat16* v_cache, // [cap, 2, 128]
                          __nv_bfloat16* out,           // [T, 32, 128]
                          float* split_o,               // [T * 32 * 8 * 128]
                          float* split_ml,              // [T * 32 * 8 * 2]
                          int T, int pos_start, int cap,
                          bool is_full,
                          cudaStream_t st,
                          const int* d_pos = nullptr,
                          const int32_t* d_tree_depths = nullptr,
                          const uint64_t* d_tree_masks = nullptr,
                          const __nv_bfloat16* qkvg_gate_in = nullptr,
                          void* l2_win_scratch = nullptr,
                          size_t l2_win_scratch_bytes = 0);
void target_gqa_attention_ref(const __nv_bfloat16* q,
                              const __nv_bfloat16* k_cache,
                              const __nv_bfloat16* v_cache,
                              __nv_bfloat16* out,
                              int T, int pos_start, int cap,
                              bool is_full,
                              cudaStream_t st);

// In-place gated attention output reading Gate slice [4608..8703] from fused QKVGate[T, 8704]
void sigmoid_gate_mul_fused_inplace(__nv_bfloat16* out,           // [T, 4096]
                                    const __nv_bfloat16* qkvg_in, // [T, 8704]
                                    int T,
                                    cudaStream_t st);

// Exact FP32 argmax & top-K (K=16 or variable K <= 256) over logits[M, kVocab]
void argmax_rows_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t st);
void topk16_rows_f32(const float* logits,
                     int32_t* out_ids, float* out_vals,
                     float* tmp_vals, int32_t* tmp_ids,
                     int M, int V, cudaStream_t st);
void topk_var_rows_f32(const float* logits,
                       int32_t* out_ids, float* out_vals,
                       float* tmp_vals, int32_t* tmp_ids,
                       int M, int V, int K, cudaStream_t st);

// ============================================================================
// DFlash-2 Assistant Kernels (5L, H=6656, 32Q/8KV, blk=16, is_causal=false, SWA=2048)
// ============================================================================
void df_ctx_kv_store_fused(const __nv_bfloat16* kv_in,  // [T, 2048] = [K(1024), V(1024)]
                           const __nv_bfloat16* w_knorm,// [128] plain
                           __nv_bfloat16* k_ring,       // [4096, 8, 128]
                           __nv_bfloat16* v_ring,       // [4096, 8, 128]
                           int T, int pos_start,
                           cudaStream_t st);

void df_qkv_qk_norm_rope_fused(const __nv_bfloat16* qkv_in, // [16, 6144] = [Q(4096), K(1024), V(1024)]
                               __nv_bfloat16* q_buf,        // [16, 32, 128]
                               __nv_bfloat16* k_buf,        // [16, 8, 128]
                               __nv_bfloat16* v_buf,        // [16, 8, 128]
                               const __nv_bfloat16* w_qnorm,// [128] plain
                               const __nv_bfloat16* w_knorm,// [128] plain
                               int pos_anchor,
                               cudaStream_t st,
                               const int* d_pos = nullptr);

// Grouped dynamic 2-tap depthwise conv across 16-token block (group_size=16, 416 groups)
void df_grouped_conv(const __nv_bfloat16* x,     // [16, 6656]
                     const __nv_bfloat16* coeff, // [16, 2, 2, 416]
                     const __nv_bfloat16* base,  // [2, 2, 6656]
                     __nv_bfloat16* out,         // [16, 6656]
                     int side, int blk,
                     cudaStream_t st);

void df_grouped_conv_add_norm(const __nv_bfloat16* x,      // [16, 6656]
                              const __nv_bfloat16* coeff,  // [16, 2, 2, 416]
                              const __nv_bfloat16* base,   // [2, 2, 6656]
                              __nv_bfloat16* residual,     // [16, 6656] in/out
                              const __nv_bfloat16* norm_w, // [6656] or nullptr
                              __nv_bfloat16* norm_out,     // [16, 6656] or nullptr
                              int blk,
                              cudaStream_t st);

// Bidirectional-within-block (is_causal=false) SWA-2048 GQA-4:1 Attention (BF16 Tensor Core Split-K!)
void df_bidir_sliding_attn(const __nv_bfloat16* q_buf,  // [16, 32, 128]
                           const __nv_bfloat16* k_buf,  // [16, 8, 128]
                           const __nv_bfloat16* v_buf,  // [16, 8, 128]
                           const __nv_bfloat16* k_ring, // [4096, 8, 128]
                           const __nv_bfloat16* v_ring, // [4096, 8, 128]
                           __nv_bfloat16* out,          // [16, 32, 128]
                           float* split_o,              // [16 * 32 * 2 * 128]
                           float* split_ml,             // [16 * 32 * 2 * 2]
                           int pos_anchor, int blk,
                           cudaStream_t st,
                           const int* d_pos = nullptr);
void df_bidir_sliding_attn_ref(const __nv_bfloat16* q_buf,
                               const __nv_bfloat16* k_buf,
                               const __nv_bfloat16* v_buf,
                               const __nv_bfloat16* k_ring,
                               const __nv_bfloat16* v_ring,
                               __nv_bfloat16* out,
                               int pos_anchor, int blk,
                               cudaStream_t st);

// CandidateSelector autoregressive walk over 15 draft positions (greedy or temperature sampling)
void df_selector_walk(const __nv_bfloat16* pred_cb,   // [V, 256]
                      const __nv_bfloat16* succ_cb,   // [V, 256]
                      const __nv_bfloat16* sel_h,     // [15, 256]
                      const int32_t* cand_ids,        // [15, 16]
                      const float* unary_vals,        // [15, 16]
                      int32_t anchor_token,
                      bool greedy, float temperature,
                      const float* d_uniforms,        // [15] (if !greedy)
                      int32_t* draft_out,             // [15]
                      float* q_rows_out,              // [15, 16]
                      cudaStream_t st,
                      const int32_t* d_anchor = nullptr,
                      const int32_t* d_greedy = nullptr,
                      const float*   d_temp   = nullptr,
                      float score_scale       = 1.0f);

// Parallel 15-CTA pairwise transition probabilities for Pairwise-DDTree:
//   p0_out[16]              = P(cand[0, c] | anchor)
//   ptrans_out[14, 16, 16]  = P(cand[e, c] | cand[e-1, p])
void df_selector_pairwise_probs(const __nv_bfloat16* pred_cb, // [V, 256]
                                const __nv_bfloat16* succ_cb, // [V, 256]
                                const __nv_bfloat16* sel_h,   // [15, 256]
                                const int32_t* cand_ids,      // [15, 16]
                                const float* unary_vals,      // [15, 16]
                                int32_t anchor_token,
                                bool greedy, float temperature,
                                float* p0_out,                // [16]
                                float* ptrans_out,            // [14 * 16 * 16]
                                cudaStream_t st,
                                const int32_t* d_anchor = nullptr,
                                const int32_t* d_greedy = nullptr,
                                const float*   d_temp   = nullptr,
                                float score_scale       = 1.0f);

// Race-free SMEM-staged KV + in-place aux_concat compaction after accepted tree branch
void compact_tree_kv_and_aux(__nv_bfloat16* swa_k,
                             __nv_bfloat16* swa_v,
                             __nv_bfloat16* full_k,
                             __nv_bfloat16* full_v,
                             __nv_bfloat16* aux_concat,
                             const int32_t* d_accept_idx, // [n_commit], accept_idx[d] >= d
                             int base_pos,
                             int n_commit,
                             int max_ctx,
                             cudaStream_t st);

} // namespace muse
