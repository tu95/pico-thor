# pico-muse Multimodal Vision & Ampere Port — Technical Notes

This PR completes the `Muse-Glimmer-1.5-30B-NVFP4` story in two ways:

1. **Native `50L ViT-G/14` multimodal vision** for `pico-muse` on Thor (`sm_110a`) — the official safetensors weights ship **1,159 vision tensors (~1.61 GiB)** that upstream `v0.11.0`/`v0.12.0` did not load (text-only path). This PR adds the full image pipeline: decode → preprocess → ViT encode → multimodal embedding injection, with prefix-cache-safe image KV.
2. **Ampere `sm_80` / `sm_86` source-level port** (A100 80 GB / RTX 3090) — a single source tree builds for both Blackwell (`-DMUSE_BLACKWELL_TARGET`) and Ampere via compile-time `#ifdef` branches.

All numbers below were measured on real hardware (NVIDIA DRIVE Thor 64 GB `sm_110a`, and A100 80 GB PCIe `sm_80`), model = `Muse-Glimmer-1.5-30B-NVFP4` + `5L DFlash-2` + `52L abliteration_edit.safetensors`, `1×1M` 100% BF16 KV.

---

## 1. Native `50L ViT-G/14` vision pipeline (Thor & Ampere shared)

### 1.1 Weight loading (`muse/weights.{cuh,cu}`)

- Loads the **1,159 vision tensors** from the official `Muse-Glimmer-1.5-30B-NVFP4` safetensors (~1.61 GiB), no conversion step.
- Mixed-precision vision weights: **MXFP8** (`F8_E4M3` mantissa + `UE8M0` per-32-column block scale) and **NVFP4**, decoded with the same bit-exact register-level routines as the text path.
- Pre-allocates a **448.44 MiB reusable workspace** for ViT activations; no per-image malloc in the hot path.

### 1.2 Image preprocessing (`muse/vision_prep.{hpp,cpp}`, host-side, `stb_image`)

- Full-format decode via `stb_image`, **EXIF orientation correction**, alpha compositing onto white background.
- Aspect-preserving resize to the ViT grid (`factor=28`), capped at **4096 fused vision tokens / 16384 patches**.
- `dt=2` temporal-dimension replication for still images (the ViT expects a video-shaped input).
- **`content_hash` LRU cache**: identical images are decoded/preprocessed once; repeated questions about the same image skip the prep stage entirely.

### 1.3 ViT encoder (`muse/vision.{cuh,cu}`, device-side)

- **13 global-attention layers + 37 window-attention layers (`32×32` windows)**, executed as segmented Tensor Core batched GEMM (`cublasGemmStridedBatchedEx`).
- `use_ij_pos_encoding` bilinear position-embedding interpolation for arbitrary resolutions; **NeoX 2D RoPE**.
- **`2×2` channel-wise Pixel Shuffle** merges the patch grid down to the LLM token grid; **`perception_emb_norm`** applied before injection.
- Works on both `sm_110a` (tcgen05 path) and `sm_80/sm_86` (mma.sync path) — see §2.

### 1.4 Engine integration (`muse/engine.{cuh,cu}`, `muse/main.cu`, `muse/chat_template.hpp`)

- `<|image_start|> + N×<|patch|> + <|image_end|>` spans are auto-expanded in the prompt; OpenAI `image_url` / `input_image` and Anthropic `image` blocks are both accepted.
- **Prefix-cache correctness**: the cached-KV key now includes `(token_offset, merged_tokens, content_hash)`, so different images at the same resolution can never collide, and multi-turn follow-ups about the same image hit the cached image+text KV (`cached_tokens > 0`).
- If image inputs arrive but no vision weights are loaded, the server returns a clean `invalid_request_error` instead of misbehaving.
- New CLI flag **`--test-vision`**: standalone ViT self-test (no model needed); `/health` now reports `"vision": true/false`.

### 1.5 Measured multimodal throughput (Thor 64 GB vs A100 80 GB)

| Workload | Thor `sm_110a` | A100 80GB `sm_80` | Ratio |
| :--- | :---: | :---: | :---: |
| Image OCR / recognition decode | `89 – 131.8 tok/s` | **`170.05 tok/s`** | ~1.3–1.9× |

---

## 2. Ampere `sm_80` / `sm_86` source-level port

A100 has no Blackwell-native FP4 Tensor Core (`tcgen05`); a naive fallback to table-lookup dequantization would gut decode bandwidth. This port instead rewrites the hot paths at source level:

### 2.1 Zero-lookup-table bit-exact dequantization (`muse/common.cuh`)

- Removes the `float lut[16]` and scalar `fp8_e4m3_to_f32` fallbacks entirely.
- `e2m1x8_to_f16x2`: pure integer bit-assembly + `__hmul2` — verified **16/16 zero-error** against the reference.
- `ue4m3_to_f16x2_u32`: verified **256/256 zero-error**.

### 2.2 Blackwell instruction isolation (`muse/kernels.cu`, `muse/weights.cu`)

- `MUSE_BLACKWELL_TARGET` guards all `tcgen05.mma` / `lt_nvfp4_gemm` code.
- `sm_80/sm_86` build uses `mma.sync.aligned.m16n8k16` and the Section-6b `k_target_gqa16_prefill_tc` FlashAttention-2 kernel, and skips `scales_swiz` (saves ~1.1 GiB VRAM).

### 2.3 Deterministic `Split-K=8` + 2-level register prefetch (`muse/kernels.cu`)

- A100's 124 SMs under-fill CTA waves on narrow tall matrices (`Wdn`, `qkvg`, `o_proj`).
- Fixed reduction-order deterministic `Split-K=8` guarantees **bit-identical output for `M=1` vs `M=16`**.
- Bare decode: `40.23 tok/s` → **`52.19–52.82 tok/s` (+31.3%)**.

### 2.4 W4A16 full `52L` dynamic ablation + 80 GB `mlp_down` BF16 pre-cache

- The request-level orthogonal-ablation hot switch (`"ablate": true/false`) is preserved on Ampere at full 52-layer fidelity.
- On 80 GB cards the idle VRAM is used to pre-dequantize all 52 `mlp_down` tensors (~12.9 GiB) to BF16 for faster prefill (and `mlp_gu` as well at 512K context).

### 2.5 Measured decode comparison (same model, same KV config)

| Workload | Thor 64GB `sm_110a` | A100 80GB PCIe `sm_80` | Ratio |
| :--- | :---: | :---: | :---: |
| Bare decode (`use_dflash=false, T=0`) | `16.49 tok/s` | **`52.19 tok/s`** (peak `52.82`) | **3.16×** |
| Code Dijkstra (`T=0, DDTree`) | `62.43 tok/s` (`AL 4.96`) | **`121.79 tok/s`** | **1.95×** |
| Code Quicksort (`T=1.0, DDTree`) | `76.10 tok/s` (`AL 6.22`) | **`112.64 tok/s`** | **1.48×** |
| JSON structured output (`T=0`) | `103.98 tok/s` (`AL 8.59`) | **`138.95 tok/s`** | **1.34×** |
| Technical prose (`T=0`) | `42.59 tok/s` (`AL 3.34`) | **`81.50 – 90.66 tok/s`** | **1.91–2.13×** |
| Deep reasoning (`effort=high, 1024`) | `82.77 tok/s` (`AL 6.81`) | **`149.95 tok/s`** | **1.81×** |
| Parallel tool calls (`3× tool_calls`) | `158.22 tok/s` (`AL 13.16`) | **`271.31 tok/s`** | **1.71×** |
| Multimodal image OCR / recognition | `89 – 131.8 tok/s` | **`170.05 tok/s`** | ~1.3–1.9× |
| Ablation switch (`ablate=true` vs `false`) | `73.96` vs `72.95 tok/s` (zero overhead) | `103.46 tok/s` | — |
| Cold prefill (`32K`) | `2,546.6 tok/s` (`13.97s`) | `1,884.3 tok/s` (`18.78s`) | Thor `W4A4` 1.35× faster |

Memory configs: Thor 64 GB needs `PICO_HUGEPAGES=24576` (48 GiB pool, `43.67 / 48.00 GiB` used) plus 10 GiB swap; A100 80 GB uses `56.16 / 79.28 GiB` (23.12 GiB headroom).

---

## 3. Build & test

### Thor (`sm_110a`, CUDA 13)

```bash
make muse -j$(nproc)          # default Makefile auto-detects compute_11x and defines -DMUSE_BLACKWELL_TARGET
make test-muse                # host unit tests (22,793,604 assertions, ASan+UBSan)
make test-muse-gpu            # GPU kernel equivalence checks
./build/pico-muse --test-vision   # ViT self-test (no model weights needed)
```

### Ampere (`sm_80` / `sm_86`, CUDA 12.x)

```bash
make muse -j$(nproc)          # default GENCODE = sm_80 + sm_86, no Blackwell defines
make test-muse
make test-muse-gpu
./build/pico-muse --test-vision
```

The default `Makefile` already targets `sm_80 + sm_86`; passing `compute_110a/sm_110a` in `GENCODE` automatically flips `-DMUSE_BLACKWELL_TARGET` on (existing `BLACKWELL_DEF` logic, unchanged).

---

## 4. SWA-2048 prefix-cache caveat (multi-turn clients)

`Muse-Glimmer-1.5` uses `39×SWA-2048 + 13×Full` mixed attention; `muse/engine.cu` requires strict prefix matching to protect the SWA-2048 ring-buffer state. When wiring Claude Code / Codex clients:

- If the previous turn emitted a `<|thought|>...` block, the client must send it back verbatim (`preserve_thinking`) or run `--effort off`; otherwise the prefix length changes and the whole prompt is recomputed (`cached_tokens=0`).

This is pre-existing upstream behavior, unchanged by this PR — documented here because multimodal multi-turn sessions make it much more visible.
