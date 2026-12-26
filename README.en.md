![pico-thor banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="DEPLOY_AGENT.md">Deployment Playbook</a> ·
  <a href="https://github.com/tu95/pico-thor/releases">Releases (v0.14.0)</a>
</p>

# pico-thor

Pure CUDA C++20 / PTX inference engine and dual-protocol server (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`) written from scratch for **NVIDIA DRIVE Thor / Jetson Thor** (Blackwell `sm_110a`, 14 SMs, 64 GiB unified memory).

## Core Technology & Principles

- **Strict Zero-Loss Principle**: Zero precision degradation beyond each model's official native format (`NVFP4` / `FP8_BLOCK128` / `BF16`) — no secondary quantization, no low-rank truncation, no KV-cache downcasting, 100% bit-exact greedy parity.
- **Zero-Dependency Native CUDA C++20 / `sm_110a` PTX**: Zero PyTorch or Python runtime dependencies, direct Hugging Face Safetensors loading, ready to run on stock DRIVE OS via bundled user-space CUDA 13.5.1 runtime and prebuilt binaries.
- **Blackwell Silicon Execution**: Custom 2-SM cooperative `cta_group::2` `tcgen05` GEMM and TMA FlashAttention-3, fused 27L/50L BF16 ViT vision encoders, lossless `DFlash-2 + Pairwise-DDTree + Suffix Automaton` speculative decoding, and Zero-LoRA register-fused orthogonal subspace abliteration (`--subspace`).
- **Unified Single / Dual-Thor `PP=2` & Web Console**: One binary runs both standalone and 2-node `PP=2` (`MSG_ZEROCOPY` + GPU 0-bit lossless wire codec), with a built-in `0.000 px` zero-jitter 7-tab Web Console (`:8000`) and zero-restart `0600` API key rotation.

---

## Verified Benchmarks (NVIDIA Thor `sm_110a` · 14 SMs)

### 1. Summary

| Model & Deployment | Native Precision & Features | Concurrency × Context | Cold Prefill | Peak Decode / Agent | VRAM / Node |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`1× Thor`) | `NVFP4` MoE · `FP8` Dense/KV · `BF16` QSA · 27L ViT | `4×262K` / `6×262K` | `8,966 – 8,089 tok/s` (`24K–256K`) | Solo `417.9` · 6-way `675.4 tok/s` | `36.9` / `42.6 GiB` |
| **Qwen4-35B-A3B** (`2× Thor PP=2`) | `L0..20` + `L21..39` · `2.5GbE+` Zero-Copy · 27L ViT | `8×262K` (`2.1M` KV) | `14,518.2 tok/s` (`128K` `8.77s`) | Solo `167.2` · 4-way `513.5 tok/s` | `~35 GiB` / node |
| **Muse-Glimmer-1.5-30B-Coder393** (`1× Thor`) | `BF16` Emb/Head/50L ViT/DF2 · `FP8` Attn · `NVFP4` MLP | `4×262K` Pure BF16 KV | `3,653 – 1,695 tok/s` (`4K–262K`) | Solo `95.5` · 4-way `143.5 tok/s` | `46.10 / 48.57 GiB` |
| **Muse-Glimmer-1.5-30B-NVFP4** (`1× Thor`) | 30B Dense · `W4A16` Attn · `W4A4` MLP · Pure BF16 KV | `1×1M (1,048,576)` | `3,668 – 2,207 tok/s` (`1K–64K`) | Solo Agent `165.2 tok/s` | `41.10 / 48.57 GiB` |

### 2. Per-Model Measured Results

#### `Qwen4-35B-A3B-NVFP4` — Single-Thor (`6×262K`)

| Workload | Measured Result |
| :--- | :--- |
| Cold Prefill (`24K / 34K / 136K / 205K / 256K`, `10/10` needle HIT) | **`8,966 / 8,865 / 8,488 / 8,297 / 8,089 tok/s`** (`256K` TTFT `32.16 s`) |
| Solo Decode (Code Edit / JSON / Tool Call / QA / Agent / Prose / Think) | **`417.9 / 231.8 / 213.9 / 158.8 / 156.6 / 153.6 / 149.3 tok/s`** |
| 6-Way Concurrent Aggregate (JSON / Agent / Code / Prose) | **`675.4 / 561.2 / 360.4 / 359.3 tok/s`** |

#### `Qwen4-35B-A3B-NVFP4` — Dual-Thor `PP=2` (`2.5GbE+` · `8×262K`)

| Workload | Measured Result |
| :--- | :--- |
| Cold Prefill (`64K / 128K`) | **`14,484.7 tok/s`** (`4.39 s`) / **`14,518.2 tok/s`** (`8.77 s`) |
| Decode (Solo `B=1` / 4-Way Aggregate) | **`167.2 tok/s`** / **`513.5 tok/s`** (`p95 = 44.0 ms`) |
| `4 Prefill + 4 Decode` Mixed / `127.5K` Warm Multi-Turn | Prefill **`6,353.8`** + Decode **`223.2 tok/s`** / **`127.5 tok/s`** (TTFT `0.16–0.21 s`) |

#### `Muse-Glimmer-1.5-30B-Coder393-EfficientThink` — Single-Thor (`4×262K` Pure BF16 KV + 50L Vision)

| Workload | Measured Result |
| :--- | :--- |
| Cold Prefill (`4K / 16K / 64K / 128K / 262K`, `5/5` needle HIT) | **`3,653 (peak 3,712) / 3,474 / 2,838 / 2,301 / 1,695 tok/s`** (`262K` `153.14 s`) |
| `262K` Warm Prefix Hit (`99.98%`) | TTFT **`229.0 ms`** |
| Solo Decode (Agent Edit / JSON / Code / `T=1.0` / Prose) | **`95.52 / 72.56 / 42.47 / 32.23 / 29.21 tok/s`** (100% bit-exact greedy) |
| `262K` Full-Context Decode / 4-Way Aggregate (JSON / Code `T=0` / `T=1`) | **`44.05` & `31.22 tok/s`** / **`143.5 / 103.2 / 92.6 tok/s`** |
| `50L` BF16 `ViT-G/14` Vision Encode (2× `840×420` OCR) | Encode **`126.8 ms`** · Decode **`106.3 tok/s`** |

#### `Muse-Glimmer-1.5-30B-NVFP4` — Single-Thor (`1×1M` Pure BF16 KV)

| Workload | Measured Result |
| :--- | :--- |
| Cold Prefill (`1K / 4K / 16K / 32K / 64K`, `7/7` needle HIT) | **`3,668 / 3,224 / 3,060 / 2,730 / 2,207 tok/s`** |
| Solo Decode (Agent Tool Stream / JSON / High-Effort / Code / Prose) | **`135.6–165.2 / 111.45 / 79.63 / 53.33–63.30 / 38.17 tok/s`** |

---

## Quick Start

```bash
git clone https://github.com/tu95/pico-thor.git && cd pico-thor
./scripts/setup_cuda13_thor.sh   # Fetch CUDA 13.5.1 runtime & prebuilt pico-qwen4 / pico-muse
```

- **Single-Thor Qwen4 (`4×262K`)**: `PICO_MODEL_DIR=... PICO_DFLASH2_DIR=... ./install_service.sh --qwen4`
- **Dual-Thor Qwen4 `PP=2` (`8×262K`)**: Node 1 `./install_service.sh --qwen4-pp1`, Node 2 `./install_service.sh --qwen4-pp2 --peer <NODE1_IP>:39655`
- **Single-Thor Muse (`Coder393 4×262K` / `1×1M`)**: `PICO_MUSE_MODEL_DIR=... PICO_MUSE_DFLASH2_DIR=... ./install_service.sh --muse`

Full model download links, HugePages profiles, client configs (Claude Code / Codex / Pi / Cursor), and autonomous agent deployment instructions live in **[`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)**. Release history lives in **[Releases](https://github.com/tu95/pico-thor/releases)**.

## License & Attribution

- License: [MIT](LICENSE) (see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)).
- **Engine & UI Attribution**:
  - Zero-framework CUDA architecture inspiration: [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (`https://github.com/Picom-code/pico-dgx-ds4`)
  - Web Console inspiration: [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`https://github.com/jesdga95/basalt`), [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) (`https://github.com/MiaAI-Lab/sparkDash`)
- **Open-Source Weights Attribution**:
  - [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4`)
  - [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) (`https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent`)
  - [`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) (`https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`)
  - [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (`https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4`) & [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
  - [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (`https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`)
