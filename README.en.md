![pico-thor banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="DEPLOY_AGENT.md">Autonomous Agent Deploy Playbook</a> ·
  <a href="https://github.com/tu95/pico-thor/releases">Releases (`v0.14.0`)</a>
</p>

# pico-thor

A scratch-built pure CUDA C++20 / PTX inference runtime and production HTTP/SSE server for **NVIDIA DRIVE Thor / Jetson Thor** (Blackwell `sm_110a`, 64 GiB unified LPDDR5X). **Zero PyTorch, zero Python runtime dependencies, zero OS reflashing** — loads raw Hugging Face Safetensors directly and supports **both Single-Thor standalone deployment AND Dual-Thor `PP=2` pipeline-parallel deployment** from the **exact same prebuilt release (`v0.14.0`)**, with unified **Zero-LoRA Register-Fused Orthogonal Subspace Abliteration** across both engines:

1. **`Qwen4-35B-A3B-NVFP4` — Single-Thor Standalone & Dual-Thor `PP=2` Pipeline Parallel (Unified Binary `build/pico-qwen4`)**:
   - **Single-Thor Mode (`1× Thor` · `./serve-qwen4.sh`)**: Runs the full `256E top-8` MoE (`3B` active) + `QSA` sparse attention + `GDN` linear attention + `HC4` hyper-connections + **native BF16 27L ViT Multimodal Vision** + `DFlash2-Agent + Pairwise-DDTree + Online Suffix Automaton` on a single board (`4×`–`6×262K` continuous batching, **LoRA-free 26-layer (`L8–L33`) Rank-2 (2D) orthogonal subspace abliteration** in a standalone **`421 KiB` file / `416 KiB` VRAM** fused inline inside `HC4` registers across `52/52` sublayers with `0` LoRA GEMMs, `0` extra kernel launches, and `0` `NVFP4` re-quantization, plus built-in GPU Web Console & Benchmark UI).
   - **Dual-Thor `PP=2` Mode (`2× Thor` · `./serve-qwen4-pp.sh` over `2.5GbE / 5GbE / 10GbE`)**: Splits the 40 layers symmetrically across **Node 1 (`Stage 1 Worker`: L0..20 + PLE)** and **Node 2 (`Stage 2 Head`: L21..39 + 27L ViT + DFlash2-Agent + HTTP/WebUI `:8000`)** with `5+5` QSA KV pools, effortlessly hosting **`8 × 262,144` (`2.1M` total KV pool)** with `~12+ GiB` free VRAM per board. Powered by **Wave-C2 Unified-Memory `MSG_ZEROCOPY` + GPU-Fused 0-Bit Lossless Wire Codec** (`0.0 ms` CPU overhead, `-24.6%` wire bytes, startup `65,536`-pattern BF16 `memcmp == 0` self-test), reaching **`14,518.2 tok/s` `128K` cold prefill (`8.77s` for `128K`, `97.3%` of the 14-SM physical ceiling)**, **`167.2 tok/s`** solo `B=1` decode, and **`513.5 tok/s`** 4-way concurrent decode!
2. **`Muse-Glimmer-1.5-30B` (`NVFP4` `1×1M` & `Coder393` `4×262K` + `50L` Vision) — Single-Thor Full-Stack (`build/pico-muse` · `./serve-muse.sh`)**: Supports both Meta's `Muse-Glimmer-1.5-30B-NVFP4` (**`1M (1,048,576)` 100% BF16 KV**, `o_proj` at `99.44%` of silicon peak) and **`Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (100% zero secondary quantization: `4×262K` pure GPU BF16 KV 4-way concurrency + native `50L` BF16 `ViT-G/14` Vision in `126.8 ms` + 2-SM `tcgen05` `FP8_BLOCK128` GEMMs at `120.4 TFLOPS` & 2-SM TMA `FA3` at `94.8 TFLOPS`, reaching `95%+` of 14-SM silicon cold-prefill ceiling across `4K..262K`)**, with **LoRA-free 52-layer dual-branch Rank-1 (1D; engine supports Rank-1/2) orthogonal subspace abliteration (`abliteration_edit.safetensors`)** and native `<atem:function_calls>` parallel tool calling.

> **Zero-Precision-Loss Guarantee**: Every mode (Single-Thor and Dual-Thor `PP=2` inter-node wire transport) strictly preserves **100% native weight precision (`NVFP4` / `FP8_BLOCK128` / `BF16`) with zero lossy re-quantization, zero low-rank truncation, and `100% BIT-EXACT` (`0.000000`) greedy parity**. Release `v0.14.0` bundles **prebuilt `sm_110a` binaries (`pico-qwen4` + `pico-muse`) + user-space CUDA 13.5.1 runtime** for zero-compile setup even on stock CUDA 12.x units, serving native **OpenAI `/v1/chat/completions`** and **Anthropic Claude Code `/v1/messages`** endpoints out of the box.

| Deployment Mode & Launcher | Architecture & Native Precision | Slots × Context & Per-Node VRAM | Cold Prefill Speed | Decode / Agent Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **Single-Thor `Qwen4`**<br>`./serve-qwen4.sh`<br>(`1× Thor`) | **Qwen4-35B-A3B-NVFP4** (MoE 3B act)<br>FP8 Dense/KV · BF16 QSA · 27L BF16 ViT | **`4×262K`** (`36.9G`) / **`6×262K`** (`42.6G`)<br>Opt. `L2` GPU-RAM cache + `27L` Vision | **`8,966 → 8,089 tok/s`**<br>`24K → 256K` (`256K` in `32.16s`) | **`417.9 tok/s`** solo code edit · **`213.9`** tool call<br>**`561.2 tok/s`** 6× Agent · **`675.4`** 6× JSON |
| **Dual-Thor `Qwen4 PP=2`**<br>`./serve-qwen4-pp.sh`<br>(`2× Thor` · `2.5GbE+`) | **Qwen4-35B-A3B-NVFP4** (`L0..20` + `L21..39`)<br>`MSG_ZEROCOPY` + GPU 0-bit lossless wire codec | **`8×262K` (`2.1M` KV pool)**<br>Only `~34.5–35.8G / 48G` per node (`~12G` free) | **`14,485 → 14,518 tok/s`**<br>`64K` `4.39s` · **`128K` in `8.77s`** (`+71%`) | **`167.2 tok/s`** solo `B=1` · **`513.5 tok/s`** 4× batch<br>`4+4` mixed **`pf 6,354 + dec 223 tok/s`** |
| **Single-Thor `Muse 1.5` (1M)**<br>`./serve-muse.sh`<br>(`1× Thor`) | **Muse-Glimmer-1.5-30B-NVFP4** (30B Dense)<br>W4A16 Attn · W4A4 MLP · **100% BF16 KV** | **`1×1M (1,048,576)`** (`41.10 / 48.57G`)<br>`13.19G` BF16 KV + `8.79G` BF16 prefill cache | **`3,668 → 2,207 tok/s`**<br>`1K → 64K` (warm prefix `>50,000+ tok/s`) | **Bare `16.24` (`96.2%` BW) → DDTree `53–111`**<br>Agent / parallel tool streams **`133–165+ tok/s`** (`AL 12.7`) |
| **Single-Thor `Muse Coder393`**<br>`./serve-muse.sh`<br>(`1× Thor` · Multimodal `4×262K`) | **Muse-Glimmer-1.5-30B-Coder393** (0 re-quant)<br>`BF16` Emb/Head/50L ViT/5L DF2 · `FP8` Attn · `NVFP4` MLP | **`4×262K` Pure GPU BF16 KV** (`46.10 / 48.57G`)<br>`29.95G` native weights + `14.53G` BF16 KV (`L3=0`) | **`3,653 → 2,838 → 1,695 tok/s`** (`95%+` silicon)<br>`4K` `1.14s` · `64K` `23.09s` · **`262K` `153.1s`** (warm `229ms`) | **Solo Code `42.5` / Prose `29.2` / JSON `72.6` / Edit `95.5`**<br>**4-Way Batch `103.2–143.5 tok/s`** · 50L ViT **`126.8 ms`** |

---

## Table of Contents

1. [One-Click Copy-Paste Prompts for Coding Agents (Single-Thor / Dual-Thor PP=2 / Muse 1M)](#one-click-copy-paste-prompts-for-your-coding-agent-zero-compile-end-to-end)
2. [Verified Model, Drafter & Abliteration Download Directory](#verified-model-drafter--abliteration-download-directory-http-200-verified)
3. [Mode 1: Single-Thor Standalone Deployment (`1× Thor`: Qwen4-35B-A3B or Muse-Glimmer-1.5-30B)](#mode-1-single-thor-standalone-deployment-1-thor)
4. [Mode 2: Dual-Thor `PP=2` Pipeline-Parallel Complete Deployment Guide (`2× Thor` · Wave-C2 Zero-Copy)](#mode-2-dual-thor-pp2-pipeline-parallel-complete-deployment-guide-2-thor)
5. [Coding Agent Client Configurations (Claude Code / Codex / Pi / Cursor / Sub2API)](#client-connection-configs-identical-for-single-thor--dual-thor-pp2)
6. [Benchmarks & Architecture Deep Dives (Dual-Thor Wave-C2 / Single-Thor Qwen4 / Muse 1.5)](#benchmarks--architecture-deep-dives)

---

## One-Click Copy-Paste Prompts for Your Coding Agent (Zero-Compile, End-to-End)

Paste the prompt matching your hardware setup into **Claude Code / Codex / OpenClaw / Cursor / OpenCode / Pi** — your Agent will read [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) and execute the entire deployment autonomously:

### Option A: Single-Thor `Qwen4-35B-A3B` (`1× Thor` · `4×`–`6×262K` + Native Vision + Web Console)

```text
Follow Track A1 (Single-Thor Qwen4-35B-A3B) in https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md strictly to deploy and verify pico-qwen4 on this NVIDIA DRIVE Thor: mask any embedded storage-quota auto-cleaner service first, install the zero-compile Release v0.14.0 user-space CUDA 13.5.1 runtime and prebuilt pico-qwen4 binary, download RadixArk/Qwen4-35B-A3B-NVFP4 and dari-ai/Qwen4-35B-A3B-DFlash2-Agent (plus the standalone 421 KiB Release v0.14.0 qwen4-abliteration_edit.safetensors saved into models/Qwen4-35B-A3B-NVFP4/abliteration_edit.safetensors if I ask for uncensored mode), configure the 4×262K sweet-spot tier by default (or 6×262K if specified), install and start qwen4.service, verify http://<host>:8000/ Web UI, /health, /v1/messages, and speeds, and report the endpoints.
```

### Option B: Dual-Thor `PP=2` `Qwen4-35B-A3B` (`2× Thor` · `14,518 tok/s` Cold Prefill + `8×262K` Concurrency)

```text
Follow Track A2 (Dual-Thor PP=2 Qwen4-35B-A3B) in https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md strictly to deploy Wave-C2 zero-copy pipeline-parallel Qwen4 across Node 1 (<NODE1_IP>) and Node 2 (<NODE2_IP>): mask storage auto-cleaners on both nodes, run ./scripts/setup_cuda13_thor.sh (Release v0.14.0) and sudo ./scripts/tune_pp2_network.sh (SO_ZEROCOPY + EEE off) on both nodes, place RadixArk/Qwen4-35B-A3B-NVFP4 on both nodes (plus 421 KiB abliteration_edit.safetensors on both nodes if uncensored is requested) and dari-ai/Qwen4-35B-A3B-DFlash2-Agent on Node 2, install Stage 1 on Node 1 via ./install_service.sh --qwen4-pp1 (:39655) and Stage 2 on Node 2 via ./install_service.sh --qwen4-pp2 --peer <NODE1_IP> (:8000), verify /health (pp_stage=2), OpenAI + Anthropic endpoints, and measured throughput, and report back.
```

### Option C: Single-Thor `Muse-Glimmer-1.5-30B` (`1× Thor` · `Coder393 4×262K + 50L Vision` or `NVFP4 1×1M` BF16 KV + Zero-LoRA Abliteration)

```text
Follow Track B (Single-Thor Muse-Glimmer-1.5-30B) in https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md strictly to deploy and verify pico-muse on this NVIDIA DRIVE Thor: mask any embedded storage-quota auto-cleaner service first, install the zero-compile Release v0.14.0 user-space CUDA 13.5.1 runtime and prebuilt pico-muse binary, download Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink (4×262K + 50L Vision + bundled BF16 DFlash-2, or meta-models/Muse-Glimmer-1.5-30B-NVFP4 + assistant if 1×1M is requested) plus the single 6.7 MB OpenUncensored abliteration_edit.safetensors file (direct or hf-mirror.com, no proxy), configure 24870 HugePages (48.57 GiB), install and start muse.service, verify /health (orthogonal_subspace=true), OpenAI tool calls, Anthropic /v1/messages, and throughput, and report the client connection configs.
```

---

## Verified Model, Drafter & Abliteration Download Directory (`HTTP 200` Verified)

> **Download Rule**: Unset proxy env vars (`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY` and pass `--noproxy '*'`) before downloading weights; set `export HF_ENDPOINT="https://hf-mirror.com"` if direct Hugging Face routing is throttled.

| Stack | Role | Placement (Single / Dual `PP=2`) | Size / VRAM | Direct Hugging Face URL | Mirror URL (`hf-mirror.com`) | Flag / Env Var |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Qwen4** | **35B-A3B NVFP4 Target** | Single: Required; `PP=2`: **Both Node 1 & Node 2** *(each loads only its stage layers)* | `~23 GB` disk | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-NVFP4` | `--model` / `PICO_MODEL_DIR` |
| **Qwen4** | **DFlash2-Agent v3 Drafter** | Single: Recommended; `PP=2`: **Node 2 only** | `~754 MB` disk | [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) | `https://hf-mirror.com/dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `--dflash2` / `PICO_DFLASH2_DIR` |
| **Qwen4** | **26L Zero-LoRA Rank-2 Subspace Tensor** | Optional (auto-loaded in `$MODEL_DIR/`; `PP=2`: **place on BOTH Node 1 & 2**) | **`421 KiB` single file** / **`416 KiB` VRAM** | [`Release v0.14.0 / qwen4-abliteration_edit.safetensors`](https://github.com/tu95/pico-thor/releases/download/v0.14.0/qwen4-abliteration_edit.safetensors)<br>*(Eliminates 138 MB LoRA dir; or extract via `scripts/extract_qwen4_subspace.py`)* | Same (`421 KiB`) | `--subspace` / `PICO_QWEN4_SUBSPACE` |
| **Muse Coder393** | **30B Coder393 Target + 50L ViT + BF16 DF2** | Single `4×262K` Multimodal Recommended (0 secondary quant) | `~29.6 GB` disk (includes `assistant/`) | [`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) | `https://hf-mirror.com/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` | `--model` & `--dflash2` |
| **Muse 1.5** | **30B NVFP4 `1M` Target** | Single `1×1M` Tier: Required | `~15.8 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `--model` / `PICO_MUSE_MODEL_DIR` |
| **Muse 1.5** | **5L DFlash-2 Drafter (`1M` Tier)** | Single `1×1M` Tier: Recommended (`3.8×–10×` lossless speedup) | `~1.74 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `--dflash2` / `PICO_MUSE_DFLASH2_DIR` |
| **Muse (All)** | **52L Zero-LoRA Dual-Branch Rank-1 Tensor** | Single: Optional (`99%→5%` refusals, `MMLU` 0-loss; works on `Coder393` & `1M`) | **`6.7 MB` single file** / **`2.64 MiB` VRAM** | [`OpenUncensored/.../abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)<br>*(Download ONLY this 6.7 MB file into `$MODEL_DIR/`, NOT the 60 GB BF16 shards!)* | `https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors` | `--subspace` / `PICO_MUSE_SUBSPACE` |

---

## Mode 1: Single-Thor Standalone Deployment (`1× Thor`)

If you are deploying on **1** NVIDIA DRIVE Thor / Jetson Thor, complete setup takes 2 steps:

### Step 1: Mask Embedded Storage Auto-Cleaners & Install Zero-Compile `v0.14.0` Runtime + Binaries

> **Important**: Stock DRIVE OS images often run `*partition*manager*.service`, which automatically deletes unrecognised directories when disk usage crosses ~50%. Mask it before downloading weights (`install_service.sh` also enforces this guard):

```bash
for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}'); do
  sudo systemctl stop "$u" && sudo systemctl mask "$u"
done

git clone https://github.com/tu95/pico-thor.git && cd pico-thor

# Zero OS flash, zero compile: installs ./cuda13/ runtime + BOTH ./build/pico-qwen4 and ./build/pico-muse!
./scripts/setup_cuda13_thor.sh
# (Optional: pass --with-toolkit && make -j$(nproc) only if modifying C++/CUDA source code locally)
```

### Step 2A: Launch Single-Thor `Qwen4-35B-A3B` (`4×`–`6×262K` + Native Vision + Web Console)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# Optional mirror: export HF_ENDPOINT="https://hf-mirror.com"

mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir models/Qwen4-35B-A3B-DFlash2-Agent
# Optional (LoRA-free 26L Rank-2 orthogonal subspace abliteration, single 421 KiB file auto-loaded from MODEL_DIR!):
curl --noproxy '*' -fSL \
  https://github.com/tu95/pico-thor/releases/download/v0.14.0/qwen4-abliteration_edit.safetensors \
  -o models/Qwen4-35B-A3B-NVFP4/abliteration_edit.safetensors

# 1) Verify 79 lossless sm_110a kernels
./build/pico-qwen4 --test-kernels

# 2) Install & start persistent qwen4.service (4×262K sweet spot; auto-loads abliteration_edit.safetensors if present; set PICO_QWEN4_SUBSPACE=off for stock alignment; use PICO_MAX_SLOTS=6 PICO_HUGEPAGES=24576 for 6×262K)
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh --qwen4

# (Or run in foreground: sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh && PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" ./serve-qwen4.sh)
```

### Step 2B: Launch Single-Thor `Muse-Glimmer-1.5-30B` (`Coder393 4×262K + 50L Vision` or `NVFP4 1×1M` BF16 KV + Zero-LoRA Abliteration)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

# Option B1 (Recommended Multimodal Coding Flagship): Muse-Coder393 (4×262K Pure GPU BF16 KV + 50L BF16 Vision + Bundled BF16 DFlash-2)
mkdir -p models/muse-coder393
huggingface-cli download Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
  --local-dir models/muse-coder393
curl --noproxy '*' -fSL \
  "${HF_ENDPOINT:-https://huggingface.co}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors" \
  -o models/muse-coder393/abliteration_edit.safetensors

PICO_MUSE_MODEL_DIR="$PWD/models/muse-coder393" \
PICO_MUSE_DFLASH2_DIR="$PWD/models/muse-coder393/assistant" \
PICO_EFFORT=low PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=24870 \
./install_service.sh --muse

# Option B2 (Single-Slot 1M Ultra-Long Context): Meta Official Muse-NVFP4 (1×1M = 1,048,576 100% BF16 KV)
# mkdir -p models/muse-glimmer-1.5
# huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4
# huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4-assistant
# curl --noproxy '*' -fSL "${HF_ENDPOINT:-https://huggingface.co}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors" -o models/muse-glimmer-1.5/abliteration_edit.safetensors
# PICO_MUSE_ROOT="$PWD/models/muse-glimmer-1.5" PICO_EFFORT=low PICO_MAX_SLOTS=1 PICO_MAX_CONTEXT=1048576 PICO_HUGEPAGES=24870 ./install_service.sh --muse
```

---

## Mode 2: Dual-Thor `PP=2` Pipeline-Parallel Complete Deployment Guide (`2× Thor`)

When you have **2** NVIDIA DRIVE Thor / Jetson Thor boards, the **exact same `build/pico-qwen4` binary** natively runs **Wave-C2 Zero-Copy `PP=2` Pipeline Parallelism**, splitting the 40-layer `Qwen4-35B-A3B` model symmetrically across two nodes to double compute throughput and expand KV capacity to **`8 × 262,144` (`2.1M` tokens)** with generous VRAM headroom on both machines:

### 1. Dual-Thor `PP=2` Topology & Stage Responsibilities

```text
                      2.5GbE / 5GbE / 10GbE Direct Cable or Switch
 ┌───────────────────────────────────────┐        ┌───────────────────────────────────────────────────┐
 │  Node 1 — Stage 1 Worker (--stage 1)  │        │  Node 2 — Stage 2 Head (--stage 2 --peer Node1)   │
 │  systemd: qwen4-pp1.service           │        │  systemd: qwen4.service                           │
 │  Internal pipeline port: TCP :39655   │        │  Public API & Web Console: HTTP/SSE :8000         │
 ├───────────────────────────────────────┤        ├───────────────────────────────────────────────────┤
 │ • Embedding + Layers 0..20 (21L)      │ =====> │ • Layers 21..39 (19L) + Final Norm + LM Head      │
 │ • Per-Layer Embeddings (PLE cache)    │  Wave  │ • Native BF16 27L ViT Multimodal Vision Encoder   │
 │ • First 5 QSA KV layers (8 × 262,144) │   C2   │ • Last 5 QSA KV layers (8 × 262,144)              │
 │ • Skips DFlash2 & ViT weights         │ <===== │ • DFlash2-Agent DDTree Drafter + Sampler + Web UI │
 │ • VRAM used ~34.5 / 48 GiB (13G free) │        │ • VRAM used ~35.8 / 48 GiB (12G free)             │
 └───────────────────────────────────────┘        └───────────────────────────────────────────────────┘
            ▲ Unified-Memory SO_ZEROCOPY / MSG_ZEROCOPY (zc=1) + GPU Async 0-bit Lossless Wire Codec (-24.6% bytes, 0.0ms CPU)
```

### 2. Hardware, Network & Weight Prerequisites

1. **Inter-Node Network (`2.5GbE / 5GbE / 10GbE` Recommended)**:
   - Connect Node 1 (`<NODE1_IP>`, e.g. `10.0.0.1`) and Node 2 (`<NODE2_IP>`, e.g. `10.0.0.2`) via a **direct Ethernet cable** or a **2.5G / 10G switch** (onboard Ethernet or plug-and-play Realtek `r8152` USB 3.2 `2.5GbE / 5GbE` adapters both work great; `1GbE` works functionally, while `2.5GbE+` unlocks the full **`14,518 tok/s`** cold prefill ceiling — verify link speed `>= 2500Mb/s` via `ethtool <iface> | grep Speed`).
   - **Port direction**: Node 2 initiates outbound TCP connections to Node 1 on `:39655`; external API clients and browsers connect **only to Node 2 on `:8000`**.
2. **Weights Placement**:
   - **Node 1 (`Stage 1 Worker`)**: Needs only `models/Qwen4-35B-A3B-NVFP4` (automatically loads only `L0..20 + PLE` into VRAM).
   - **Node 2 (`Stage 2 Head`)**: Needs `models/Qwen4-35B-A3B-NVFP4` **AND** `models/Qwen4-35B-A3B-DFlash2-Agent` (automatically loads only `L21..39 + lm_head + ViT + DFlash2` into VRAM).
   - **Optional Zero-LoRA Rank-2 Subspace**: If enabling abliteration, place the same `421 KiB` `abliteration_edit.safetensors` inside `models/Qwen4-35B-A3B-NVFP4/` on **both** Node 1 and Node 2 (`serve-qwen4-pp.sh` auto-detects and loads it).

### 3. Step-by-Step Dual-Thor `PP=2` Commands (`systemd` or Foreground CLI)

#### Step 1 (Run on BOTH Node 1 and Node 2): Install Runtime & Apply `SO_ZEROCOPY` + EEE-Off NIC Tuning

```bash
# 1. Mask embedded storage-quota auto-cleaners
for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}'); do
  sudo systemctl stop "$u" && sudo systemctl mask "$u"
done

# 2. Clone repo & install zero-compile CUDA 13.5.1 runtime + prebuilt build/pico-qwen4 (v0.14.0)
git clone https://github.com/tu95/pico-thor.git && cd pico-thor
./scripts/setup_cuda13_thor.sh

# 3. Configure Linux SO_ZEROCOPY (net.core.optmem_max=4194304) & disable NIC Energy-Efficient Ethernet (EEE) stalls
sudo ./scripts/tune_pp2_network.sh

# 4. Run 79-kernel sm_110a self-test
./build/pico-qwen4 --test-kernels
```

*(Ensure `models/Qwen4-35B-A3B-NVFP4` is downloaded on **both** nodes — or download once on Node 2 and copy over LAN via `rsync -avP models/Qwen4-35B-A3B-NVFP4/ <user>@<NODE1_IP>:$PWD/models/Qwen4-35B-A3B-NVFP4/` — and `models/Qwen4-35B-A3B-DFlash2-Agent` is present on **Node 2**.)*

#### Step 2 (Run on Node 1): Start `Stage 1 Worker` (`qwen4-pp1.service` · TCP `:39655`)

**Option A — Persistent `systemd` service (Recommended; auto-applies `24576` HugePages + `tune_pp2_network.sh` on boot):**
```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_MAX_SLOTS=8 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=24576 \
PICO_PP_PORT=39655 \
./install_service.sh --qwen4-pp1
# (Optional whitelist: add PICO_PP_ALLOW_PEER="<NODE2_IP>" to restrict :39655 strictly to Node 2)
```

**Option B — Foreground CLI:**
```bash
sudo ./scripts/tune_pp2_network.sh
sudo PICO_HUGEPAGES=24576 ./ensure_hugepages.sh
./serve-qwen4-pp.sh --stage 1 --model "$PWD/models/Qwen4-35B-A3B-NVFP4" --pp-port 39655
```

Wait until logs show `[pico-qwen4-pp2] GPU 0-bit lossless wire codec self-test PASSED (memcmp==0)` and `[pico-qwen4-pp2] Stage 1 listening on 0.0.0.0:39655`.

#### Step 3 (Run on Node 2): Start `Stage 2 Head` (`qwen4.service` · HTTP/SSE & Web UI `:8000`)

Replace `<NODE1_IP>` below with Node 1's actual LAN IP:

**Option A — Persistent `systemd` service (Recommended):**
```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_MAX_SLOTS=8 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=24576 \
PICO_PORT=8000 \
./install_service.sh --qwen4-pp2 --peer <NODE1_IP>:39655
```

**Option B — Foreground CLI:**
```bash
sudo ./scripts/tune_pp2_network.sh --peer <NODE1_IP>
sudo PICO_HUGEPAGES=24576 ./ensure_hugepages.sh
./serve-qwen4-pp.sh \
  --stage 2 \
  --peer <NODE1_IP>:39655 \
  --model "$PWD/models/Qwen4-35B-A3B-NVFP4" \
  --dflash2 "$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
  --port 8000
```

#### Step 4: Verify Dual-Thor `PP=2` Health & Throughput

```bash
# 1. Confirm health returns "status":"ok", "pp_stage":2, "version":"0.14.0-cpp"
curl --noproxy '*' -s http://<NODE2_IP>:8000/health | python3 -m json.tool

# 2. Inspect full topology metadata ("pp_stage":2, "pp_split":21, "max_slots":8, "max_context":262144)
curl --noproxy '*' -s http://<NODE2_IP>:8000/get_server_info | python3 -m json.tool

# 3. Run standardized streaming benchmark (or open http://<NODE2_IP>:8000/ in your browser and press 'B'!)
python3 scripts/thor_bench.py http://<NODE2_IP>:8000/v1 qwen4-35b-a3b --no-thinking
```

### 4. Dual-Thor `PP=2` CLI & Environment Parameter Reference

| CLI Flag | Environment Variable | Default | Node | Description |
| :--- | :--- | :---: | :---: | :--- |
| `--pp-stage` | `PICO_PP_STAGE` | `0` | All | `0` = Single-Thor standalone (default); `1` = Stage 1 Worker; `2` = Stage 2 Head (`:8000`) |
| `--pp-peer` | `PICO_PP_PEER` | *(Req.)* | Node 2 | Stage 1 hostname or IPv4 `HOST[:PORT]` (e.g. `10.0.0.1` or `10.0.0.1:39655`) |
| `--pp-bind` | `PICO_PP_BIND` | `0.0.0.0` | Node 1 | Stage 1 TCP bind address |
| `--pp-port` | `PICO_PP_PORT` | `39655` | Node 1 & 2 | Stage 1 internal pipeline TCP port |
| `--pp-allow-peer` | `PICO_PP_ALLOW_PEER` | *(Any)* | Node 1 | Optional IPv4 whitelist restricting which peer IP can connect to Stage 1 |
| `--pp-token` | `PICO_PP_TOKEN` | *(None)* | Node 1 & 2 | Optional shared secret enabling 36-byte SHA-256 constant-time handshake on `:39655` |
| `--pp-split` | `PICO_PP_SPLIT` | `21` | Node 1 & 2 | Split layer `20..23` (must match on both nodes; `21` gives symmetric `5+5` QSA KV balance) |
| `--pp-chunk` | `PICO_PP_CHUNK` | `3072` | Node 2 | Cold prefill micro-batch chunk size (`3072` = `4×768` full HC4 tiles) |
| `--pp-depth` | `PICO_PP_DEPTH` | `8` | Node 2 | Rolling async prefill pipeline window depth (`2..12`) |
| `--pp-mixed-chunk` | `PICO_PP_MIXED_CHUNK` | `1024` | Node 2 | Mixed prefill+decode chunk size for low-jitter concurrent decoding |
| `--pp-wire-mode` | `PICO_PP_WIRE_MODE` | `gpu` | Node 1 & 2 | Inter-node activation codec: `gpu` (default, async 0-bit lossless + `MSG_ZEROCOPY`), `raw`, or `cpu` |

### 5. Operational Notes & Switching Back to Single-Thor

- **Automatic Reconnect**: If Node 1 restarts or the cable briefly flaps, Stage 2 transparently reconnects and resynchronizes prefix-cache state without requiring manual ordered restarts.
- **Troubleshooting Link Speed**: If cold prefill plateaus below `10,000 tok/s`, check `ethtool <iface> | grep Speed` on both nodes to verify the cable/switch negotiated `2500Mb/s` (or `5000/10000Mb/s`) rather than `100Mb/s` or `1000Mb/s`, and verify `cat /proc/sys/net/core/optmem_max` is `4194304` (`zc=1` in Stage 1 logs).
- **One-Command Switch Back to Single-Thor**: Run `./install_service.sh --qwen4` on Node 2 to revert `qwen4.service` to Single-Thor mode, and `sudo systemctl disable --now qwen4-pp1.service` on Node 1.

---

## Client Connection Configs (Identical for Single-Thor & Dual-Thor `PP=2`)

Point clients to `http://<THOR_IP>:8000` (use **Node 2's IP** when running Dual-Thor `PP=2`). Both `pico-qwen4` (`qwen4-35b-a3b`, `262144` ctx) and `pico-muse` (`muse-glimmer-1.5-30b`, `1048576` ctx) natively serve **OpenAI `/v1/chat/completions`** AND **Anthropic Claude Code `/v1/messages` + `/v1/messages/count_tokens`**:

### 1. Claude Code (Direct Native `/v1/messages` — Zero Proxy Required!)
```bash
# Direct to Qwen4-35B-A3B (Single-Thor or Dual-Thor PP=2 Node 2, 262K + Vision):
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
export ANTHROPIC_SMALL_FAST_MODEL="qwen4-35b-a3b"
claude

# Or direct to Muse-Glimmer-1.5-30B (1M BF16 context): set ANTHROPIC_MODEL="muse-glimmer-1.5-30b"
```

### 2. OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
model = "qwen4-35b-a3b" # or "muse-glimmer-1.5-30b"
model_provider = "pico-thor"
model_reasoning_effort = "low" # "low" | "medium" | "high" | "xhigh"

[model_providers.pico-thor]
name = "pico-thor"
base_url = "http://<THOR_IP>:8000/v1"
env_key = "PICO_API_KEY"
wire_api = "chat"
```

### 3. Pi Coding Agent (`~/.pi/agent/models.json`)
```json
{
  "providers": {
    "pico-thor": {
      "baseUrl": "http://<THOR_IP>:8000/v1",
      "apiKey": "pico-thor",
      "api": "openai-completions",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B A3B (Thor Single / Dual-Thor PP=2 262K + Vision)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 262144,
          "maxTokens": 32768
        },
        {
          "id": "muse-glimmer-1.5-30b",
          "name": "Muse Glimmer 1.5 30B (Thor 1M BF16)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 1048576,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### 4. Cursor / Cline / Roo Code / OpenCode & Per-Request Abliteration API
- **Cursor / Cline / Roo Code**: Select `OpenAI Compatible`, Base URL `http://<THOR_IP>:8000/v1`, Model ID `qwen4-35b-a3b` (or `muse-glimmer-1.5-30b`).
- **Dynamic Per-Request Abliteration (`pico-muse`, Zero CUDA Graph Recapture)**: Pass `"ablate": false` on any single JSON request to revert to 100% stock Meta weights, or `"ablate": true` / `"ablate_alpha": 1.0` for `OpenUncensored` 52L pre-postnorm abliteration.
- **Production Security Hardening & Zero-Restart API Key Rotation (`v0.14.0`, Both Engines)**:
  - **Zero-Jitter 7-Tab Unified Web Console (`http://<THOR_IP>:8000/`)**: Both `pico-qwen4` and `pico-muse` serve the same `0.000 px` zero-layout-shift console (4-KPI hero ribbon + `Requests | Slots | Hardware | Logs | Benchmark | API & Key | Inspector` + `en/zh/es/ru` locales + one-click Coding Agent setup snippets).
  - **`0600` Key File & Live Atomic Rotation (`--api-key-file` / `PICO_API_KEY_FILE`)**: Start with `install -m 600 <(openssl rand -hex 24) ./api.key && PICO_API_KEY_FILE="$PWD/api.key" ./install_service.sh --qwen4` for `250 ms` mtime hot-reload and one-click zero-restart rotation directly from the **`API & Key`** tab (`O_NOFOLLOW` `0600` temp file + `fsync` + atomic `rename`, zero dropped streams or KV flush).
  - **Defense-in-Depth HTTP & Pipeline Hardening**: Strict `Content-Security-Policy` / `X-Frame-Options: SAMEORIGIN` / `nosniff` / `no-referrer`, CORS isolation between `/v1/*` agent routes and same-origin WebUI/admin/transcript routes, `Sec-Fetch-Site` + `Origin == Host` + `Content-Type: application/json` + `x-pico-admin: 1` CSRF defense, length-hiding SHA-256 constant-time key verification (rejecting `?key=` URL query leaks), `O_NOFOLLOW` symlink-refusing static asset confinement, default-off remote/local image fetch (preventing SSRF & LFI) with `36 MP` pre-decode image-bomb checks + `144 MP` global pixel semaphore, and `--pp-token` SHA-256 `PP=2` Stage-1 handshake & vision-grid bounds enforcement.

---

## Benchmarks & Architecture Deep Dives

### 1. Dual-Thor `PP=2` Wave-C2 Zero-Copy Pipeline Parallelism (`2× Thor` · `2.5GbE` · `8×262K` · 100% 0-Bit Lossless)

Wave-C2 introduces two zero-loss innovations tailored for Thor's unified LPDDR5X architecture:
1. **GPU-Fused Bijective 0-Bit Lossless Wire Codec (`src/pp_wire.hpp`)**: Runs asynchronously on dedicated `stream_tx_dma` / `stream_rx_dma` (`< 0.35 ms`), applying a bijective 1-bit rotate (`lo8` mantissa+sign / `hi8` IEEE exponent) + cross-stream 4-bit exponent delta coding (`[-7..+7]` nibbles with `0x8` raw escape) over `[T, 4, 2048]` BF16 hyper-connection activations. Eliminates all CPU OpenMP packing threads (**`0.0 ms` CPU time, zero CPU LPDDR5X bandwidth contention**), shrinks `T=3072` wire payloads from `41.9 MB` to **`31.6 MB` (`-24.6%`)**, and self-verifies `memcmp == 0` across all `65,536` BF16 bit patterns at startup.
2. **Unified-Memory `SO_ZEROCOPY / MSG_ZEROCOPY` (`zc=1`) + Memoized BF16 Prefill Expansion**: `cudaHostAllocMapped` ring buffers transmit directly via NIC SG-DMA with `MSG_ERRQUEUE` completion reaping, while half-model VRAM headroom caches expanded BF16 `HC4 / QSA / Shared-MoE` projections alongside a 16-bank shared-memory expert histogram (`k_pp_hist`), reaching **`97.3%` of the 14-SM `PP=2` physical ceiling (`~14,890 tok/s`)**:

| Benchmark (`Qwen4-35B-A3B-NVFP4` · `100% BIT-EXACT` Parity) | Single-Thor (`6×262K`) | Initial `PP=2` (CPU Wire) | **Dual-Thor `PP=2` Wave-C2 (`v0.12.0`)** | Gain |
| :--- | ---: | ---: | ---: | :--- |
| **`64K` Cold Prefill (`cached=0`)** | `~8,650 tok/s` (`7.57 s`) | `13,892.0 tok/s` (`4.58 s`) | **`14,484.7 tok/s` (`4.39 s`)** | **`+67.5%`** vs Single / `-187.6 ms` |
| **`128K` Cold Prefill (`cached=0`)** | `~8,500 tok/s` (`15.42 s`) | `13,991.0 tok/s` (`9.10 s`) | **`14,518.2 tok/s` (`8.77 s`)** | **`+70.8%`** vs Single / `-330.5 ms` |
| **Per-Chunk (`T=3072`) CPU Pack Time / Wire Size** | — | `8.8 ms` CPU / `32.4 MB` | **`0.0 ms` CPU** / **`31.6 MB`** (`293.7 MB/s`) | **Zero CPU contention (`zc=1`)** |
| **Solo `B=1` Decode (`DFlash2-Agent` DDTree)** | `156.6 tok/s` | `140.7 tok/s` | **`167.2 tok/s`** | **`+18.8%`** vs initial `PP=2` |
| **4-Way Concurrent Decode Aggregate** | `397.4 tok/s` | `468.0 tok/s` | **`513.5 tok/s`** (`p95=44.0 ms`) | **`+29.2%`** vs Single-Thor |
| **`4 Prefill + 4 Decode` Mixed Workload** | — | — | **Prefill `6,353.8` + Decode `223.2 tok/s`** | Smooth interleaved pacing |
| **Live `127.5K` Multi-Turn Session (Warm Prefix)** | — | — | **TTFT `0.16–0.21 s` · Decode `127.5 tok/s`** | **`8 × 262,144` resident** |

---

### 2. Single-Thor `Qwen4-35B-A3B-NVFP4` Built-in GPU Console & Standalone Benchmarks

Open `http://<thor-ip>:8000/` in your browser (served directly by `pico-qwen4` in both Single-Thor and Dual-Thor Stage 2 modes):

![pico-thor Web Dashboard](assets/ui-dashboard-en.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>Built-in Benchmark (shortcut <code>B</code>)</b>: Run Decode concurrency sweeps (<code>×1</code>–<code>×16</code>, 4 thinking effort levels) and cold Prefill sweeps (<code>4K</code>–<code>256K</code>) right in the browser</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>Request Inspector (<code>/api-monitor</code>)</b>: Inspect live prompts, reasoning traces, tool calls, answers, and per-request latency</p>
    </td>
  </tr>
</table>

| Single-Thor `6×262K` Workload | Legacy `RadixArk` | **`DFlash2-Agent` + P1–P3** | Gain |
| --- | ---: | ---: | ---: |
| **Solo Agent Turn / Tool Call (wall)** | `72.8` / `95.2 tok/s` | **`156.6`** / **`213.9 tok/s`** | **`+115.1%`** / **`+124.7%`** |
| **Solo Code Edit (dec / wall)** | `287.3` / `226.0 tok/s` | **`417.9`** / **`329.3 tok/s`** | **`+45.5%`** |
| **Solo Prose / ZH / ZH-Think / JSON** | `108.8` / `139.9` / `101.0` / `200.1` | **`153.6`** / **`158.8`** / **`149.3`** / **`231.8 tok/s`** | **`+13.5% ~ +47.8%`** |
| **6× Batch (Agent wall / Code / Prose / JSON)** | `271.3` / `317.2` / `334.2` / `636.5` | **`561.2`** / **`360.4`** / **`359.3`** / **`675.4 tok/s`** | **`+6.1% ~ +106.9%`** |
| **Single-Thor Cold Prefill `24K / 34K / 136K / 205K / 256K` (10/10 Needles)** | — | **`8,966 / 8,865 / 8,488 / 8,297 / 8,089 tok/s`** | `256K` TTFT **`32.16 s`** |

![pico-thor benchmark overview](assets/benchmarks-en.png)

---

### 3. Single-Thor `Muse-Glimmer-1.5-30B-NVFP4` (`1M` 100% BF16 KV & Zero-LoRA Abliteration)

`pico-muse` (`muse/`) fits a true **`1M (1,048,576)` 100% BF16 KV pool in `13.19 GiB`** alongside an `8.79 GiB` memoized BF16 prefill cache (`o_proj` hits **`109.05 TFLOPS` = `99.44%` of silicon BF16 peak**), `0-Bit Pairwise-DDTree + SAM`, and inline `OpenUncensored` `abliteration_edit.safetensors` (`2.64 MiB` VRAM, `99%→5%` refusals, `MMLU 87.7%` 0-loss).

| Workload (30B Dense · 14-SM Thor · `100% BIT-EXACT`) | Baseline / Bare `M=1` | **`pico-muse` Measured** | Highlights |
| :--- | ---: | ---: | :--- |
| **Cold Prefill `1K / 4K / 16K / 32K / 64K`** | `2,010 → 1,847 tok/s` | **`3,668 / 3,224 / 3,060 / 2,730 / 2,207 tok/s`** | **`+60% ~ +82.5%`**, `7/7` Needles HIT |
| **Code Gen / C++ Dijkstra / Prose (`DDTree + SAM`)** | `16.24 tok/s` (`96.2%` BW) | **`53.33 – 63.30`** / **`62.45`** / **`38.17 tok/s`** | **`2.35× – 3.90×`** lossless speedup |
| **Structured JSON Schema / Deep Reasoning `high`** | `16.24 tok/s` | **`111.45 tok/s`** (`AL 9.38`) / **`79.63 tok/s`** (`AL 6.64`) | **`4.90× – 6.86×`** lossless speedup |
| **Agent Parallel Tool Streams (Claude / Codex / Pi)** | `16.24 tok/s` | **`135.6 – 165.2 tok/s`** (`AL 11.0 – 12.7`) | **`8.3× – 10.0×`**, `158K` session verified |

#### 4. Single-Thor `Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (`4×262K` Pure BF16 KV + `50L` BF16 Vision + `2-SM tcgen05` PTX Squeeze)

For `Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (**100% zero secondary quantization**: native `BF16` `embed_tokens` / `lm_head` / `5L DFlash-2` / `50L ViT-G/14` Vision + `FP8_BLOCK128` 52L Attention + `NVFP4-W4A4` 52L MLP + **`4 × 262,144` pure GPU `BF16` KV = `14.53 GiB`** with an `8192`-slot SWA ring), `pico-muse` (`v0.14.0-cpp`) adds hand-written **`cta_group::2` 2-SM Cooperative Cluster (`7/7` active clusters = 14 SMs) `512×256` 3-stage `FP8_BLOCK128` inline-dequant `tcgen05` GEMMs** (PTX `.L2::cache_hint` `evict_last`/`evict_first` + half-M tail culling, `120.4 TFLOPS`), **`cta_group::2` 2-SM `512×128` TMA `FA3 tcgen05`** (`94.8 TFLOPS` at `256K`, `1.92×` faster than 1-SM `2Q`), calibrated `Pairwise-DDTree + Splash-SAM` (`pw_scale=0.60, gamma=0.97`), `50L` Tensor Core `FlashAttention-2` Vision, and **LoRA-free register-fused 52L pre-postnorm orthogonal subspace abliteration** (drop the `6.7 MB` `OpenUncensored/.../abliteration_edit.safetensors` into `$MODEL_DIR/` and `serve-muse.sh` auto-loads it with `0` LoRA matrices, `0` extra kernel launches, `0` edits to native `FP8`/`NVFP4` weights, `2.64 MiB` VRAM, `+0.07 ms`/step, and per-request `"ablate": false` toggle):

| Workload (`Coder393` · `4×262K` Pure BF16 KV · 0 Secondary Quant) | Prior Baseline / Bare `M=1` | **Measured (`v0.14.0-cpp` · 100% Lossless)** | Silicon Efficiency & Verification |
| :--- | ---: | ---: | :--- |
| **Cold Prefill `4K / 16K / 64K / 128K` (`4/4` Needles HIT)** | `3,128 / 3,004 / 2,535 / 1,982 tok/s` | **`3,653` (peak `3,712`) / `3,474` / `2,838` / `2,301 tok/s`** | **`94.4% – 95.7%` of 14-SM silicon ceiling** (`-9.16s` at `128K`) |
| **Cold Prefill `262K` (`259,625 tok` · `cached=0`)** | `176.20 s` (`1,473 tok/s`) | **`153.14 s` (`1,695 tok/s`)** | **`-23.06 s` saved (`95.1%` of integrated silicon limit), Needle `HIT`** |
| **`262K` Multi-Turn Warm Prefix Hit (`259,881 / 259,922 = 99.98%`)** | — | **TTFT `229.0 ms`** (`>1.13M tok/s` effective) | Stripped-`<think>` prefix reuse, Needle `HIT` |
| **Solo Greedy Decode: Code / Chinese Prose / JSON Schema** | Bare `M=1` `13.13 tok/s` (`99%` BW)<br>Prior `37.67 / 28.80 / —` | **`42.47`** (`AL 5.17`) / **`29.21`** (`AL 3.42`) / **`72.56 tok/s`** (`AL 8.64`) | **All 3 `100% BIT-EXACT` greedy parity** (Code **`+12.7%`**) |
| **Solo Agent Code Edit (`SAM+DDTree`) / `T=1.0` Stochastic** | `13.13 tok/s` | **`95.52 tok/s`** (`AL 11.86`, `7.27×`) / **`32.23 tok/s`** (`AL 3.86`) | Exact Reordered-CDF GPU Top-K (`0.000` KL) |
| **`262K` Full-Context Decode (`260,146` ctx Pure BF16 KV)** | Bare `M=1` `8.12 tok/s` | **Turn-1 `44.05 tok/s` (`AL 7.05`) · Turn-2 `31.22 tok/s` (`3.84×`)** | Smooth lossless multi-turn generation at `262K` |
| **4-Way True Concurrent Decode (`4/4` slots: Code `T=0`/`T=1`/JSON)** | `88.7 tok/s` | **`103.2` / `92.6` / `143.5 tok/s` aggregate decode** (`25–46` per user) | Batched `DFlash-2` tree propose + batched `df_ingest_ctx` |
| **`50L` BF16 `ViT-G/14` Multimodal Vision (2× `840×420` OCR)** | `1,756.0 ms` | **Vision `126.8 – 128.7 ms` (`13.7×` faster) · Decode `106.3 tok/s`** | `2/2` OCR + image-hash prefix isolation `PASS` |

---

## Technical Deep Dives (Expandable)

<details>
<summary><b>⚙️ Thor HugePages Unified-Memory Tiers (Single Qwen4 · Dual PP=2 Qwen4 · Single Muse 1×1M)</b></summary>

| Deployment Mode & Tier | Slots × Context | `vm.nr_hugepages` | Per-Node Carveout | Per-Node Engine VRAM | Per-Node GPU Free | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Single-Thor Qwen4 Single User** | `1 × 262K` | `16384` | `32.00 GiB` | `~27.5 GiB` | `~4.5 GiB` | `2 Tip + 4 Anchor` |
| **Single-Thor Qwen4 Sweet Spot (Default)** | **`4 × 262K`** | **`21760`** | **`42.50 GiB`** | `~36.9 GiB` | **`~5.6 GiB`** | Best balance of solo speed & host RAM |
| **Single-Thor Qwen4 Multi-Agent** | **`6 × 262K`** | **`24576`** | **`48.00 GiB`** | **`42.56 GiB`** | **`5.44 GiB`** | Optional `--kv-ram-cache-gb 3.0` L2 cache |
| **Dual-Thor Qwen4 `PP=2` Full (Default)** | **`8 × 262K`** | **`24576` (each)** | **`48.00 GiB`** | **`~34.5G` (N1) / `~35.8G` (N2)** | **`~12.2 – 13.5 GiB`** | `5+5` QSA split + BF16 prefill expand cache |
| **Single-Thor Muse Coder393 Multimodal (Rec.)** | **`4 × 262K`** | **`24870`** | **`48.57 GiB`** | **`46.10 GiB`** | **`2.51 GiB`** | **100% BF16 KV (`14.53G`)** + `50L` BF16 ViT (`3.58G`) + `5L` BF16 DF2 (`5.16G`) |
| **Single-Thor Muse Full `1M`** | **`1 × 1M (1,048,576)`** | **`24870`** | **`48.57 GiB`** | **`41.10 GiB`** | **`7.48 GiB`** | **100% BF16 KV (`13.19G`)** + `8.79G` BF16 prefill cache |
| **Single-Thor Muse Compact** | `1 × 262K` | `18432` | `36.00 GiB` | `31.30 GiB` | `4.70 GiB` | 100% BF16 KV (`3.39G`) + `8.79G` BF16 prefill cache |

</details>

<details>
<summary><b>📁 Repository Layout (Unified Single-Thor + Dual-Thor PP=2 + Dual-Engine Repo)</b></summary>

```text
pico-thor/
├── DEPLOY_AGENT.md            # Autonomous playbook for Single-Thor Qwen4, Dual-Thor PP=2 Qwen4 & Single-Thor Muse
├── Makefile                   # sm_110a dual-target build ('make' builds build/pico-qwen4 & build/pico-muse)
├── serve-qwen4.sh             # Turnkey launcher for Single-Thor Qwen4-35B-A3B
├── serve-qwen4-pp.sh          # Turnkey launcher for Dual-Thor PP=2 Qwen4-35B-A3B (--stage 1 / --stage 2 --peer IP)
├── serve-muse.sh              # Turnkey launcher for Single-Thor Muse-Glimmer-1.5-30B 1M ctx
├── install_service.sh         # systemd installer (--qwen4 / --qwen4-pp1 / --qwen4-pp2 / --muse, mutual-exclusion safe)
├── ensure_hugepages.sh        # DRIVE OS HugePages & partition-cleaner guard script
├── src/                       # Engine 1: Qwen4-35B-A3B (includes pp_wire.hpp / pp_pipeline.cu Wave-C2 PP=2 runtime)
├── muse/                      # Engine 2: Muse-Glimmer-1.5-30B + DFlash-2 + 1M BF16 KV + Dual APIs
├── web/                       # Built-in zero-build GPU dashboard, /api-monitor & benchmark UI
├── scripts/                   # setup_cuda13_thor.sh (v0.14.0 zero-compile installer), extract_qwen4_subspace.py, tune_pp2_network.sh, thor_bench.py
└── tests/                     # test_loader / test_antiloop / test_spec_tree / test_muse / test_sglang_api.py
```

</details>

---

## Acknowledgements & License

- Built on the pure-CUDA, zero-framework philosophy of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4). Thanks to [`RadixArk`](https://huggingface.co/RadixArk), [`dari-ai`](https://huggingface.co/dari-ai), [`meta-models`](https://huggingface.co/meta-models), and [`OpenUncensored`](https://huggingface.co/OpenUncensored) for open weights.
- Built-in Web UI adapted from MIT-licensed [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and inspired by [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash); see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
- License: [MIT](LICENSE)
