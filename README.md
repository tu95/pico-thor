![pico-thor banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> ·
  <a href="README.en.md">English</a> ·
  <a href="DEPLOY_AGENT.md">部署手册</a> ·
  <a href="https://github.com/tu95/pico-thor/releases">Releases (v0.14.0)</a>
</p>

# pico-thor

面向 **NVIDIA DRIVE Thor / Jetson Thor**（Blackwell `sm_110a`，14 SM，64 GiB 统一内存）从零手写的纯 CUDA C++20 / PTX 大模型推理引擎与双协议服务（OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`）。

## 核心技术与坚持

- **零损坚持**：在各模型官方原生权重精度（`NVFP4` / `FP8_BLOCK128` / `BF16`）基础上**一点精度不降**——不做二次量化、不做低秩截断、不做 KV 降位，贪心输出 100% 逐位一致。
- **纯 CUDA C++20 / `sm_110a` PTX**：零 PyTorch、零 Python 运行时依赖，直读原生 Hugging Face Safetensors，免刷机开箱即用（Release 内置用户态 CUDA 13.5.1 运行时与预编译二进制）。
- **Blackwell 硬件压榨**：手写双 SM 协作簇 `cta_group::2` `tcgen05` GEMM / TMA FA3、融合多模态视觉核（27L / 50L BF16 ViT）、`DFlash-2 + Pairwise-DDTree + 在线后缀自动机` 无损投机解码、零 LoRA 寄存器内联正交子空间消融（`--subspace`）。
- **单双机统一与生产级控制台**：同一二进制支持单机独立与双机 `PP=2`（`MSG_ZEROCOPY` + GPU 0-bit 无损线缆编解码），内置 `0.000 px` 零跳动 7 标签 Web 控制台（`:8000`）与零重启 `0600` 密钥热轮换。

---

## 全模型实测结果（NVIDIA Thor `sm_110a` · 14 SM）

### 1. 总览

| 模型与部署形态 | 原生精度与能力 | 并发 × 上下文 | 冷 Prefill | 峰值 Decode / Agent | 单机显存 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`1× Thor`) | `NVFP4` MoE · `FP8` Dense/KV · `BF16` QSA · 27L ViT | `4×262K` / `6×262K` | `8,966 – 8,089 tok/s` (`24K–256K`) | 单流 `417.9` · 6 路 `675.4 tok/s` | `36.9` / `42.6 GiB` |
| **Qwen4-35B-A3B** (`2× Thor PP=2`) | `L0..20` + `L21..39` · `2.5GbE+` 零拷贝 · 27L ViT | `8×262K` (`2.1M` KV) | `14,518.2 tok/s` (`128K` `8.77s`) | 单流 `167.2` · 4 路 `513.5 tok/s` | `~35 GiB` / 台 |
| **Muse-Glimmer-1.5-30B-Coder393** (`1× Thor`) | `BF16` Emb/Head/50L ViT/DF2 · `FP8` Attn · `NVFP4` MLP | `4×262K` 纯 BF16 KV | `3,653 – 1,695 tok/s` (`4K–262K`) | 单流 `95.5` · 4 路 `143.5 tok/s` | `46.10 / 48.57 GiB` |
| **Muse-Glimmer-1.5-30B-NVFP4** (`1× Thor`) | 30B Dense · `W4A16` Attn · `W4A4` MLP · 纯 BF16 KV | `1×1M (1,048,576)` | `3,668 – 2,207 tok/s` (`1K–64K`) | 单流 Agent `165.2 tok/s` | `41.10 / 48.57 GiB` |

### 2. 分场景实测明细

#### `Qwen4-35B-A3B-NVFP4` — 单机 `1× Thor`（`6×262K`）

| 场景 | 实测结果 |
| :--- | :--- |
| 冷 Prefill（`24K / 34K / 136K / 205K / 256K`，`10/10` 捞针全中） | **`8,966 / 8,865 / 8,488 / 8,297 / 8,089 tok/s`**（`256K` 首字 `32.16 s`） |
| 单流 Decode（代码编辑 / JSON / 工具调用 / 中文问答 / Agent / 散文 / 思考） | **`417.9 / 231.8 / 213.9 / 158.8 / 156.6 / 153.6 / 149.3 tok/s`** |
| 6 路并发聚合（JSON / Agent / 代码 / 散文） | **`675.4 / 561.2 / 360.4 / 359.3 tok/s`** |

#### `Qwen4-35B-A3B-NVFP4` — 双机 `2× Thor PP=2`（`2.5GbE+` · `8×262K`）

| 场景 | 实测结果 |
| :--- | :--- |
| 冷 Prefill（`64K / 128K`） | **`14,484.7 tok/s`** (`4.39 s`) / **`14,518.2 tok/s`** (`8.77 s`) |
| 纯 Decode（单流 `B=1` / 4 路并发） | **`167.2 tok/s`** / **`513.5 tok/s`** (`p95 = 44.0 ms`) |
| `4 Prefill + 4 Decode` 混跑 / `127.5K` 长上下文多轮 | Prefill **`6,353.8`** + Decode **`223.2 tok/s`** / 长文 **`127.5 tok/s`** (TTFT `0.16–0.21 s`) |

#### `Muse-Glimmer-1.5-30B-Coder393-EfficientThink` — 单机 `1× Thor`（`4×262K` 纯 BF16 KV + 50L 视觉）

| 场景 | 实测结果 |
| :--- | :--- |
| 冷 Prefill（`4K / 16K / 64K / 128K / 262K`，`5/5` 捞针全中） | **`3,653 (峰 3,712) / 3,474 / 2,838 / 2,301 / 1,695 tok/s`**（`262K` `153.14 s`） |
| `262K` 多轮热前缀命中（`99.98%`） | TTFT **`229.0 ms`** |
| 单流 Decode（Agent 编辑 / JSON / 代码 / `T=1.0` / 中文散文） | **`95.52 / 72.56 / 42.47 / 32.23 / 29.21 tok/s`**（贪心 100% 逐位一致） |
| `262K` 满上下文解码 / 4 路并发聚合（JSON / 代码 `T=0` / `T=1`） | **`44.05` & `31.22 tok/s`** / **`143.5 / 103.2 / 92.6 tok/s`** |
| `50L` BF16 `ViT-G/14` 双 `840×420` 视觉编码与 OCR 解码 | 编码 **`126.8 ms`** · 解码 **`106.3 tok/s`** |

#### `Muse-Glimmer-1.5-30B-NVFP4` — 单机 `1× Thor`（`1×1M` 纯 BF16 KV）

| 场景 | 实测结果 |
| :--- | :--- |
| 冷 Prefill（`1K / 4K / 16K / 32K / 64K`，`7/7` 捞针全中） | **`3,668 / 3,224 / 3,060 / 2,730 / 2,207 tok/s`** |
| 单流 Decode（Agent 工具流 / JSON / 深度推理 / 代码 / 散文） | **`135.6–165.2 / 111.45 / 79.63 / 53.33–63.30 / 38.17 tok/s`** |

---

## 快速开始

```bash
git clone https://github.com/tu95/pico-thor.git && cd pico-thor
./scripts/setup_cuda13_thor.sh   # 拉取 CUDA 13.5.1 运行时与预编译 pico-qwen4 / pico-muse
```

- **单机 Qwen4（`4×262K`）**：`PICO_MODEL_DIR=... PICO_DFLASH2_DIR=... ./install_service.sh --qwen4`
- **双机 Qwen4 `PP=2`（`8×262K`）**：Node 1 执行 `./install_service.sh --qwen4-pp1`，Node 2 执行 `./install_service.sh --qwen4-pp2 --peer <NODE1_IP>:39655`
- **单机 Muse（`Coder393 4×262K` / `1×1M`）**：`PICO_MUSE_MODEL_DIR=... PICO_MUSE_DFLASH2_DIR=... ./install_service.sh --muse`

模型权重下载地址、HugePages 档位、客户端接入（Claude Code / Codex / Pi / Cursor）与 Coding Agent 全自动部署指南见 **[`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)**；版本变更历史见 **[Releases](https://github.com/tu95/pico-thor/releases)**。

## 协议与致谢

- License: [MIT](LICENSE)（第三方许可见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)）。
- **引擎与界面致谢**：
  - 引擎架构参考：[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（`https://github.com/Picom-code/pico-dgx-ds4`）
  - Web 控制台灵感与改造来源：[`jesdga95/basalt`](https://github.com/jesdga95/basalt)（`https://github.com/jesdga95/basalt`）、[`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)（`https://github.com/MiaAI-Lab/sparkDash`）
- **开源权重致谢**：
  - [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)（`https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4`）
  - [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)（`https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent`）
  - [`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink)（`https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`）
  - [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)（`https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4`）与 [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
  - [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)（`https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`）
