![pico-thor banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> ·
  <a href="README.en.md">English</a> ·
  <a href="DEPLOY_AGENT.md">Agent 全自动部署手册</a> ·
  <a href="https://github.com/tu95/pico-thor/releases">Releases (`v0.14.0`)</a>
</p>

# pico-thor

面向 **NVIDIA DRIVE Thor / Jetson Thor**（Blackwell `sm_110a`，64 GiB 统一内存）从零手写的纯 CUDA C++20 / PTX 高性能推理引擎与生产级 HTTP/SSE 服务。**零 PyTorch、零 Python 运行时依赖、免刷机免装系统驱动**，直接加载原始 Hugging Face Safetensors，在**同一仓库、同一套预编译二进制（`v0.14.0`）**内同时支持 **单机 Thor 独立部署** 与 **双机 Thor `PP=2` 流水线并行部署**，且双引擎统一搭载 **免 LoRA 寄存器内联正交子空间消融（Zero-LoRA Register-Fused Orthogonal Subspace Abliteration）**：

1. **`Qwen4-35B-A3B-NVFP4` — 单机部署 & 双机 `PP=2` 流水线并行（同一二进制 `build/pico-qwen4`）**：
   - **单机模式（`1× Thor` · `./serve-qwen4.sh`）**：单卡装下完整 `256E top-8` 混合专家（3B 激活）+ `QSA` 稀疏注意力 + `GDN` 线性注意力 + `HC4` 超连接 + **原生 BF16 27L ViT 多模态视觉** + `DFlash2-Agent + Pairwise-DDTree + 在线后缀自动机`，支持 `4×`～`6×262K` 连续批处理、**免 LoRA 26 层（`L8–L33`）二维（Rank-2）正交子空间消融**（单文件仅 **`421 KiB` 磁盘 / `416 KiB` 显存**，`52/52` 子层全内联进 `HC4` 寄存器，`0` LoRA 矩阵乘、`0` 额外 Kernel、`0` 路由专家二次量化）与内置纯 GPU Web 监控/并发测速台。
   - **双机 `PP=2` 模式（`2× Thor` · `./serve-qwen4-pp.sh` · `2.5GbE / 5GbE / 10GbE`）**：Node 1（`Stage 1 Worker`：L0..20 + PLE）与 Node 2（`Stage 2 Head`：L21..39 + 27L ViT + DFlash2-Agent + HTTP/WebUI `:8000`）对称切分 `5+5` 层 QSA KV 池，轻松常驻 **`8 × 262,144`（总池 `2.1M` tokens）** 且每台留有 `~12 GiB` 显存余量；搭载 **Wave-C2 统一内存内核 `MSG_ZEROCOPY` + GPU 异步 0-bit 无损线缆编解码器**（`0.0 ms` CPU 打包开销、跨机流量 `-24.6%`、启动自检 `65,536` 种 BF16 位模式 `memcmp == 0`），**`128K` 冷 Prefill 冲至 `14,518.2 tok/s`（`8.77 秒` 读完 `128K`，达 14-SM 物理极限的 `97.3%`）**，单流 `B=1` 解码 **`167.2 tok/s`**，4 路并发解码 **`513.5 tok/s`**！
2. **`Muse-Glimmer-1.5-30B`（`NVFP4` `1×1M` & `Coder393` `4×262K` + `50L` 视觉）— 单机满血部署（`build/pico-muse` · `./serve-muse.sh`）**：同时原生支持 Meta 官方 `Muse-Glimmer-1.5-30B-NVFP4`（**`1M（1,048,576）` 100% BF16 KV**，`o_proj` 达硅片峰值 `99.44%`）与 **`Muse-Glimmer-1.5-30B-Coder393-EfficientThink`（100% 零二次量化混合原生权重：`4×262K` 纯 GPU BF16 KV 四路真并发 + 原生 `50L` BF16 `ViT-G/14` 视觉 `126.8 ms` + 双 SM `tcgen05` `FP8_BLOCK128` `120.4 TFLOPS` & 双 SM `FA3` `94.8 TFLOPS`，冷 Prefill `4K 3,653 ~ 262K 1,695 tok/s` 达 14-SM 硅片上限 `95%+`）**，内置 **免 LoRA 52 层双分支一维（Rank-1，引擎支持 Rank-1/2）正交子空间消融（`abliteration_edit.safetensors`）** 与 `<atem:function_calls>` 并行多工具调用。

> **零损精度红线**：全栈引擎（无论是单机还是双机 `PP=2` 跨机线缆传输）严守 **在各自官方原生权重精度（`NVFP4` / `FP8_BLOCK128` / `BF16`）基础上，一点精度都不降** —— 不做任何二次量化、低秩截断或 KV 降位，100% 贪心逐位一致（`0.000000`）。Release `v0.14.0` 内置 **`pico-qwen4` 与 `pico-muse` 双预编译 `sm_110a` 二进制 + 用户态 CUDA 13.5.1 运行时**，原厂 CUDA 12.x 车机免编译开箱即用，原生暴露 **OpenAI `/v1/chat/completions`** 与 **Anthropic Claude Code `/v1/messages`** 双协议接口。

| 部署形态与启动入口 | 模型架构与原生精度 | 并发 × 上下文 & 单机显存 | 实测冷 Prefill 速度 | 实测 Decode / Agent 吞吐 |
| :--- | :--- | :--- | :--- | :--- |
| **单机 `Qwen4`**<br>`./serve-qwen4.sh`<br>(`1× Thor`) | **Qwen4-35B-A3B-NVFP4** (MoE 3B act)<br>FP8 Dense/KV · BF16 QSA · 27L BF16 ViT | **`4×262K`** (`36.9G`) / **`6×262K`** (`42.6G`)<br>可选 `L2` 显存前缀缓存 + `27L` 视觉 | **`8,966 → 8,089 tok/s`**<br>`24K → 256K`（`256K` 仅 `32.16s`） | **`417.9 tok/s`** 单流代码编辑 · **`213.9`** 工具调用<br>**`561.2 tok/s`** 6 路 Agent · **`675.4`** 6 路 JSON |
| **双机 `Qwen4 PP=2`**<br>`./serve-qwen4-pp.sh`<br>(`2× Thor` · `2.5GbE+`) | **Qwen4-35B-A3B-NVFP4** (`L0..20` + `L21..39`)<br>`MSG_ZEROCOPY` + GPU 0-bit 无损线缆编解码 | **`8×262K` (`2.1M` KV 池)**<br>每台仅占 `~35–36G / 48G`（余 `~12G`） | **`14,485 → 14,518 tok/s`**<br>`64K` `4.39s` · **`128K` 仅 `8.77s`** (`+71%`) | **`167.2 tok/s`** 单流 `B=1` · **`513.5 tok/s`** 4 路并发<br>`4+4` 混跑 **`pf 6,354 + dec 223 tok/s`** |
| **单机 `Muse 1.5` (1M)**<br>`./serve-muse.sh`<br>(`1× Thor`) | **Muse-Glimmer-1.5-30B-NVFP4** (30B Dense)<br>W4A16 Attn · W4A4 MLP · **100% BF16 KV** | **`1×1M (1,048,576)`** (`41.10 / 48.57G`)<br>含 `13.19G` BF16 KV + `8.79G` BF16 预填充缓存 | **`3,668 → 2,207 tok/s`**<br>`1K → 64K`（热前缀缓存 `>50,000+ tok/s`） | **裸解码 `16.24`（`96.2%` 带宽）→ 树投机 `53–111`**<br>多轮 Agent / 工具调用流 **`133–165+ tok/s`** (`AL 12.7`) |
| **单机 `Muse Coder393`**<br>`./serve-muse.sh`<br>(`1× Thor` · 多模态 `4×262K`) | **Muse-Glimmer-1.5-30B-Coder393** (零二次量化)<br>`BF16` Emb/Head/50L ViT/5L DF2 · `FP8` Attn · `NVFP4` MLP | **`4×262K` 纯 GPU BF16 KV** (`46.10 / 48.57G`)<br>`29.95G` 原生权重 + `14.53G` BF16 KV (`L3=0`) | **`3,653 → 2,838 → 1,695 tok/s`** (`95%+` 硅片极限)<br>`4K` `1.14s` · `64K` `23.09s` · **`262K` `153.1s`** (热命中 `229ms`) | **单流代码 `42.5` / 散文 `29.2` / JSON `72.6` / 编辑 `95.5`**<br>**4 路并发 `103.2–143.5 tok/s`** · 50L 视觉 **`126.8 ms`** |

---

## 目录（完整部署手册导航）

1. [一句话交给你的 Coding Agent 全自动部署（单机 Qwen4 / 双机 PP=2 / 单机 Muse）](#一句话交给你的-coding-agent-全自动部署免刷机--免编译开箱即用)
2. [模型、投机草稿与消融权重官方下载地址总表](#全部模型投机草稿与消融权重官方下载地址总表实测-http-200)
3. [部署模式一：单机 Thor 独立部署（1× Thor：Qwen4-35B-A3B 或 Muse-Glimmer-1.5-30B）](#部署模式一单机-thor-独立部署1-thor)
4. [部署模式二：双机 Thor `PP=2` 流水线并行完整部署指南（2× Thor · Wave-C2 零拷贝）](#部署模式二双机-thor-pp2-流水线并行完整部署指南2-thor)
5. [Coding Agent 客户端直连配置模板（Claude Code / Codex / Pi / Cursor / Sub2API）](#客户端直连配置模板单机与双机-pp2-完全通用)
6. [实测性能基准与架构细节（双机 Wave-C2 / 单机 Qwen4 / 单机 Muse 1.5）](#实测性能基准与架构细节)

---

## 一句话交给你的 Coding Agent 全自动部署（免刷机 · 免编译开箱即用）

把下面对应场景的一段话复制给你的 **Claude Code / Codex / OpenClaw / Cursor / OpenCode / Pi**，Agent 读完 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) 即可全自动完成环境、权重、HugePages、`systemd` 守护服务与接口验收：

### 场景 A：单机部署 `Qwen4-35B-A3B`（`1× Thor` · 多并发 `262K` + 原生视觉 + Web 控制台）

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md 中的「Track A1 — 单机 Qwen4-35B-A3B」步骤，在这台 NVIDIA DRIVE Thor 上全自动部署并验收 pico-qwen4：先屏蔽原厂自动清理分区的守护服务，拉取 Release v0.14.0 免编译用户态 CUDA 13.5.1 运行时与预编译 pico-qwen4 二进制，直连或经 hf-mirror.com（禁用代理）下载 RadixArk/Qwen4-35B-A3B-NVFP4 主模型、dari-ai/Qwen4-35B-A3B-DFlash2-Agent 草稿模型（如我需要无审查消融版则直接下载 Release v0.14.0 附件的 421KiB 免 LoRA 单文件 qwen4-abliteration_edit.safetensors 放入模型目录 abliteration_edit.safetensors），默认按 4×262K 甜点档（或我指定的 6×262K）配置 HugePages 并安装启动 qwen4.service，验证 http://<本机IP>:8000/ 面板、/health、/v1/messages 与实测速度后向我汇报。
```

### 场景 B：双机 `PP=2` 部署 `Qwen4-35B-A3B`（`2× Thor` · `14,518 tok/s` 预填充 + `8×262K` 并发）

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md 中的「Track A2 — 双机 Thor PP=2 Qwen4-35B-A3B」步骤，在 Node 1 (<填写Node1_IP>) 与 Node 2 (<填写Node2_IP>) 两台 NVIDIA DRIVE Thor 上全自动部署 Wave-C2 零拷贝双机流水线并行服务：先在两台机器上屏蔽自动清盘服务、执行 scripts/setup_cuda13_thor.sh 安装 v0.14.0 运行时与 pico-qwen4 二进制并执行 scripts/tune_pp2_network.sh 开启 SO_ZEROCOPY 与关闭网卡 EEE；在两台机器准备好 RadixArk/Qwen4-35B-A3B-NVFP4（如启用消融则两台模型目录均放入 421KiB abliteration_edit.safetensors；Node 2 额外准备 dari-ai/Qwen4-35B-A3B-DFlash2-Agent）；在 Node 1 执行 ./install_service.sh --qwen4-pp1 启动 Stage 1 (:39655)，在 Node 2 执行 ./install_service.sh --qwen4-pp2 --peer <Node1_IP> 启动 Stage 2 (:8000)，最后验证 /health (pp_stage=2)、双协议对话与预填充/解码吞吐并向我汇报。
```

### 场景 C：单机部署 `Muse-Glimmer-1.5-30B`（`1× Thor` · `Coder393 4×262K + 50L 视觉` 或 `NVFP4 1×1M` 全 BF16 KV + 免 LoRA 正交消融）

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md 中的「Track B — 单机 Muse-Glimmer-1.5-30B」步骤，在这台 NVIDIA DRIVE Thor 上全自动部署并验收 pico-muse：先屏蔽原厂自动清理分区的守护服务，拉取 Release v0.14.0 免编译用户态 CUDA 13.5.1 运行时与预编译 pico-muse 二进制，直连或经 hf-mirror.com / ModelScope（禁用代理）下载 Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink（含内置 BF16 DFlash-2 与 50L 视觉；若指定 1M 档则下 meta-models/Muse-Glimmer-1.5-30B-NVFP4 与 assistant）以及 OpenUncensored 的 6.7MB 免 LoRA 单文件 abliteration_edit.safetensors 放入模型目录，配置 24870 HugePages（48.57 GiB）并安装启动 muse.service，最后实测验证 /health (orthogonal_subspace=true)、OpenAI 工具调用、Anthropic /v1/messages 与推理速度并向我汇报。
```

---

## 全部模型、投机草稿与消融权重官方下载地址总表（实测 `HTTP 200`）

> **下载铁律**：下载大权重前请先清空代理环境变量（`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY` 并加 `--noproxy '*'`），国内网络建议设置 `export HF_ENDPOINT="https://hf-mirror.com"` 跑满带宽。

| 所属方案 | 权重角色 | 单机 / 双机放置要求 | 体积 / 显存开销 | Hugging Face 官方地址 | 国内镜像地址 (`hf-mirror.com`) | 启动参数 / 环境变量 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Qwen4** | **35B-A3B NVFP4 主模型** | 单机必装；双机 **Node 1 & 2 均需放置** *(按 Stage 自动只加载半程层)* | `~23 GB` 磁盘 | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-NVFP4` | `--model` / `PICO_MODEL_DIR` |
| **Qwen4** | **DFlash2-Agent v3 草稿** | 单机强烈推荐；双机 **仅 Node 2 需放置** | `~754 MB` 磁盘 | [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) | `https://hf-mirror.com/dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `--dflash2` / `PICO_DFLASH2_DIR` |
| **Qwen4** | **26L 免 LoRA 二维正交消融张量** | 可选推荐（放入模型目录自动加载；双机 **Node 1 & 2 均需一致放置**） | **单文件 `421 KiB`** / **`416 KiB` 显存** | [`Release v0.14.0 / qwen4-abliteration_edit.safetensors`](https://github.com/tu95/pico-thor/releases/download/v0.14.0/qwen4-abliteration_edit.safetensors)<br>*(彻底免除 138MB LoRA 目录；亦可由 `scripts/extract_qwen4_subspace.py` 离线提纯)* | 同左（仅 `421 KiB`） | `--subspace` / `PICO_QWEN4_SUBSPACE` |
| **Muse Coder393** | **30B Coder393 混合原生主模型 + 50L 视觉 + BF16 DF2** | 单机 `4×262K` 多模态强烈推荐（零二次量化） | `~29.6 GB` 磁盘（含内置 `assistant` 草稿） | [`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) | `https://hf-mirror.com/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` | `--model` & `--dflash2` |
| **Muse 1.5** | **30B NVFP4 百万上下文主模型** | 单机 `1×1M` 档必装 | `~15.8 GB` 磁盘 | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `--model` / `PICO_MUSE_MODEL_DIR` |
| **Muse 1.5** | **5L DFlash-2 投机草稿 (`1M` 档)** | 单机 `1×1M` 档强烈推荐 (`3.8×–10×` 零损提速) | `~1.74 GB` 磁盘 | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `--dflash2` / `PICO_MUSE_DFLASH2_DIR` |
| **Muse 通用** | **52L 免 LoRA 双分支一维正交消融张量** | 单机可选推荐 (`99%→5%` 拒答，`MMLU` 零损；`Coder393` 与 `1M` 通用) | **单文件 `6.7 MB`** / **`2.64 MiB` 显存** | [`OpenUncensored/.../abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)<br>*(仅下该 6.7MB 单文件放入模型目录，勿拉整仓 60GB BF16！)* | `https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors` | `--subspace` / `PICO_MUSE_SUBSPACE` |

---

## 部署模式一：单机 Thor 独立部署（`1× Thor`）

如果你只有 **1 台** NVIDIA DRIVE Thor / Jetson Thor，按以下 2 步即可在单机跑满 `Qwen4-35B-A3B` 或 `Muse-Glimmer-1.5-30B`：

### 第 1 步：屏蔽原厂分区自动清盘守护 & 安装免编译 `v0.14.0` 运行时与双二进制

> **重要提醒**：部分嵌入式 DRIVE OS 镜像自带 `*partition*manager*.service`，当磁盘占用超过 `50%` 时会自动静默清空未登记目录！下载 20GB+ 模型权重前请先屏蔽它（`install_service.sh` 也会自动执行此保护）：

```bash
for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}'); do
  sudo systemctl stop "$u" && sudo systemctl mask "$u"
done

git clone https://github.com/tu95/pico-thor.git && cd pico-thor

# 免刷机、免编译：自动下载并 SHA256 校验 ./cuda13/ 运行时 + ./build/pico-qwen4 与 ./build/pico-muse！
./scripts/setup_cuda13_thor.sh
# （可选：仅当你需要修改 C++/CUDA 源码本地重编时，追加 --with-toolkit 拉取离线 nvcc 13.5 并执行 make -j$(nproc)）
```

### 第 2 步（单机跑法 A）：启动 `Qwen4-35B-A3B`（`4×`～`6×262K` + 27L 视觉 + Web 控制台）

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# 国内网络可取消下一行注释启用镜像加速：
# export HF_ENDPOINT="https://hf-mirror.com"

mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir models/Qwen4-35B-A3B-DFlash2-Agent
# 可选推荐（免 LoRA 26L 二维正交子空间消融，仅 421 KiB 单文件，放入模型目录即自动加载！）：
curl --noproxy '*' -fSL \
  https://github.com/tu95/pico-thor/releases/download/v0.14.0/qwen4-abliteration_edit.safetensors \
  -o models/Qwen4-35B-A3B-NVFP4/abliteration_edit.safetensors

# 1) 79 个 sm_110a 零损内核自检
./build/pico-qwen4 --test-kernels

# 2) 一键安装并启动开机自启 qwen4.service（默认 4×262K 甜点档，自动加载模型目录内 abliteration_edit.safetensors；若需强制关闭消融设 PICO_QWEN4_SUBSPACE=off；6×262K 改为 PICO_MAX_SLOTS=6 PICO_HUGEPAGES=24576）
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh --qwen4

# （或前台直接运行：sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh && PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" ./serve-qwen4.sh）
```

### 第 2 步（单机跑法 B）：启动 `Muse-Glimmer-1.5-30B`（`Coder393 4×262K + 50L 视觉` 或 `NVFP4 1×1M` 全 BF16 KV + 免 LoRA 消融）

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# export HF_ENDPOINT="https://hf-mirror.com"

# 选项 B1（推荐多模态代码旗舰）：Muse-Coder393（4×262K 纯 GPU BF16 KV + 50L BF16 视觉 + 内置 BF16 DFlash-2）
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

# 选项 B2（超长单流百万上下文）：Meta 官方 Muse-NVFP4（1×1M = 1,048,576 全 BF16 KV）
# mkdir -p models/muse-glimmer-1.5
# huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4
# huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4-assistant
# curl --noproxy '*' -fSL "${HF_ENDPOINT:-https://huggingface.co}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors" -o models/muse-glimmer-1.5/abliteration_edit.safetensors
# PICO_MUSE_ROOT="$PWD/models/muse-glimmer-1.5" PICO_EFFORT=low PICO_MAX_SLOTS=1 PICO_MAX_CONTEXT=1048576 PICO_HUGEPAGES=24870 ./install_service.sh --muse
```

---

## 部署模式二：双机 Thor `PP=2` 流水线并行完整部署指南（`2× Thor`）

当你拥有 **2 台** NVIDIA DRIVE Thor / Jetson Thor 时，`pico-qwen4`（与单机完全相同的二进制，无需重新编译）原生支持 **Wave-C2 零拷贝 `PP=2` 流水线并行（Pipeline Parallelism）**，将 40 层 `Qwen4-35B-A3B` 对称拆分为两级流水线，彻底解除单机 LPDDR5X 显存与算力上限：

### 1. 双机 `PP=2` 架构拓扑与职责划分

```text
                        2.5GbE / 5GbE / 10GbE 低延迟直连或交换机
 ┌───────────────────────────────────────┐        ┌───────────────────────────────────────────────────┐
 │  Node 1 — Stage 1 Worker (--stage 1)  │        │  Node 2 — Stage 2 Head (--stage 2 --peer Node1)   │
 │  systemd: qwen4-pp1.service           │        │  systemd: qwen4.service                           │
 │  监听内部流水线端口: TCP :39655        │        │  对外暴露 API & Web 控制台: HTTP/SSE :8000         │
 ├───────────────────────────────────────┤        ├───────────────────────────────────────────────────┤
 │ • Embedding + Layers 0..20 (21 层)    │ =====> │ • Layers 21..39 (19 层) + Final Norm + LM Head    │
 │ • PLE 词表嵌入层 (PICO_PLE_CACHE_MB)   │  Wave  │ • 原生 BF16 27L ViT 多模态视觉编码器               │
 │ • 前半程 5 层 QSA KV 池 (8 × 262,144)  │   C2   │ • 后半程 5 层 QSA KV 池 (8 × 262,144)              │
 │ • 无需加载 DFlash2 草稿与 ViT 视觉权重 │ <===== │ • DFlash2-Agent 投机树草稿 + 采样器 + Web 监控台   │
 │ • 显存占用 ~34.5 GiB / 48 GiB (余13G) │        │ • 显存占用 ~35.8 GiB / 48 GiB (余 12G)            │
 └───────────────────────────────────────┘        └───────────────────────────────────────────────────┘
            ▲ 统一内存 SO_ZEROCOPY / MSG_ZEROCOPY (zc=1) + GPU 异步 0-bit 无损线缆编解码 (-24.6% 字节, 0.0ms CPU)
```

### 2. 硬件、网络与目录前置条件检查

1. **网络连接（强烈推荐 `2.5GbE / 5GbE / 10GbE`）**：
   - 两台 Thor 可通过 **网线直连** 或接入 **2.5G / 10G 交换机**（板载万兆/千兆网口，或免驱 Realtek `r8152` USB 3.2 `2.5GbE / 5GbE` 网卡均可；千兆 `1GbE` 也能正常跑通，但 `2.5GbE+` 才能跑满 **`14,518 tok/s`** 冷 Prefill 峰值！**切勿插在百兆 `100Mbps` 网线/口上**，部署前可用 `ethtool <网卡名> | grep Speed` 确认协商速率 `>= 2500Mb/s`）。
   - 假设 **Node 1（Worker）** 内网 IP 为 `<NODE1_IP>`（例如 `10.0.0.1`），**Node 2（Head）** 内网 IP 为 `<NODE2_IP>`（例如 `10.0.0.2`）。
   - **端口方向**：Node 2 会主动连接 Node 1 的 `TCP 39655` 端口；所有外部客户端（Claude Code / Codex / 浏览器 Web 面板 / Sub2API）**只需连接 Node 2 的 `HTTP 8000` 端口**。
2. **两台机器的权重放置清单**：
   - **Node 1（Stage 1 Worker）**：只需放置主模型 `models/Qwen4-35B-A3B-NVFP4`（启动时自动只将 `L0..20` 载入显存，跳过 `L21..39`、`lm_head` 与 `ViT`）。
   - **Node 2（Stage 2 Head）**：放置主模型 `models/Qwen4-35B-A3B-NVFP4` **以及** 投机草稿 `models/Qwen4-35B-A3B-DFlash2-Agent`（启动时自动只将 `L21..39 + lm_head + ViT + DFlash2` 载入显存，跳过 `L0..20` 与磁盘 PLE）。
   - **可选免 LoRA 二维正交消融**：若启用消融，只需在 **Node 1 与 Node 2 的 `models/Qwen4-35B-A3B-NVFP4/` 目录内同时放入同一份 `421 KiB` 的 `abliteration_edit.safetensors`**（`serve-qwen4-pp.sh` 自动检测加载），以保证全 40 层正交投影一致。

### 3. 双机 `PP=2` 分步部署命令（支持一键 `systemd` 守护 或 前台命令行启动）

#### 第一步（在 Node 1 和 Node 2 两台机器上都执行）：安装运行时与内核零拷贝网卡调优

```bash
# 1. 屏蔽原厂自动清理分区服务（防止磁盘过半被系统误删权重）
for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}'); do
  sudo systemctl stop "$u" && sudo systemctl mask "$u"
done

# 2. 拉取仓库并一键安装免编译 CUDA 13.5.1 运行时 + 预编译 build/pico-qwen4 (v0.14.0)
git clone https://github.com/tu95/pico-thor.git && cd pico-thor
./scripts/setup_cuda13_thor.sh

# 3. 一键开启 Linux SO_ZEROCOPY (net.core.optmem_max=4194304) 并关闭网卡 EEE 节能休眠毛刺
sudo ./scripts/tune_pp2_network.sh

# 4. 自检 79 个 sm_110a PTX 内核
./build/pico-qwen4 --test-kernels
```

*(若尚未下载权重：在 **Node 1 & Node 2** 下载 `RadixArk/Qwen4-35B-A3B-NVFP4` 到 `models/Qwen4-35B-A3B-NVFP4`，或从 Node 2 通过 `rsync -avP models/Qwen4-35B-A3B-NVFP4/ <user>@<NODE1_IP>:$PWD/models/Qwen4-35B-A3B-NVFP4/` 内网秒传；在 **Node 2** 额外下载 `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` 到 `models/Qwen4-35B-A3B-DFlash2-Agent`。)*

#### 第二步（在 Node 1 执行）：启动 `Stage 1 Worker`（`qwen4-pp1.service` · 监听 `:39655`）

**方式 1：安装为开机自启 `systemd` 服务（推荐生产使用，自动配置 `24576` HugePages = `48 GiB` 与网络零拷贝）**
```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_MAX_SLOTS=8 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=24576 \
PICO_PP_PORT=39655 \
./install_service.sh --qwen4-pp1
# （可选安全加固：加上 PICO_PP_ALLOW_PEER="<NODE2_IP>" 仅允许 Node 2 连接 :39655）
```

**方式 2：前台直接启动（方便调试观察日志）**
```bash
sudo ./scripts/tune_pp2_network.sh
sudo PICO_HUGEPAGES=24576 ./ensure_hugepages.sh
./serve-qwen4-pp.sh --stage 1 --model "$PWD/models/Qwen4-35B-A3B-NVFP4" --pp-port 39655
```

当日志打印 `[pico-qwen4-pp2] GPU 0-bit lossless wire codec self-test PASSED (memcmp==0)` 与 `[pico-qwen4-pp2] Stage 1 listening on 0.0.0.0:39655` 时，代表 Node 1 就绪！

#### 第三步（在 Node 2 执行）：启动 `Stage 2 Head`（`qwen4.service` · 对外提供 `:8000` API 与 Web 面板）

将下面命令中的 `<NODE1_IP>` 替换为 Node 1 的真实内网 IP：

**方式 1：安装为开机自启 `systemd` 服务（推荐生产使用）**
```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_MAX_SLOTS=8 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=24576 \
PICO_PORT=8000 \
./install_service.sh --qwen4-pp2 --peer <NODE1_IP>:39655
```

**方式 2：前台直接启动**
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

#### 第四步：验收双机 `PP=2` 状态与一键测速

在 Node 2（或局域网任意机器）执行：

```bash
# 1. 检查健康状态（确认返回 "status":"ok", "pp_stage":2, "version":"0.14.0-cpp"）
curl --noproxy '*' -s http://<NODE2_IP>:8000/health | python3 -m json.tool

# 2. 查看完整双机拓扑配置（确认 "pp_stage":2, "pp_split":21, "max_slots":8, "max_context":262144）
curl --noproxy '*' -s http://<NODE2_IP>:8000/get_server_info | python3 -m json.tool

# 3. 跑一轮标准化端到端流式测速，或直接浏览器打开 http://<NODE2_IP>:8000/ 按快捷键 B 进入可视化并发测速台！
python3 scripts/thor_bench.py http://<NODE2_IP>:8000/v1 qwen4-35b-a3b --no-thinking
```

### 4. 双机 `PP=2` 完整参数说明表（CLI 参数与环境变量一一对应）

| CLI 参数 | 对应环境变量 | 默认值 | 适用节点 | 作用说明 |
| :--- | :--- | :---: | :---: | :--- |
| `--pp-stage` | `PICO_PP_STAGE` | `0` | 全部 | `0` = 单机独立模式（默认）；`1` = 双机 Stage 1 Worker；`2` = 双机 Stage 2 Head (`:8000`) |
| `--pp-peer` | `PICO_PP_PEER` | *(必填)* | Node 2 | Stage 1 节点的 `IP` 或 `主机名[:端口]`（例如 `10.0.0.1` 或 `10.0.0.1:39655`） |
| `--pp-bind` | `PICO_PP_BIND` | `0.0.0.0` | Node 1 | Stage 1 内部流水线 TCP 监听地址（可绑定指定高速网口 IP） |
| `--pp-port` | `PICO_PP_PORT` | `39655` | Node 1 & 2 | Stage 1 内部流水线 TCP 监听端口 |
| `--pp-allow-peer` | `PICO_PP_ALLOW_PEER` | *(不限)* | Node 1 | 可选安全白名单：仅接受该 IPv4 地址的 Stage 2 连接，其余直接断开 |
| `--pp-token` | `PICO_PP_TOKEN` | *(不设)* | Node 1 & 2 | 可选双机内部握手密钥：启用 36 字节 SHA-256 常数时间认证，阻止未授权接入 `:39655` |
| `--pp-split` | `PICO_PP_SPLIT` | `21` | Node 1 & 2 | 流水线切分层号（`20..23`，两端须一致；默认 `21` 实现最均衡的 `5+5` QSA KV 显存与算力切分） |
| `--pp-chunk` | `PICO_PP_CHUNK` | `3072` | Node 2 | 冷 Prefill 流水线微批块大小（`3072` = `4×768` 满铺 HC4 tile，兼顾 `14,518 tok/s` 峰值与低首字延迟） |
| `--pp-depth` | `PICO_PP_DEPTH` | `8` | Node 2 | 冷 Prefill 滚动异步流水线窗口深度（`2..12`，完美掩盖跨机网络传输与 Stage 1/2 计算重叠） |
| `--pp-mixed-chunk` | `PICO_PP_MIXED_CHUNK` | `1024` | Node 2 | 混跑（有请求在 Decode 时新到大 Prefill）的分块粒度，保障在途解码低抖动 |
| `--pp-wire-mode` | `PICO_PP_WIRE_MODE` | `gpu` | Node 1 & 2 | 跨机激活编码：`gpu`（默认，异步 `stream_dma` 0-bit 无损压缩 + `MSG_ZEROCOPY`）、`raw`（裸零拷贝）、`cpu` |

### 5. 双机运维常见问题 & 单双机随时热切换

- **断线自动重连**：若 Node 1 重启或网线短暂插拔，Node 1 与 Node 2 均具备自动连接恢复与前缀缓存一致性清空机制，无需手动按顺序重启两端。
- **速度未达预期（例如冷 Prefill 卡在 `~3,000` 或 `~8,000 tok/s`）怎么排查？**
  1. 在两台机器运行 `ethtool <网卡名> | grep Speed`，检查网线/交换机口是否降速协商成了 `100Mb/s` 或 `1000Mb/s`（`2500Mb/s` 及以上可跑满 `293+ MB/s` 实传带宽与 `14,518 tok/s` 冷 Prefill）。
  2. 检查 `cat /proc/sys/net/core/optmem_max` 是否 `>= 4194304`（执行 `sudo ./scripts/tune_pp2_network.sh` 后，Node 1 日志中的 `zc=1` 表示内核 `MSG_ZEROCOPY` 已生效）。
- **如何从双机 `PP=2` 一键切回单机独立模式？**
  - 在 Node 2 直接运行 `./install_service.sh --qwen4` 即可切回单机版 `qwen4.service`；在 Node 1 运行 `sudo systemctl disable --now qwen4-pp1.service` 即可释放 Node 1 全部显存。

---

## 客户端直连配置模板（单机与双机 `PP=2` 完全通用）

无论你跑的是 **单机 `Qwen4`**、**双机 `PP=2 Qwen4`**（填 **Node 2** 的 `<THOR_IP>:8000`）还是 **单机 `Muse-Glimmer-1.5`**，`:8000` 端口均**同时原生实现 OpenAI `/v1/chat/completions` 与 Anthropic Claude Code `/v1/messages` + `/v1/messages/count_tokens`**：

### 1. Claude Code（零中转原生直连！）
```bash
# 直连 Qwen4-35B-A3B（单机或双机 PP=2 Node 2，262K 上下文 + 原生多模态视觉）：
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
export ANTHROPIC_SMALL_FAST_MODEL="qwen4-35b-a3b"
claude

# 或直连 Muse-Glimmer-1.5-30B（1M 全 BF16 上下文）：把上面两个 MODEL 改为 "muse-glimmer-1.5-30b" 即可
```

### 2. OpenAI Codex CLI（`~/.codex/config.toml`）
```toml
model = "qwen4-35b-a3b" # 或 "muse-glimmer-1.5-30b"
model_provider = "pico-thor"
model_reasoning_effort = "low" # 可选 "low" | "medium" | "high" | "xhigh"

[model_providers.pico-thor]
name = "pico-thor"
base_url = "http://<THOR_IP>:8000/v1"
env_key = "PICO_API_KEY"
wire_api = "chat"
```

### 3. Pi Coding Agent（`~/.pi/agent/models.json`）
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

### 4. OpenCode / Cursor / Cline / Roo Code & 动态消融 API 参数
- **Cursor / Cline / Roo Code**：选择 `OpenAI Compatible`，Base URL 填 `http://<THOR_IP>:8000/v1`，Model 填 `qwen4-35b-a3b`（或 `muse-glimmer-1.5-30b`）。
- **`pico-muse` 单请求动态消融开关（无需重启或重录 CUDA Graph）**：在请求 JSON 中传 `"ablate": false` 即可单次请求 100% 还原 Meta 原厂对齐权重，传 `"ablate": true`（默认）或 `"ablate_alpha": 1.0` 开启 `OpenUncensored` 52 层残差正交消融。
- **生产级安全加固与零重启 API 密钥热轮换（`v0.14.0` 双引擎标配）**：
  - **零抖动 7 标签单端口控制台（`http://<THOR_IP>:8000/`）**：`pico-qwen4` 与 `pico-muse` 共享全新 `0.000 px` 零位移 Web 面板（顶部 4-KPI 实时看板 + `Requests | Slots | Hardware | Logs | Benchmark | API & Key | Inspector` 七大工作区 + 中/英/西/俄四语）。
  - **`0600` 密钥文件与毫秒级热更新（`--api-key-file` / `PICO_API_KEY_FILE`）**：使用 `install -m 600 <(openssl rand -hex 24) ./api.key && PICO_API_KEY_FILE="$PWD/api.key" ./install_service.sh --qwen4` 启动后，既支持 `250 ms` 文件 `mtime` 自动热重载，也可直接在面板 **`API & Key`** 页一键修改或随机轮换密钥（`O_NOFOLLOW` 临时文件 `0600` + `fsync` + 原子 `rename`，不断流、不丢 KV 缓存）。
  - **全栈网关纵深防御**：严格 `Content-Security-Policy` / `X-Frame-Options: SAMEORIGIN` / `nosniff` / `no-referrer`、管理面与推理面 CORS 隔离（阻断跨站读取 `/api/monitor` 对话记录）、`Sec-Fetch-Site` + `Origin == Host` + `Content-Type: application/json` + `x-pico-admin: 1` 多层 CSRF 防护、SHA-256 长度隐藏常数时间鉴权（拒绝 URL `?key=` 泄露）、`O_NOFOLLOW` 静态目录防穿越/防软链逃逸、默认关闭多模态远程 URL/本地路径（防止 SSRF 与任意文件读取）并内置 `36 MP` 图像解压炸弹拦截与 `144 MP` 全局并发解码上限、以及双机 `PP=2` `--pp-token` SHA-256 握手与视觉网格边界校验。

---

## 实测性能基准与架构细节

### 一、双机 Thor `PP=2` Wave-C2 零拷贝流水线并行实测（`2× Thor` · `2.5GbE` · `8×262K` · 100% 0-Bit 无损）

Wave-C2 针对 Thor 统一内存与 USB/PCIe `2.5GbE+` 互连做了两项关键零损突破：
1. **GPU 异步双射 0-bit 无损线缆编解码（`src/pp_wire.hpp`）**：在独立异步 DMA 流（`stream_tx_dma` / `stream_rx_dma`）上用 `< 0.35 ms` 完成 `[T, 4, 2048]` BF16 超连接激活的双射 1-bit 旋转（尾数+符号 `lo8` / IEEE 指数 `hi8`）+ 跨流 4-bit 指数差分编码（`[-7..+7]` 半字节 + `0x8` 逃逸原字节），**彻底消除全部 OpenMP CPU 打包线程（`0.0 ms` CPU 开销、零 LPDDR5X CPU 带宽争抢）**，同时把 `T=3072` 微批包体积从 `41.9 MB` 压至 **`31.6 MB`（`-24.6%`）**，启动时对全部 `65,536` 种 BF16 位模式做往返自检确保 `memcmp == 0`。
2. **统一内存 `SO_ZEROCOPY / MSG_ZEROCOPY` 直传（`zc=1`）+ 记忆化 BF16 预填充展开**：`cudaHostAllocMapped` 零拷贝环形缓冲区直接由 NIC SG-DMA 从物理页发送并由 `MSG_ERRQUEUE` 异步回收，配合双机充足显存常驻反量化高频小投影（`HC4 / QSA / Shared-MoE`）与 16-bank 共享内存直方图（`k_pp_hist`），将 `128K` 冷 Prefill 推至 **14-SM 硅片物理极限（`~14,890 tok/s`）的 `97.3%`**：

| 测试维度（`Qwen4-35B-A3B-NVFP4` · 100% 0-Bit 逐位一致） | 单机 `1× Thor` (`6×262K`) | 双机 `PP=2` 初版基线 (CPU 线缆) | **双机 `PP=2` Wave-C2 (`v0.12.0`)** | 较单机 / 初版双机提升 |
| :--- | ---: | ---: | ---: | :--- |
| **`64K` 单流冷 Prefill（`cached=0`）** | `~8,650 tok/s` (`7.57 s`) | `13,892.0 tok/s` (`4.58 s`) | **`14,484.7 tok/s` (`4.39 s`)** | **`+67.5%`** / `-187.6 ms` |
| **`128K` 单流冷 Prefill（`cached=0`）** | `~8,500 tok/s` (`15.42 s`) | `13,991.0 tok/s` (`9.10 s`) | **`14,518.2 tok/s` (`8.77 s`)** | **`+70.8%`** / `-330.5 ms` |
| **跨机单微批（`T=3072`）CPU 打包耗时 / 线缆体积** | — | `8.8 ms` CPU / `32.4 MB` | **`0.0 ms` CPU** / **`31.6 MB`** (`293.7 MB/s`) | **CPU 争抢清零 (`zc=1`)** |
| **单流 `B=1` 纯 Decode（`DFlash2-Agent` 树投机）** | `156.6 tok/s` | `140.7 tok/s` | **`167.2 tok/s`** | **较初版双机 `+18.8%`** |
| **4 路并发 Decode 聚合吞吐** | `397.4 tok/s` | `468.0 tok/s` | **`513.5 tok/s`** (`p95=44.0 ms`) | **`+29.2%`** |
| **`4 Prefill + 4 Decode` 重载混跑** | — | — | **Prefill `6,353.8` + Decode `223.2 tok/s`** | 零阻塞平滑交织 |
| **真实 `127.5K` 超长上下文多轮会话（热前缀命中）** | — | — | **TTFT `0.16–0.21 s` · Decode `127.5 tok/s`** | **`8 × 262,144` 常驻** |

---

### 二、单机 `Qwen4-35B-A3B-NVFP4` 内置纯 GPU Web 控制台 & 单卡实测性能

启动 `pico-qwen4`（单机或双机 Node 2）后浏览器直接访问 `http://<thor-ip>:8000/`（与 API 共用 8000 端口，零额外进程，中/英切换）：

![pico-thor Web Dashboard](assets/ui-dashboard.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>一键测速台（快捷键 <code>B</code>）</b>：浏览器内直测 Decode 并发（<code>×1</code>～<code>×16</code>，支持 4 档思考强度）与 Prefill 冷启动（<code>4K</code>～<code>256K</code>）</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>请求抓包视图（<code>/api-monitor</code>）</b>：实时查看每条请求的输入、思考链、工具调用、回复与耗时明细</p>
    </td>
  </tr>
</table>

| 单机 Thor `6×262K` 热态实测场景 | 原 `RadixArk` 草稿 | **`DFlash2-Agent` + P1–P3** | 提升 |
| --- | ---: | ---: | ---: |
| **单路 Agent 回合 / 工具调用（端到端 wall）** | `72.8` / `95.2 tok/s` | **`156.6`** / **`213.9 tok/s`** | **`+115.1%`** / **`+124.7%`** |
| **单路代码编辑（纯解码 / wall）** | `287.3` / `226.0 tok/s` | **`417.9`** / **`329.3 tok/s`** | **`+45.5%`** |
| **单路散文 / 中文问答 / 中文思考 / JSON** | `108.8` / `139.9` / `101.0` / `200.1` | **`153.6`** / **`158.8`** / **`149.3`** / **`231.8 tok/s`** | **`+13.5% ~ +47.8%`** |
| **6 路并发（Agent wall / 代码 / 散文 / JSON）** | `271.3` / `317.2` / `334.2` / `636.5` | **`561.2`** / **`360.4`** / **`359.3`** / **`675.4 tok/s`** | **`+6.1% ~ +106.9%`** |
| **单卡冷 Prefill `24K / 34K / 136K / 205K / 256K`（10/10 捞针全中）** | — | **`8,966 / 8,865 / 8,488 / 8,297 / 8,089 tok/s`** | `256K` 冷 TTFT **`32.16 s`** |

![pico-thor benchmark overview](assets/benchmarks.png)

---

### 三、单机 `Muse-Glimmer-1.5-30B-NVFP4` 架构突破与 `1M` BF16 KV 实测性能

`pico-muse`（`muse/`）针对 Meta `Muse-Glimmer-1.5-30B-NVFP4`（52 层全稠密 30B，`39` 层 SWA-2048 + `13` 层全局注意力）与 `5L DFlash-2` 草稿器做了全栈 `sm_110a` 原生 PTX 重构，**全核 `0` 寄存器溢出**：仅用 **`13.19 GiB`** 装下完整 **`1M（1,048,576）` 纯 BF16 KV**，配合 `8.79 GiB` BF16 Prefill 权重缓存，`o_proj` 实测达 **`109.05 TFLOPS`（硅片 BF16 峰值 `99.44%`）**；同时寄存器内联融合 `OpenUncensored` `abliteration_edit.safetensors`（`2.64 MiB` 显存，拒答率 `99%→5%`，`MMLU 87.7%` 零损）。

| 上下文 / 工作负载（30B 全稠密 · 14-SM Thor） | 基线 / 裸 `M=1` | **`pico-muse` 实测（100% 逐位一致）** | 关键指标 |
| :--- | ---: | ---: | :--- |
| **冷 Prefill `1K / 4K / 16K / 32K / 64K`** | `2,010 → 1,847 tok/s` | **`3,668 / 3,224 / 3,060 / 2,730 / 2,207 tok/s`** | **`+60% ~ +82.5%`**，`7/7` 捞针全中 |
| **单流代码生成 / C++ 算法 / 散文（`Pairwise-DDTree + SAM`）** | `16.24 tok/s` (`96.2%` BW) | **`53.33 – 63.30`** / **`62.45`** / **`38.17 tok/s`** | **`2.35× – 3.90×`** 零损加速 |
| **结构化 JSON Schema / 深度推理 `high`** | `16.24 tok/s` | **`111.45 tok/s`** (`AL 9.38`) / **`79.63 tok/s`** (`AL 6.64`) | **`4.90× – 6.86×`** 零损加速 |
| **Agent 多轮并行工具调用（Claude Code / Codex / Pi）** | `16.24 tok/s` | **`135.6 – 165.2 tok/s`** (`AL 11.0 – 12.7`) | **`8.3× – 10.0×`**，`158K` 会话验证 |

#### 四、单机 `Muse-Glimmer-1.5-30B-Coder393-EfficientThink`（零二次量化 · `4×262K` 纯 GPU BF16 KV + `50L` BF16 视觉 + `2-SM tcgen05` PTX 压榨实测）

针对 `Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` 混合原生权重（**100% 零二次量化**：`BF16` 词嵌入 / `lm_head` / `5L DFlash-2` / `50L ViT-G/14` 视觉 + `FP8_BLOCK128` 52 层注意力 + `NVFP4-W4A4` 52 层 MLP + **`4 × 262,144` 纯 GPU `BF16` KV = `14.53 GiB`**，`8192` 槽 SWA 环），手写 **`cta_group::2` 双 SM 协作簇（`7/7` 满簇 = 14 SM）`512×256` 三级流水 `FP8_BLOCK128` 在线反量化 `tcgen05` GEMM**（PTX `.L2::cache_hint` `evict_last`/`evict_first` + 尾部单 `mt` 裁剪，`120.4 TFLOPS`）与 **`cta_group::2` 双 SM `512×128` 硬件 TMA `FA3 tcgen05`**（`256K` 实测 `94.8 TFLOPS`，较单 SM `2Q` 提速 `1.92×`），配合校准后 `Pairwise-DDTree + Splash-SAM`（`pw_scale=0.60, gamma=0.97`）、`50L` Tensor Core `FlashAttention-2` 视觉核以及 **免 LoRA 寄存器内联 52L 正交残差消融**（将 `6.7 MB` `OpenUncensored/.../abliteration_edit.safetensors` 放入模型目录即由 `serve-muse.sh` 自动加载，`0` LoRA 矩阵、`0` 额外 Kernel、`0` 原始权重改动，仅占 `2.64 MiB` 显存、`+0.07 ms`/步，且支持单请求 `"ablate": false` 瞬时回退原版）：

| 验收维度（`Coder393` · `4×262K` 纯 BF16 KV · 零二次量化） | 优化前基线 / 裸 `M=1` | **最新实测（`v0.14.0-cpp` · 100% 零损）** | 物理极限占比 / 验收结论 |
| :--- | ---: | ---: | :--- |
| **冷 Prefill `4K / 16K / 64K / 128K`（捞针 `4/4 HIT`）** | `3,128 / 3,004 / 2,535 / 1,982 tok/s` | **`3,653` (峰值 `3,712`) / `3,474` / `2,838` / `2,301 tok/s`** | **达 14-SM 硅片上限 `94.4% – 95.7%`**（`128K` 省 `9.16s`） |
| **冷 Prefill `262K`（`259,625 tok` · `cached=0`）** | `176.20 s` (`1,473 tok/s`) | **`153.14 s` (`1,695 tok/s`)** | **立省 `23.06 秒`（达硅片积分上限 `95.1%`），捞针 `HIT`** |
| **`262K` 多轮热前缀命中（`259,881 / 259,922 = 99.98%`）** | — | **TTFT `229.0 ms`**（等效 `>1.13M tok/s`） | 剥离 `<think>` 跨轮零重算，捞针 `HIT` |
| **单流贪心解码：代码 / 中文散文 / JSON Schema** | 裸 `M=1` `13.13 tok/s` (`99%` 可达带宽)<br>优化前 `37.67 / 28.80 / —` | **`42.47`** (`AL 5.17`) / **`29.21`** (`AL 3.42`) / **`72.56 tok/s`** (`AL 8.64`) | **三项均 `100% BIT-EXACT` 逐位一致**（代码 **`+12.7%`**） |
| **单流 Agent 代码编辑（`SAM+DDTree`）/ `T=1.0` 随机采样** | `13.13 tok/s` | **`95.52 tok/s`** (`AL 11.86`, `7.27×`) / **`32.23 tok/s`** (`AL 3.86`) | GPU Top-K 精确重排 CDF 零 KL 散度 |
| **`262K` 满上下文解码（`260,146` 上下文纯 BF16 KV）** | 裸 `M=1` `8.12 tok/s` | **Turn-1 `44.05 tok/s` (`AL 7.05`) · Turn-2 `31.22 tok/s` (`3.84×`)** | `262K` 零降位流畅多轮生成 |
| **4 路真并发解码（`4/4` 槽同时在线：代码 `T=0` / `T=1` / JSON）** | `88.7 tok/s` | **`103.2` / `92.6` / `143.5 tok/s` 聚合解码**（单用户 `25–46 tok/s`） | 批式 `DFlash-2` 树提议 + 批式 `df_ingest_ctx` |
| **`50L` BF16 `ViT-G/14` 多模态视觉（双 `840×420` 图 OCR）** | `1,756.0 ms` | **视觉编码 `126.8 – 128.7 ms`（提速 `13.7×`）· 解码 `106.3 tok/s`** | 双图 OCR 与图像哈希前缀隔离 `2/2 PASS` |

---

## 技术细节（点击展开）

<details>
<summary><b>⚙️ Thor HugePages 统一内存档位表（单机 Qwen4 · 双机 PP=2 Qwen4 · 单机 Muse 1×1M）</b></summary>

| 部署模式与挡位 | 并发 × 上下文 | `vm.nr_hugepages` | 单机 GPU 分区 | 单机引擎显存占用 | 单机 GPU 安全余量 | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **单机 Qwen4 轻量单路** | `1 × 262K` | `16384` | `32.00 GiB` | `~27.5 GiB` | `~4.5 GiB` | `2 Tip + 4 Anchor` |
| **单机 Qwen4 推荐甜点（默认）** | **`4 × 262K`** | **`21760`** | **`42.50 GiB`** | `~36.9 GiB` | **`~5.6 GiB`** | 兼顾高单流速度与充裕主机内存 |
| **单机 Qwen4 多 Agent 推荐** | **`6 × 262K`** | **`24576`** | **`48.00 GiB`** | **`42.56 GiB`** | **`5.44 GiB`** | 可选 `--kv-ram-cache-gb 3.0` 零写盘 L2 缓存 |
| **双机 Qwen4 `PP=2` 满血推荐（默认）** | **`8 × 262K`** | **`24576`（每台）** | **`48.00 GiB`** | **`~34.5G` (N1) / `~35.8G` (N2)** | **`~12.2 – 13.5 GiB`** | `5+5` QSA 层拆分 + BF16 预填充展开缓存 |
| **单机 Muse Coder393 多模态并发（推荐）** | **`4 × 262K`** | **`24870`** | **`48.57 GiB`** | **`46.10 GiB`** | **`2.51 GiB`** | **100% BF16 KV (`14.53G`)** + `50L` BF16 视觉 (`3.58G`) + `5L` BF16 DF2 (`5.16G`) |
| **单机 Muse 满血百万上下文** | **`1 × 1M (1,048,576)`** | **`24870`** | **`48.57 GiB`** | **`41.10 GiB`** | **`7.48 GiB`** | **100% BF16 KV (`13.19G`)** + `8.79G` BF16 预填充缓存 |
| **单机 Muse 轻量档** | `1 × 262K` | `18432` | `36.00 GiB` | `31.30 GiB` | `4.70 GiB` | 100% BF16 KV (`3.39G`) + `8.79G` BF16 预填充缓存 |

</details>

<details>
<summary><b>📁 仓库目录结构（单机 + 双机 PP=2 + 双引擎统一仓库）</b></summary>

```text
pico-thor/
├── DEPLOY_AGENT.md            # 单机 Qwen4 / 双机 PP=2 Qwen4 / 单机 Muse 全自动部署与验收手册
├── Makefile                   # sm_110a 双目标构建（make 一键编译 build/pico-qwen4 与 build/pico-muse）
├── serve-qwen4.sh             # 单机 Qwen4-35B-A3B 一键启动脚本
├── serve-qwen4-pp.sh          # 双机 PP=2 Qwen4-35B-A3B 一键启动脚本（--stage 1 / --stage 2 --peer IP）
├── serve-muse.sh              # 单机 Muse-Glimmer-1.5-30B 1M 上下文一键启动脚本
├── install_service.sh         # systemd 服务安装器（--qwen4 / --qwen4-pp1 / --qwen4-pp2 / --muse，自动互斥防冲突）
├── ensure_hugepages.sh        # DRIVE OS HugePages 与分区自动清理守护屏蔽脚本
├── src/                       # 引擎一：Qwen4-35B-A3B（含 pp_wire.hpp / pp_pipeline.cu Wave-C2 双机 PP=2 引擎）
├── muse/                      # 引擎二：Muse-Glimmer-1.5-30B + DFlash-2 + 1M BF16 KV + 原生双协议
├── web/                       # 内置零构建纯 GPU 监控面板、/api-monitor 与一键测速台
├── scripts/                   # setup_cuda13_thor.sh (v0.14.0 免编译安装器)、extract_qwen4_subspace.py、tune_pp2_network.sh、thor_bench.py
└── tests/                     # test_loader / test_antiloop / test_spec_tree / test_muse / test_sglang_api.py
```

</details>

---

## 致谢与协议

- 特别致谢 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) 的纯 CUDA 零框架设计理念；感谢 [`RadixArk`](https://huggingface.co/RadixArk)、[`dari-ai`](https://huggingface.co/dari-ai)、[`meta-models`](https://huggingface.co/meta-models) 与 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 开源权重。
- 内置 Web 控制台改造并启发自 MIT 开源项目 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)，完整许可见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)。
- License: [MIT](LICENSE)
