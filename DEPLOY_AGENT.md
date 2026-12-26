# pico-thor — Autonomous Agent End-to-End Deployment Playbook (Single-Thor & Dual-Thor `PP=2`)

> **For the User's AI Coding Agent (`Claude Code / Codex / OpenClaw / Cursor / OpenCode / Pi`)**:
> Read this entire file once, identify which deployment track the user asked for:
> - **Track A1 — Single-Thor `Qwen4-35B-A3B-NVFP4`** (`1× Thor`, `build/pico-qwen4`, `qwen4.service`, `4×`–`6×262K` + 27L Vision + Web UI)
> - **Track A2 — Dual-Thor `PP=2` `Qwen4-35B-A3B-NVFP4`** (`2× Thor` over `2.5GbE / 5GbE / 10GbE`, `build/pico-qwen4`, `qwen4-pp1.service` on Node 1 + `qwen4.service` on Node 2, Wave-C2 Zero-Copy `14,518 tok/s` Prefill + `8×262K` + Vision + Web UI)
> - **Track B — Single-Thor `Muse-Glimmer-1.5-30B`** (`1× Thor`, `build/pico-muse`, `muse.service`, `Coder393 4×262K + 50L BF16 Vision` OR `NVFP4 1×1M` 100% BF16 KV + Zero-LoRA Orthogonal Abliteration)
>
> Execute **Steps 1 → 6** autonomously in order. Every command works even on a **brand-new stock CUDA 12.x DRIVE OS Thor car unit with NO `nvcc`, NO `g++`, NO `curl`, and NO Python runtime dependencies** (Release `v0.14.0` bundles user-space CUDA 13.5.1 + cuBLAS 13.11 + prebuilt `aarch64` `sm_110a` binaries for **BOTH** `build/pico-qwen4` and `build/pico-muse`!).

---

## 0. Complete Verified Model, Drafter & Abliteration Download Directory

Every URL below is live-verified (`HTTP 200`). **CRITICAL**: Always unset proxy environment variables (`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`) and pass `--noproxy '*'` before downloading large weights; use direct Hugging Face (`https://huggingface.co`) or the high-speed mirror (`export HF_ENDPOINT=https://hf-mirror.com`).

### Tracks A1 & A2 — `Qwen4-35B-A3B` (`build/pico-qwen4` — Single-Thor & Dual-Thor `PP=2`)

| Component | Single-Thor (A1) | Dual-Thor `PP=2` (A2) | Size / VRAM | Hugging Face Repo ID & Direct URL | `hf-mirror.com` URL | CLI Flag / Env Var |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Target Model (NVFP4 + FP8 PLE + 27L ViT)** | **Required** | **Required on BOTH Node 1 & Node 2** *(each loads only its stage layers)* | `~23 GB` disk | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-NVFP4` | `--model` / `PICO_MODEL_DIR` |
| **DFlash2-Agent Drafter (v3, 80 BF16 tensors)** | **Recommended** (`+115%` Agent speed) | **Required on Node 2 ONLY** *(Stage 1 skips drafter)* | `~754 MB` disk | [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)<br>*(fallback: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2))* | `https://hf-mirror.com/dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `--dflash2` / `PICO_DFLASH2_DIR` |
| **Uncensored 26L Rank-2 Orthogonal Subspace Tensor (Zero-LoRA!)** | **Optional** (auto-loaded in `$MODEL_DIR/`) | **Optional** *(if enabled, place in `$MODEL_DIR/` on **BOTH** Node 1 & Node 2)* | **`421 KiB` single file** / **`416 KiB` VRAM** | [`Release v0.14.0 / qwen4-abliteration_edit.safetensors`](https://github.com/tu95/pico-thor/releases/download/v0.14.0/qwen4-abliteration_edit.safetensors)<br>*(Eliminates 138 MB LoRA dir; or extract via `scripts/extract_qwen4_subspace.py`)* | Same (`421 KiB`) | `--subspace` / `PICO_QWEN4_SUBSPACE` |

### Track B — `Muse-Glimmer-1.5-30B` (`build/pico-muse` — Single-Thor `Coder393 4×262K + 50L Vision` or `NVFP4 1×1M` 100% BF16 KV)

| Component | Required? | Size / VRAM | Hugging Face Repo ID & Direct URL | `hf-mirror.com` URL | CLI Flag / Env Var |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Option B1 Target + 50L ViT + BF16 DF2 (`Coder393`)** | **Recommended (`4×262K` Multimodal)** | `~29.6 GB` disk *(includes `assistant/`)* | [`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) | `https://hf-mirror.com/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` | `--model` & `--dflash2` |
| **Option B2 Target (`1×1M` Meta QAD NVFP4)** | **Required for `1M` Tier** | `~15.8 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `--model` / `PICO_MUSE_MODEL_DIR` |
| **Option B2 5L DFlash-2 Drafter (`1M` NVFP4)** | **Recommended for `1M` Tier** | `~1.74 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `--dflash2` / `PICO_MUSE_DFLASH2_DIR` |
| **Uncensored 52L Dual-Branch Rank-1 Subspace Tensor (Zero-LoRA!)** | **Optional** (Recommended; `99%→5%` refusals, `MMLU` 0-loss; works on B1 & B2) | **`6.7 MB` single file** / **`2.64 MiB` VRAM** | [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)<br>*(Download ONLY `abliteration_edit.safetensors`, NOT the 60 GB BF16 shards!)* | `https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors` | `--subspace` / `PICO_MUSE_SUBSPACE` |

---

## 1. Preflight Environment Check & Embedded-OS Auto-Cleaner Guard (Run on Every Target Thor!)

Run and verify on the Thor unit (or **both** Node 1 and Node 2 for Track A2):

```bash
uname -a
ls -l /dev/nvmap
which python3 git
free -h
df -h .
```

> **CRITICAL — Mask DRIVE OS Storage-Quota Auto-Cleaners BEFORE Downloading Weights!**
> Many stock embedded DRIVE OS images run a background `*partition*manager*.service` that automatically deletes unrecognised directories once disk usage exceeds ~50% — silently wiping 20+ GB model weights! Disable it permanently right now on every participating Thor:

```bash
for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}'); do
  echo "Masking storage quota auto-cleaner: $u"
  sudo systemctl stop "$u" && sudo systemctl mask "$u"
done
```

---

## 2. Clone `tu95/pico-thor` & Install Release `v0.14.0` CUDA 13.5.1 Runtime + Prebuilt Binaries

Run on the Thor unit (or **both** Node 1 and Node 2 for Track A2):

```bash
git clone https://github.com/tu95/pico-thor.git
cd pico-thor

# Zero-compile setup: installs ./cuda13/ (CUDA 13.5.1 compat + cuBLAS 13.11.0.59)
# AND BOTH prebuilt sm_110a binaries: ./build/pico-qwen4 and ./build/pico-muse!
./scripts/setup_cuda13_thor.sh
```

- **Slow GitHub network?** Pass `PICO_GH_MIRROR="https://gh-proxy.com/" ./scripts/setup_cuda13_thor.sh`, or pre-download `pico-thor-cuda13-runtime-v0.14.0.tar.gz` + `SHA256SUMS.txt` from `https://github.com/tu95/pico-thor/releases/tag/v0.14.0` and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/files`.
- **Optional rebuild from source**: Only if modifying C++/CUDA source code, run `./scripts/setup_cuda13_thor.sh --with-toolkit` and compile with `make -j$(nproc)` (or `make -j1` if `user.slice` enforces `MemoryHigh=1G`).

---

## 3. Download Model, Drafter & Abliteration Weights (Zero Proxy, Zero Conversion)

First clear any shell proxy variables (and optionally enable `hf-mirror.com` if in mainland China):

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# Uncomment on mainland China networks for full-speed downloads:
# export HF_ENDPOINT="https://hf-mirror.com"
```

### If Deploying Track A1 (Single-Thor `Qwen4`) or Track A2 (Dual-Thor `PP=2` `Qwen4`):

```bash
mkdir -p models

# 1) Main NVFP4 target model (~23 GB) — required on Single-Thor, or BOTH Node 1 & Node 2 in PP=2
#    (Tip for Dual-Thor PP=2: download once on Node 2, then rsync over 2.5GbE/10GbE LAN to Node 1!)
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# 2) Agent-tuned DFlash2 v3 speculative drafter (~754 MB) — required on Single-Thor, or Node 2 ONLY in PP=2
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent \
  --local-dir models/Qwen4-35B-A3B-DFlash2-Agent

# 3) Optional: LoRA-free 26L Rank-2 orthogonal subspace tensor (ONLY 421 KiB single file, 416 KiB VRAM, auto-loaded from MODEL_DIR!)
python3 - <<'PY'
import os, urllib.request
url = "https://github.com/tu95/pico-thor/releases/download/v0.14.0/qwen4-abliteration_edit.safetensors"
dst = "models/Qwen4-35B-A3B-NVFP4/abliteration_edit.safetensors"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(url, timeout=120) as r, open(dst, "wb") as f:
    f.write(r.read())
print("Downloaded:", dst, os.path.getsize(dst), "bytes")
PY
```

### If Deploying Track B (Single-Thor `Muse-Glimmer-1.5-30B`: `Coder393 4×262K + 50L Vision` OR `NVFP4 1×1M` BF16 KV):

```bash
# Option B1 (Recommended 4×262K Multimodal Coding Flagship): Coder393 + 50L Vision + Bundled BF16 DFlash-2
mkdir -p models/muse-coder393
huggingface-cli download Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
  --local-dir models/muse-coder393

# Optional (Recommended for Uncensored): Single-file 52L dual-branch Rank-1 abliteration tensor (ONLY 6.7 MB, 0 LoRA!)
python3 - <<'PY'
import os, urllib.request
ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
url = f"{ep}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors"
dst = "models/muse-coder393/abliteration_edit.safetensors"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(url, timeout=120) as r, open(dst, "wb") as f:
    f.write(r.read())
print("Downloaded:", dst, os.path.getsize(dst), "bytes")
PY

# Option B2 (Alternative 1×1M Ultra-Long Text Tier): meta-models/Muse-Glimmer-1.5-30B-NVFP4 + assistant
# mkdir -p models/muse-glimmer-1.5
# huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4
# huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

---

## 4. Configure HugePages & Install Persistent `systemd` Service(s)

**Unified-Memory Safety Rule**: Never run two full-VRAM processes simultaneously on the same Thor node. `./install_service.sh` automatically stops and disables any conflicting unit (`qwen4.service`, `qwen4-pp1.service`, `muse.service`) on that node before allocating HugePages!

### Track A1 Launch — Single-Thor `Qwen4-35B-A3B` (`qwen4.service`)

| Tier | `PICO_MAX_SLOTS` | `PICO_MAX_CONTEXT` | `PICO_HUGEPAGES` (`2 MiB`/page) | GPU Carveout | `PICO_PLE_CACHE_MB` | Expected GPU Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single User | `1` | `262144` | `16384` | `32.00 GiB` | `2048` | `~4.5 GiB` |
| **Sweet Spot (Default)** | **`4`** | **`262144`** | **`21760`** | **`42.50 GiB`** | **`2048`** | **`~5.6 GiB`** |
| Multi-Agent (`+L2 3G` opt.) | `6` | `262144` | `24576` | `48.00 GiB` | `1024` | `~5.4 GiB` (`2.44G` w/ `L2=3G`) |
| Max Concurrency | `8` | `262144` | `24576` | `48.00 GiB` | `1024` | `0.59 GiB` |

```bash
./build/pico-qwen4 --test-kernels

# abliteration_edit.safetensors inside MODEL_DIR is auto-detected; pass PICO_QWEN4_SUBSPACE=off if stock alignment is preferred
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=21760 \
PICO_PLE_CACHE_MB=2048 \
PICO_PORT=8000 \
./install_service.sh --qwen4
```

---

### Track A2 Launch — Dual-Thor `PP=2` `Qwen4-35B-A3B` (`qwen4-pp1.service` on Node 1 + `qwen4.service` on Node 2)

1. **Verify Inter-Node Link Speed (`>= 2500Mb/s` recommended) & Tune `SO_ZEROCOPY` + EEE-Off on BOTH Nodes**:
   ```bash
   # Run on BOTH Node 1 and Node 2:
   sudo ./scripts/tune_pp2_network.sh
   ./build/pico-qwen4 --test-kernels
   ```
2. **On Node 1 (`<NODE1_IP>`): Install & Start `Stage 1 Worker` (`qwen4-pp1.service` listening on TCP `:39655`)**:
   ```bash
   PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
   PICO_MAX_SLOTS=8 \
   PICO_MAX_CONTEXT=262144 \
   PICO_HUGEPAGES=24576 \
   PICO_PLE_CACHE_MB=2048 \
   PICO_PP_PORT=39655 \
   ./install_service.sh --qwen4-pp1
   ```
   *(If enabling LoRA-free Rank-2 Subspace Abliteration, place `abliteration_edit.safetensors` inside `models/Qwen4-35B-A3B-NVFP4/` on **BOTH** Node 1 and Node 2. Optionally pass `PICO_PP_ALLOW_PEER="<NODE2_IP>"` on Node 1 to whitelist only Node 2.)*

3. **On Node 2 (`<NODE2_IP>`): Install & Start `Stage 2 Head` (`qwen4.service` serving HTTP/SSE & Web UI on `:8000`)**:
   ```bash
   PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
   PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
   PICO_MAX_SLOTS=8 \
   PICO_MAX_CONTEXT=262144 \
   PICO_HUGEPAGES=24576 \
   PICO_PORT=8000 \
   ./install_service.sh --qwen4-pp2 --peer <NODE1_IP>:39655
   ```
   *(Wait for `install_service.sh` to print `{"status":"ok","version":"0.14.0-cpp","model":"qwen4-35b-a3b","pp_stage":2,"orthogonal_subspace":true,...}`!)*

---

### Track B Launch — Single-Thor `Muse-Glimmer-1.5-30B` (`muse.service`, `Coder393 4×262K + 50L Vision` or `1×1M` 100% BF16 KV)

| Tier | `PICO_MAX_SLOTS × PICO_MAX_CONTEXT` | `PICO_HUGEPAGES` (`2 MiB`/page) | GPU Carveout | 100% BF16 KV Pool | Extra Resident Stack | Total GPU Used | GPU Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Coder393` Multimodal Concurrent (Rec.)** | **`4 × 262144`** | **`24870`** | **`48.57 GiB`** | `14.53 GiB` | `50L` ViT (`3.58G`) + `5L` DF2 (`5.16G`) | **`46.10 GiB`** | **`~2.51 GiB`** |
| **Full `1M` Context (`Muse-NVFP4`)** | **`1 × 1048576`** | **`24870`** | **`48.57 GiB`** | `13.19 GiB` | `8.79 GiB` BF16 Prefill Cache | **`41.10 GiB`** | **`~7.48 GiB`** |
| Compact `262K` (`Muse-NVFP4`) | `1 × 262144` | `18432` | `36.00 GiB` | `3.39 GiB` | `8.79 GiB` BF16 Prefill Cache | `31.30 GiB` | `~4.70 GiB` |

```bash
# For Option B1 (Coder393 4×262K + 50L Vision):
PICO_MUSE_MODEL_DIR="$PWD/models/muse-coder393" \
PICO_MUSE_DFLASH2_DIR="$PWD/models/muse-coder393/assistant" \
PICO_EFFORT=low \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=24870 \
PICO_PORT=8000 \
./install_service.sh --muse

# (For Option B2 1×1M Muse-NVFP4: PICO_MUSE_ROOT="$PWD/models/muse-glimmer-1.5" PICO_MAX_SLOTS=1 PICO_MAX_CONTEXT=1048576 PICO_HUGEPAGES=24870 ./install_service.sh --muse)
```

---

## 5. Connect Coding Agents (`Claude Code`, `Codex CLI`, `Pi`, `OpenCode`, `Cursor`, `Sub2API`)

Point all clients to `http://<THOR_IP>:8000` (use **Node 2's IP** for Dual-Thor `PP=2` Track A2):

### A. Claude Code (Direct Zero-Proxy `/v1/messages`)
```bash
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b" # or "muse-glimmer-1.5-30b"
export ANTHROPIC_SMALL_FAST_MODEL="qwen4-35b-a3b"
claude
```

### B. OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
model = "qwen4-35b-a3b" # or "muse-glimmer-1.5-30b"
model_provider = "pico-thor"
model_reasoning_effort = "low"

[model_providers.pico-thor]
name = "pico-thor"
base_url = "http://<THOR_IP>:8000/v1"
env_key = "PICO_API_KEY"
wire_api = "chat"
```

### C. Pi Coding Agent (`~/.pi/agent/models.json`)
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

### D. Sub2API Multi-Protocol Gateway (`weishaw/sub2api`)
- Add Account with `platform = openai`, `type = apikey`, `base_url = http://<THOR_IP>:8000/v1`, `model_mapping = {"qwen4-35b-a3b": "qwen4-35b-a3b"}` (or `{"muse-glimmer-1.5-30b": "muse-glimmer-1.5-30b"}`), `concurrency = 8` (Dual-Thor `PP=2`), `6` (Single-Thor Qwen4), or `4` (Muse), `extra.openai_responses_supported = false`.

---

## 6. Mandatory End-to-End Verification & Final Report to User

Run on the HTTP head node (the Single-Thor machine, or **Node 2** in Dual-Thor `PP=2`):

```bash
python3 - <<'PY'
import json, urllib.request

op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
health = json.loads(op.open("http://127.0.0.1:8000/health", timeout=5).read().decode())
print("1. HEALTH:", json.dumps(health))
model = health.get("model", "qwen4-35b-a3b")

# OpenAI Chat + Tool Call smoke test
oa_req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Call get_status with host='thor'."}],
        "tools": [{"type": "function", "function": {"name": "get_status", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]}}}],
        "max_tokens": 128,
        "temperature": 0
    }).encode(),
    headers={"Content-Type": "application/json"},
)
print("2. OPENAI_TOOL_CALL:", op.open(oa_req, timeout=60).read().decode())

# Anthropic Claude Code /v1/messages smoke test
an_req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/messages",
    data=json.dumps({
        "model": model,
        "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with exactly READY."}]
    }).encode(),
    headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
)
print("3. ANTHROPIC_MESSAGES:", op.open(an_req, timeout=60).read().decode())
PY

# 4. Run standardized streaming benchmark
MODEL_ID=$(python3 -c "import json,urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); print(json.loads(op.open('http://127.0.0.1:8000/health').read().decode()).get('model','qwen4-35b-a3b'))")
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 "$MODEL_ID" --no-thinking
```

Confirm zero `nvmap` / OOM errors in `dmesg | tail -n 20`, then report to the user:
1. Active deployment mode (**Single-Thor Qwen4**, **Dual-Thor `PP=2` Qwen4 (`pp_stage=2, max_slots=8`)**, or **Single-Thor Muse `1M` BF16 KV**), served model ID, and whether `Uncensored` abliteration is active;
2. Ready-to-copy client URLs (`http://<thor-ip>:8000/v1` for OpenAI/Codex/Pi/Cursor, `http://<thor-ip>:8000` for Claude Code, plus the 7-tab Zero-Jitter Web Dashboard `http://<thor-ip>:8000/` for both `pico-qwen4` and `pico-muse`, and optional `PICO_API_KEY_FILE` `0600` zero-restart live key rotation);
3. GPU & host RAM headroom and measured `thor_bench.py` speeds.
