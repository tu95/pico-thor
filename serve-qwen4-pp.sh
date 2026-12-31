#!/usr/bin/env bash
set -euo pipefail

# Turnkey launcher for Dual-Thor PP=2 Pipeline-Parallel Qwen4-35B-A3B-NVFP4:
#   - Node 1 (Stage 1 Worker, L0..20 + PLE):
#       ./serve-qwen4-pp.sh --stage 1
#   - Node 2 (Stage 2 Head, L21..39 + 27L ViT + DFlash2-Agent + HTTP/SSE/WebUI :8000):
#       ./serve-qwen4-pp.sh --stage 2 --peer <NODE1_IP>

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Auto-detect self-contained CUDA 13 + cuBLAS 13.11 runtime (installed via scripts/setup_cuda13_thor.sh)
if [[ -d "$ROOT_DIR/cuda13/rt/bin" ]]; then
    export PATH="$ROOT_DIR/cuda13/rt/bin:$PATH"
fi
CUDA13_LD=""
for _d in "$ROOT_DIR/cuda13/cublas/lib" "$ROOT_DIR/cuda13/compat" "$ROOT_DIR/cuda13/rt/lib"; do
    if [[ -d "$_d" ]]; then
        CUDA13_LD="${CUDA13_LD:+$CUDA13_LD:}$_d"
    fi
done
if [[ -n "$CUDA13_LD" ]]; then
    export LD_LIBRARY_PATH="${CUDA13_LD}:${LD_LIBRARY_PATH:-}"
fi

if [[ -n "${PICO_EXTRA_PATH:-}" ]]; then
    export PATH="${PICO_EXTRA_PATH}:$PATH"
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${PICO_EXTRA_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
fi

PP_STAGE="${PICO_PP_STAGE:-}"
PP_PEER="${PICO_PP_PEER:-}"
PP_BIND="${PICO_PP_BIND:-0.0.0.0}"
PP_PORT="${PICO_PP_PORT:-39655}"
PP_ALLOW_PEER="${PICO_PP_ALLOW_PEER:-}"
PP_TOKEN="${PICO_PP_TOKEN:-}"
PP_SPLIT="${PICO_PP_SPLIT:-21}"
PP_CHUNK="${PICO_PP_CHUNK:-3072}"
PP_DEPTH="${PICO_PP_DEPTH:-8}"
PP_MIXED_CHUNK="${PICO_PP_MIXED_CHUNK:-1024}"
PP_WIRE_MODE="${PICO_PP_WIRE_MODE:-gpu}"

MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${PICO_DFLASH2_DIR:-}"
SUBSPACE_PATH="${PICO_QWEN4_SUBSPACE:-${PICO_SUBSPACE:-}}"
SUBSPACE_ALPHA="${PICO_QWEN4_SUBSPACE_ALPHA:-${PICO_SUBSPACE_ALPHA:-}}"
DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
MAX_SLOTS="${PICO_MAX_SLOTS:-8}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8000}"
WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
API_KEY="${PICO_API_KEY:-}"
API_KEY_FILE="${PICO_API_KEY_FILE:-}"
CORS_ORIGIN="${PICO_CORS_ALLOW_ORIGIN:-}"
KV_RAM_CACHE_GB="${PICO_KV_RAM_CACHE_GB:-0}"
EXTRA_ARGS="${PICO_EXTRA_ARGS:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage|--pp-stage) PP_STAGE="$2"; shift 2 ;;
        --peer|--pp-peer)   PP_PEER="$2"; shift 2 ;;
        --pp-bind)          PP_BIND="$2"; shift 2 ;;
        --pp-port)          PP_PORT="$2"; shift 2 ;;
        --pp-allow-peer)    PP_ALLOW_PEER="$2"; shift 2 ;;
        --pp-token)         PP_TOKEN="$2"; shift 2 ;;
        --pp-split)         PP_SPLIT="$2"; shift 2 ;;
        --pp-chunk)         PP_CHUNK="$2"; shift 2 ;;
        --pp-depth)         PP_DEPTH="$2"; shift 2 ;;
        --pp-mixed-chunk)   PP_MIXED_CHUNK="$2"; shift 2 ;;
        --pp-wire-mode)     PP_WIRE_MODE="$2"; shift 2 ;;
        --model)            MODEL_DIR="$2"; shift 2 ;;
        --dflash2)          DFLASH2_DIR="$2"; shift 2 ;;
        --subspace)         SUBSPACE_PATH="$2"; shift 2 ;;
        --subspace-alpha)   SUBSPACE_ALPHA="$2"; shift 2 ;;
        --max-slots)        MAX_SLOTS="$2"; shift 2 ;;
        --max-context)      MAX_CONTEXT="$2"; shift 2 ;;
        --host)             HOST="$2"; shift 2 ;;
        --port)             PORT="$2"; shift 2 ;;
        --alias)            ALIAS="$2"; shift 2 ;;
        --api-key)          API_KEY="$2"; shift 2 ;;
        --api-key-file)     API_KEY_FILE="$2"; shift 2 ;;
        --cors-origin)      CORS_ORIGIN="$2"; shift 2 ;;
        -h|--help)
            cat <<EOF
Usage:
  Node 1 (Stage 1 Worker): $(basename "$0") --stage 1 [options]
  Node 2 (Stage 2 Head):   $(basename "$0") --stage 2 --peer <NODE1_IP[:PORT]> [options]

Options (also configurable via PICO_PP_* / PICO_* env vars):
  --stage 1|2              Pipeline stage (1 = Worker L0..20+PLE, 2 = Head L21..39+ViT+DFlash2+HTTP)
  --peer HOST[:PORT]       Stage 1 peer address (required for --stage 2; default port: 39655)
  --pp-bind ADDR           Stage 1 TCP bind address (default: 0.0.0.0)
  --pp-port N              Stage 1 TCP port (default: 39655)
  --pp-allow-peer IP       Optional Stage 1 allowed peer IPv4 whitelist
  --pp-split N             Pipeline split layer 20..23 (default: 21)
  --pp-chunk N             Prefill chunk tokens (default: 3072)
  --pp-depth N             Rolling prefill pipeline depth (default: 8)
  --pp-mixed-chunk N       Mixed prefill+decode chunk tokens (default: 1024)
  --pp-wire-mode MODE      gpu (default, 0-bit lossless + MSG_ZEROCOPY) | raw | cpu
  --model DIR              Qwen4-35B-A3B-NVFP4 directory (default: ./models/Qwen4-35B-A3B-NVFP4)
  --dflash2 DIR            Qwen4-35B-A3B-DFlash2-Agent directory (Stage 2 only)
  --subspace FILE          Optional 421 KiB LoRA-free rank-2 subspace file (auto-detected in MODEL_DIR; must match on both nodes)
  --subspace-alpha F       Optional subspace projection strength multiplier (default: 1.0)
  --max-slots N            Concurrent slots 1..8 (default: 8 = 8x262K across 2 Thors)
  --max-context N          Max context per slot (default: 262144)
  --host ADDR / --port N   Stage 2 HTTP/SSE/WebUI bind host & port (default: 0.0.0.0:8000)
EOF
            exit 0
            ;;
        *) echo "[serve-qwen4-pp] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$PP_STAGE" != "1" && "$PP_STAGE" != "2" ]]; then
    echo "[serve-qwen4-pp] ERROR: Specify --stage 1 (Node 1 Worker) or --stage 2 --peer <NODE1_IP> (Node 2 Head)." >&2
    exit 2
fi

export PICO_PLE_CACHE_MB="${PICO_PLE_CACHE_MB:-2048}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

COMMON_ARGS=(
    --model "$MODEL_DIR"
    --pp-stage "$PP_STAGE"
    --pp-port "$PP_PORT"
    --pp-split "$PP_SPLIT"
    --pp-chunk "$PP_CHUNK"
    --pp-depth "$PP_DEPTH"
    --pp-mixed-chunk "$PP_MIXED_CHUNK"
    --pp-wire-mode "$PP_WIRE_MODE"
    --dense-dtype "$DENSE_DTYPE"
    --kv-dtype "$KV_DTYPE"
    --max-slots "$MAX_SLOTS"
    --max-context "$MAX_CONTEXT"
)

if [[ -z "$SUBSPACE_PATH" ]]; then
    if [[ -f "$MODEL_DIR/abliteration_edit.safetensors" ]]; then
        SUBSPACE_PATH="$MODEL_DIR/abliteration_edit.safetensors"
    elif [[ -f "$ROOT_DIR/models/qwen4-abliteration_edit.safetensors" ]]; then
        SUBSPACE_PATH="$ROOT_DIR/models/qwen4-abliteration_edit.safetensors"
    fi
fi
if [[ -n "$SUBSPACE_PATH" && "$SUBSPACE_PATH" != "none" && "$SUBSPACE_PATH" != "off" ]]; then
    COMMON_ARGS+=(--subspace "$SUBSPACE_PATH")
fi
if [[ -n "$SUBSPACE_ALPHA" ]]; then
    COMMON_ARGS+=(--subspace-alpha "$SUBSPACE_ALPHA")
fi
if [[ -n "$PP_TOKEN" ]]; then
    COMMON_ARGS+=(--pp-token "$PP_TOKEN")
fi

if [[ "$PP_STAGE" == "1" ]]; then
    COMMON_ARGS+=(--pp-bind "$PP_BIND")
    if [[ -n "$PP_ALLOW_PEER" ]]; then
        COMMON_ARGS+=(--pp-allow-peer "$PP_ALLOW_PEER")
    fi
    exec "$ROOT_DIR/build/pico-qwen4" \
        "${COMMON_ARGS[@]}" \
        $EXTRA_ARGS
fi

# Stage 2 (Head + HTTP/SSE + Web UI)
if [[ -z "$PP_PEER" ]]; then
    echo "[serve-qwen4-pp] ERROR: Stage 2 requires --peer <NODE1_IP[:PORT]> (or PICO_PP_PEER)." >&2
    exit 2
fi

if [[ -z "$DFLASH2_DIR" ]]; then
    if [[ -d "$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent" ]]; then
        DFLASH2_DIR="$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent"
    elif [[ -d "$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2" ]]; then
        DFLASH2_DIR="$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2"
    fi
fi

if [[ -z "$DFLASH2_DIR" || ! -d "$DFLASH2_DIR" ]]; then
    echo "[serve-qwen4-pp] ERROR: Stage 2 requires DFlash2 drafter weights (--dflash2 DIR or PICO_DFLASH2_DIR)." >&2
    exit 2
fi

STAGE2_ARGS=(
    --dflash2 "$DFLASH2_DIR"
    --pp-peer "$PP_PEER"
    --serve-http
    --host "$HOST"
    --port "$PORT"
    --alias "$ALIAS"
    --web-dir "$WEB_DIR"
)
if [[ -n "$API_KEY" ]]; then
    STAGE2_ARGS+=(--api-key "$API_KEY")
fi
if [[ -n "$API_KEY_FILE" ]]; then
    STAGE2_ARGS+=(--api-key-file "$API_KEY_FILE")
fi
if [[ -n "$CORS_ORIGIN" ]]; then
    STAGE2_ARGS+=(--cors-origin "$CORS_ORIGIN")
fi
if [[ -n "$KV_RAM_CACHE_GB" && "$KV_RAM_CACHE_GB" != "0" && "$KV_RAM_CACHE_GB" != "0.0" ]]; then
    STAGE2_ARGS+=(--kv-ram-cache-gb "$KV_RAM_CACHE_GB")
fi

exec "$ROOT_DIR/build/pico-qwen4" \
    "${COMMON_ARGS[@]}" \
    "${STAGE2_ARGS[@]}" \
    $EXTRA_ARGS
