#!/usr/bin/env bash
set -euo pipefail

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

# Optional custom CUDA / toolchain paths (override above if explicitly set)
if [[ -n "${PICO_EXTRA_PATH:-}" ]]; then
    export PATH="${PICO_EXTRA_PATH}:$PATH"
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${PICO_EXTRA_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
fi

MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${PICO_DFLASH2_DIR:-}"
if [[ -n "${PICO_QWEN4_SUBSPACE:-}" ]]; then
    SUBSPACE_PATH="$PICO_QWEN4_SUBSPACE"
elif [[ -n "${PICO_SUBSPACE:-}" ]]; then
    SUBSPACE_PATH="$PICO_SUBSPACE"
elif [[ -f "$MODEL_DIR/abliteration_edit.safetensors" ]]; then
    SUBSPACE_PATH="$MODEL_DIR/abliteration_edit.safetensors"
elif [[ -f "$ROOT_DIR/models/qwen4-abliteration_edit.safetensors" ]]; then
    SUBSPACE_PATH="$ROOT_DIR/models/qwen4-abliteration_edit.safetensors"
else
    SUBSPACE_PATH=""
fi
SUBSPACE_ALPHA="${PICO_QWEN4_SUBSPACE_ALPHA:-${PICO_SUBSPACE_ALPHA:-}}"
DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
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

OPT_ARGS=()
if [[ -n "$DFLASH2_DIR" && "$DFLASH2_DIR" != "none" && "$DFLASH2_DIR" != "off" ]]; then
    OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
fi
if [[ -n "$SUBSPACE_PATH" && "$SUBSPACE_PATH" != "none" && "$SUBSPACE_PATH" != "off" ]]; then
    OPT_ARGS+=(--subspace "$SUBSPACE_PATH")
fi
if [[ -n "$SUBSPACE_ALPHA" ]]; then
    OPT_ARGS+=(--subspace-alpha "$SUBSPACE_ALPHA")
fi
if [[ -n "$API_KEY" ]]; then
    OPT_ARGS+=(--api-key "$API_KEY")
fi
if [[ -n "$API_KEY_FILE" ]]; then
    OPT_ARGS+=(--api-key-file "$API_KEY_FILE")
fi
if [[ -n "$CORS_ORIGIN" ]]; then
    OPT_ARGS+=(--cors-origin "$CORS_ORIGIN")
fi
if [[ -n "$KV_RAM_CACHE_GB" && "$KV_RAM_CACHE_GB" != "0" && "$KV_RAM_CACHE_GB" != "0.0" ]]; then
    OPT_ARGS+=(--kv-ram-cache-gb "$KV_RAM_CACHE_GB")
fi

# Bound glibc malloc arenas/thresholds & prevent OpenMP spin/pool bloat on multi-core Thor
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

# Single native C++20 binary: CUDA engine + HTTP/SSE API server + built-in Web UI (zero Python)
exec "$ROOT_DIR/build/pico-qwen4" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --dense-dtype "$DENSE_DTYPE" \
    --kv-dtype "$KV_DTYPE" \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --web-dir "$WEB_DIR" \
    $EXTRA_ARGS
