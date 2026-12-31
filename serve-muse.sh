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

MUSE_ROOT="${PICO_MUSE_ROOT:-$ROOT_DIR/models/muse-glimmer-1.5}"
MODEL_DIR="${PICO_MUSE_MODEL_DIR:-${PICO_MODEL_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4}}"
if [[ -n "${PICO_MUSE_DFLASH2_DIR:-}" ]]; then
    DFLASH2_DIR="$PICO_MUSE_DFLASH2_DIR"
elif [[ -n "${PICO_DFLASH2_DIR:-}" ]]; then
    DFLASH2_DIR="$PICO_DFLASH2_DIR"
elif [[ -d "$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4-assistant" ]]; then
    DFLASH2_DIR="$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4-assistant"
else
    DFLASH2_DIR=""
fi

if [[ -n "${PICO_MUSE_SUBSPACE:-}" ]]; then
    SUBSPACE_PATH="$PICO_MUSE_SUBSPACE"
elif [[ -f "$MODEL_DIR/abliteration_edit.safetensors" ]]; then
    SUBSPACE_PATH="$MODEL_DIR/abliteration_edit.safetensors"
elif [[ -f "$MUSE_ROOT/abliteration_edit.safetensors" ]]; then
    SUBSPACE_PATH="$MUSE_ROOT/abliteration_edit.safetensors"
else
    SUBSPACE_PATH=""
fi

SUBSPACE_ALPHA="${PICO_MUSE_SUBSPACE_ALPHA:-}"
EFFORT="${PICO_EFFORT:-low}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
ALIAS="${PICO_ALIAS:-muse-glimmer-1.5-30b}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8000}"
WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
API_KEY="${PICO_API_KEY:-}"
API_KEY_FILE="${PICO_API_KEY_FILE:-}"
CORS_ORIGIN="${PICO_CORS_ALLOW_ORIGIN:-}"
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

# Bound glibc malloc arenas/thresholds & prevent OpenMP spin/pool bloat on multi-core Thor
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

# Single native C++20 binary: Muse-Glimmer-1.5-30B-NVFP4 / Coder393 + DFlash-2 + 50L Vision + Pairwise-DDTree/SAM + 4x262K / 1M BF16 KV + HTTP/SSE API + Web UI (zero Python)
exec "$ROOT_DIR/build/pico-muse" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --effort "$EFFORT" \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --web-dir "$WEB_DIR" \
    $EXTRA_ARGS
