#!/usr/bin/env bash
set -euo pipefail

# Idempotent systemd installer for pico-thor on NVIDIA DRIVE Thor / Jetson Thor:
#   - --qwen4      (default): Single-Thor Qwen4-35B-A3B        (qwen4.service     -> serve-qwen4.sh,    4x262K default)
#   - --qwen4-pp1           : Dual-Thor PP=2 Node 1 (Worker)   (qwen4-pp1.service -> serve-qwen4-pp.sh, 8x262K L0..20+PLE, TCP :39655)
#   - --qwen4-pp2 --peer IP : Dual-Thor PP=2 Node 2 (Head+Web) (qwen4.service     -> serve-qwen4-pp.sh, 8x262K L21..39+ViT+DFlash2+HTTP :8000)
#   - --muse                : Single-Thor Muse-Glimmer-1.5-30B (muse.service      -> serve-muse.sh,     1x1M 100% BF16 KV)
#
# Automatically:
#   1) Caps volatile journald RAM to 64 MiB
#   2) Masks embedded-OS storage quota auto-cleaners (*partition*manager*.service) so model weights are never wiped
#   3) Stops conflicting GPU units on the same node so two unified-VRAM instances never collide
#   4) Configures vm.nr_hugepages (+ SO_ZEROCOPY / EEE-off network tuning for PP=2) via ExecStartPre and verifies readiness

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${PICO_ENGINE:-qwen4}"
PP_PEER_ARG="${PICO_PP_PEER:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine)     ENGINE="$2"; shift 2 ;;
        --qwen4)      ENGINE="qwen4"; shift ;;
        --qwen4-pp1)  ENGINE="qwen4-pp1"; shift ;;
        --qwen4-pp2)  ENGINE="qwen4-pp2"; shift ;;
        --peer|--pp-peer) PP_PEER_ARG="$2"; shift 2 ;;
        --muse)       ENGINE="muse"; shift ;;
        -h|--help)
            cat <<EOF
Usage:
  Single-Thor Qwen4:        $(basename "$0") --qwen4
  Dual-Thor PP=2 Node 1:    $(basename "$0") --qwen4-pp1
  Dual-Thor PP=2 Node 2:    $(basename "$0") --qwen4-pp2 --peer <NODE1_IP[:PORT]>
  Single-Thor Muse 1.5 1M:  $(basename "$0") --muse

Shared environment overrides:
  PICO_ENGINE               qwen4 (default) | qwen4-pp1 | qwen4-pp2 | muse
  PICO_HOST / PICO_PORT     HTTP bind host/port (default: 0.0.0.0 / 8000)
  PICO_HUGEPAGES            2 MiB HugePages (default: 21760 for Single-Thor Qwen4 4x262K;
                            24576 for Dual-Thor PP=2 8x262K; 24870 for Muse 1x1M BF16 KV)

Qwen4-35B-A3B overrides (Single-Thor & Dual-Thor PP=2):
  PICO_MODEL_DIR, PICO_DFLASH2_DIR, PICO_QWEN4_SUBSPACE (or PICO_SUBSPACE),
  PICO_QWEN4_SUBSPACE_ALPHA, PICO_MAX_SLOTS (default 4 single / 8 PP=2),
  PICO_MAX_CONTEXT (default 262144), PICO_KV_RAM_CACHE_GB, PICO_PLE_CACHE_MB

Dual-Thor PP=2 interconnect overrides (--qwen4-pp1 / --qwen4-pp2):
  PICO_PP_PEER              Node 1 IP[:PORT] (required on Node 2 --qwen4-pp2)
  PICO_PP_BIND / PICO_PP_PORT  Node 1 TCP bind/port (default: 0.0.0.0 / 39655)
  PICO_PP_ALLOW_PEER        Optional Node 1 allowed peer IPv4 whitelist
  PICO_PP_SPLIT             Pipeline split layer 20..23 (default: 21)
  PICO_PP_CHUNK / PICO_PP_DEPTH / PICO_PP_MIXED_CHUNK / PICO_PP_WIRE_MODE (default: 3072 / 8 / 1024 / gpu)

Muse-Glimmer-1.5-30B overrides (muse.service):
  PICO_MUSE_ROOT, PICO_MUSE_MODEL_DIR, PICO_MUSE_DFLASH2_DIR, PICO_MUSE_SUBSPACE,
  PICO_MUSE_SUBSPACE_ALPHA, PICO_EFFORT (default low), PICO_MAX_CONTEXT (default 1048576),
  PICO_MAX_SLOTS (default 1 for 1M context; requires MAX_SLOTS * MAX_CONTEXT <= 1048576)
EOF
            exit 0
            ;;
        *) echo "[install_service] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$ENGINE" in
    qwen4|qwen4-pp1|qwen4-pp2|muse) ;;
    *)
        echo "[install_service] ERROR: PICO_ENGINE must be 'qwen4', 'qwen4-pp1', 'qwen4-pp2', or 'muse' (got '$ENGINE')." >&2
        exit 2
        ;;
esac

if [[ "$ENGINE" == "qwen4-pp2" && -z "$PP_PEER_ARG" ]]; then
    echo "[install_service] ERROR: --qwen4-pp2 requires --peer <NODE1_IP[:PORT]> (or PICO_PP_PEER)." >&2
    exit 2
fi

RUN_USER="${PICO_USER:-$(id -un)}"
RUN_GROUP="${PICO_GROUP:-$(id -gn)}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8000}"
PP_PORT="${PICO_PP_PORT:-39655}"
IS_PP2=0

chmod +x "$ROOT_DIR/serve-qwen4.sh" "$ROOT_DIR/serve-qwen4-pp.sh" "$ROOT_DIR/serve-muse.sh" \
         "$ROOT_DIR/ensure_hugepages.sh" "$ROOT_DIR/scripts/tune_pp2_network.sh"

resolve_dflash2_dir() {
    if [[ -n "${PICO_DFLASH2_DIR:-}" ]]; then
        printf '%s' "$PICO_DFLASH2_DIR"
    elif [[ -d "$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent" ]]; then
        printf '%s' "$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent"
    elif [[ -d "$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2" ]]; then
        printf '%s' "$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2"
    else
        printf '%s' "$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent"
    fi
}

if [[ "$ENGINE" == "qwen4" ]]; then
    UNIT_NAME="qwen4.service"
    BIN_PATH="$ROOT_DIR/build/pico-qwen4"
    EXEC_SCRIPT="$ROOT_DIR/serve-qwen4.sh"
    UNIT_DESC="pico-thor Qwen4 (Single-Thor C++20 Qwen4-35B-A3B-NVFP4 + DFlash2-Agent + HTTP/Web UI on Thor sm_110a)"
    MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
    DFLASH2_DIR="$(resolve_dflash2_dir)"
    SUBSPACE_PATH="${PICO_QWEN4_SUBSPACE:-${PICO_SUBSPACE:-}}"
    DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
    KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
    MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
    MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
    ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
    WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
    HUGEPAGES="${PICO_HUGEPAGES:-21760}"
elif [[ "$ENGINE" == "qwen4-pp1" ]]; then
    IS_PP2=1
    UNIT_NAME="qwen4-pp1.service"
    BIN_PATH="$ROOT_DIR/build/pico-qwen4"
    EXEC_SCRIPT="$ROOT_DIR/serve-qwen4-pp.sh"
    UNIT_DESC="pico-thor Qwen4 PP=2 Stage 1 Worker (L0..20 + PLE + Zero-Copy Wire Codec on Thor sm_110a)"
    MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
    DFLASH2_DIR=""
    SUBSPACE_PATH="${PICO_QWEN4_SUBSPACE:-${PICO_SUBSPACE:-}}"
    DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
    KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
    MAX_SLOTS="${PICO_MAX_SLOTS:-8}"
    MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
    ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
    WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
    HUGEPAGES="${PICO_HUGEPAGES:-24576}"
elif [[ "$ENGINE" == "qwen4-pp2" ]]; then
    IS_PP2=1
    UNIT_NAME="qwen4.service"
    BIN_PATH="$ROOT_DIR/build/pico-qwen4"
    EXEC_SCRIPT="$ROOT_DIR/serve-qwen4-pp.sh"
    UNIT_DESC="pico-thor Qwen4 PP=2 Stage 2 Head (L21..39 + 27L ViT + DFlash2-Agent + Zero-Copy HTTP/Web UI on Thor sm_110a)"
    MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
    DFLASH2_DIR="$(resolve_dflash2_dir)"
    SUBSPACE_PATH="${PICO_QWEN4_SUBSPACE:-${PICO_SUBSPACE:-}}"
    DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
    KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
    MAX_SLOTS="${PICO_MAX_SLOTS:-8}"
    MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
    ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
    WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
    HUGEPAGES="${PICO_HUGEPAGES:-24576}"
else
    UNIT_NAME="muse.service"
    BIN_PATH="$ROOT_DIR/build/pico-muse"
    EXEC_SCRIPT="$ROOT_DIR/serve-muse.sh"
    UNIT_DESC="pico-thor Muse (Single-binary C++20 Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 + 1M BF16 KV on Thor sm_110a)"
    MUSE_ROOT="${PICO_MUSE_ROOT:-$ROOT_DIR/models/muse-glimmer-1.5}"
    MODEL_DIR="${PICO_MUSE_MODEL_DIR:-${PICO_MODEL_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4}}"
    DFLASH2_DIR="${PICO_MUSE_DFLASH2_DIR:-${PICO_DFLASH2_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4-assistant}}"
    SUBSPACE_PATH="${PICO_MUSE_SUBSPACE:-$MUSE_ROOT/abliteration_edit.safetensors}"
    EFFORT="${PICO_EFFORT:-low}"
    MAX_CONTEXT="${PICO_MAX_CONTEXT:-1048576}"
    if [[ -n "${PICO_MAX_SLOTS:-}" ]]; then
        MAX_SLOTS="$PICO_MAX_SLOTS"
    elif (( MAX_CONTEXT <= 262144 )); then
        MAX_SLOTS=4
    elif (( MAX_CONTEXT <= 524288 )); then
        MAX_SLOTS=2
    else
        MAX_SLOTS=1
    fi
    if (( MAX_SLOTS < 1 || MAX_CONTEXT < 1024 || MAX_SLOTS * MAX_CONTEXT > 1048576 )); then
        echo "[install_service] ERROR: --muse requires MAX_SLOTS * MAX_CONTEXT <= 1048576 (got ${MAX_SLOTS} * ${MAX_CONTEXT} = $((MAX_SLOTS * MAX_CONTEXT)))." >&2
        exit 2
    fi
    ALIAS="${PICO_ALIAS:-muse-glimmer-1.5-30b}"
    HUGEPAGES="${PICO_HUGEPAGES:-24870}"
fi

if [[ ! -x "$BIN_PATH" ]]; then
    echo "[install_service] ERROR: ${BIN_PATH} not found." >&2
    echo "[install_service] Run './scripts/setup_cuda13_thor.sh' (or '--with-toolkit && make -j\$(nproc)') first." >&2
    exit 1
fi

# Guard against embedded-OS partition-quota auto-cleaners before starting the service
if [[ "${PICO_SKIP_PARTITION_GUARD:-0}" != "1" ]] && command -v systemctl >/dev/null 2>&1; then
    while IFS= read -r _unit; do
        [[ -z "$_unit" ]] && continue
        echo "[install_service] Stopping & masking storage quota auto-cleaner '$_unit' to protect model weights..."
        sudo systemctl stop "$_unit" 2>/dev/null || true
        sudo systemctl mask "$_unit" 2>/dev/null || true
    done < <(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}')
fi

# Cleanly stop any conflicting GPU engine unit on this node so nvmap reclaims unified memory first
for _cand in qwen4.service qwen4-pp1.service muse.service; do
    [[ "$_cand" == "$UNIT_NAME" ]] && continue
    if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "$_cand" 2>/dev/null; then
        echo "[install_service] Stopping active ${_cand} and waiting for unified GPU memory release..."
        sudo systemctl disable --now "$_cand" 2>/dev/null || sudo systemctl stop "$_cand" || true
        sleep 2
    fi
done

sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/99-ram-cap.conf >/dev/null <<'EOF'
[Journal]
Storage=volatile
RuntimeMaxUse=64M
RuntimeKeepFree=2G
EOF
sudo systemctl restart systemd-journald

ENV_LINES=(
    "Environment=PICO_MODEL_DIR=${MODEL_DIR}"
    "Environment=PICO_MAX_CONTEXT=${MAX_CONTEXT}"
    "Environment=PICO_ALIAS=${ALIAS}"
    "Environment=PICO_HOST=${HOST}"
    "Environment=PICO_PORT=${PORT}"
    "Environment=PICO_HUGEPAGES=${HUGEPAGES}"
    "Environment=MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}"
    "Environment=MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-131072}"
    "Environment=MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_:-131072}"
    "Environment=OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}"
    "Environment=GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-0}"
)

if [[ "$ENGINE" == "qwen4" || "$ENGINE" == "qwen4-pp1" || "$ENGINE" == "qwen4-pp2" ]]; then
    ENV_LINES+=(
        "Environment=PICO_DENSE_DTYPE=${DENSE_DTYPE}"
        "Environment=PICO_KV_DTYPE=${KV_DTYPE}"
        "Environment=PICO_MAX_SLOTS=${MAX_SLOTS}"
        "Environment=PICO_WEB_DIR=${WEB_DIR}"
    )
    if [[ "$ENGINE" != "qwen4-pp1" && -n "$DFLASH2_DIR" && -d "$DFLASH2_DIR" ]]; then
        ENV_LINES+=("Environment=PICO_DFLASH2_DIR=${DFLASH2_DIR}")
    fi
    if [[ -n "$SUBSPACE_PATH" && ( -f "$SUBSPACE_PATH" || "$SUBSPACE_PATH" == "none" || "$SUBSPACE_PATH" == "off" ) ]]; then
        ENV_LINES+=("Environment=PICO_QWEN4_SUBSPACE=${SUBSPACE_PATH}")
    fi
    if [[ -n "${PICO_QWEN4_SUBSPACE_ALPHA:-${PICO_SUBSPACE_ALPHA:-}}" ]]; then
        ENV_LINES+=("Environment=PICO_QWEN4_SUBSPACE_ALPHA=${PICO_QWEN4_SUBSPACE_ALPHA:-${PICO_SUBSPACE_ALPHA}}")
    fi
    if [[ -n "${PICO_KV_RAM_CACHE_GB:-}" ]]; then
        ENV_LINES+=("Environment=PICO_KV_RAM_CACHE_GB=${PICO_KV_RAM_CACHE_GB}")
    fi
    if [[ "$IS_PP2" -eq 1 ]]; then
        PP_STAGE_NUM="1"
        [[ "$ENGINE" == "qwen4-pp2" ]] && PP_STAGE_NUM="2"
        ENV_LINES+=(
            "Environment=PICO_PP_STAGE=${PP_STAGE_NUM}"
            "Environment=PICO_PP_PORT=${PP_PORT}"
            "Environment=PICO_PP_SPLIT=${PICO_PP_SPLIT:-21}"
            "Environment=PICO_PP_CHUNK=${PICO_PP_CHUNK:-3072}"
            "Environment=PICO_PP_DEPTH=${PICO_PP_DEPTH:-8}"
            "Environment=PICO_PP_MIXED_CHUNK=${PICO_PP_MIXED_CHUNK:-1024}"
            "Environment=PICO_PP_WIRE_MODE=${PICO_PP_WIRE_MODE:-gpu}"
            "Environment=PICO_PLE_CACHE_MB=${PICO_PLE_CACHE_MB:-2048}"
        )
        if [[ "$ENGINE" == "qwen4-pp1" ]]; then
            ENV_LINES+=("Environment=PICO_PP_BIND=${PICO_PP_BIND:-0.0.0.0}")
            if [[ -n "${PICO_PP_ALLOW_PEER:-}" ]]; then
                ENV_LINES+=("Environment=PICO_PP_ALLOW_PEER=${PICO_PP_ALLOW_PEER}")
            fi
        else
            ENV_LINES+=("Environment=PICO_PP_PEER=${PP_PEER_ARG}")
        fi
    elif [[ -n "${PICO_PLE_CACHE_MB:-}" ]]; then
        ENV_LINES+=("Environment=PICO_PLE_CACHE_MB=${PICO_PLE_CACHE_MB}")
    fi
else
    ENV_LINES+=(
        "Environment=PICO_MUSE_MODEL_DIR=${MODEL_DIR}"
        "Environment=PICO_EFFORT=${EFFORT}"
        "Environment=PICO_MAX_SLOTS=${MAX_SLOTS}"
    )
    if [[ -n "$DFLASH2_DIR" && ( -d "$DFLASH2_DIR" || "$DFLASH2_DIR" == "none" || "$DFLASH2_DIR" == "off" ) ]]; then
        ENV_LINES+=("Environment=PICO_MUSE_DFLASH2_DIR=${DFLASH2_DIR}")
    fi
    if [[ -n "$SUBSPACE_PATH" && ( -f "$SUBSPACE_PATH" || "$SUBSPACE_PATH" == "none" || "$SUBSPACE_PATH" == "off" ) ]]; then
        ENV_LINES+=("Environment=PICO_MUSE_SUBSPACE=${SUBSPACE_PATH}")
    fi
    if [[ -n "${PICO_MUSE_SUBSPACE_ALPHA:-}" ]]; then
        ENV_LINES+=("Environment=PICO_MUSE_SUBSPACE_ALPHA=${PICO_MUSE_SUBSPACE_ALPHA}")
    fi
fi

if [[ -n "${PICO_API_KEY:-}" ]]; then
    ENV_LINES+=("Environment=PICO_API_KEY=${PICO_API_KEY}")
fi
if [[ -n "${PICO_API_KEY_FILE:-}" ]]; then
    ENV_LINES+=("Environment=PICO_API_KEY_FILE=${PICO_API_KEY_FILE}")
fi
if [[ -n "${PICO_CORS_ALLOW_ORIGIN:-}" ]]; then
    ENV_LINES+=("Environment=PICO_CORS_ALLOW_ORIGIN=${PICO_CORS_ALLOW_ORIGIN}")
fi
if [[ -n "${PICO_PP_TOKEN:-}" ]]; then
    ENV_LINES+=("Environment=PICO_PP_TOKEN=${PICO_PP_TOKEN}")
fi
if [[ -n "${PICO_EXTRA_PATH:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_PATH=${PICO_EXTRA_PATH}")
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_LD_LIBRARY_PATH=${PICO_EXTRA_LD_LIBRARY_PATH}")
fi
if [[ -n "${PICO_EXTRA_ARGS:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_ARGS=${PICO_EXTRA_ARGS}")
fi

{
    cat <<EOF
[Unit]
Description=${UNIT_DESC}
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${ROOT_DIR}
EOF
    printf '%s\n' "${ENV_LINES[@]}"
    if [[ "$IS_PP2" -eq 1 ]]; then
        echo "ExecStartPre=-+${ROOT_DIR}/scripts/tune_pp2_network.sh"
    fi
    cat <<EOF
ExecStartPre=+${ROOT_DIR}/ensure_hugepages.sh
ExecStart=${EXEC_SCRIPT}
Restart=always
RestartSec=2
TimeoutStopSec=15
LimitNOFILE=65535
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
} | sudo tee "/etc/systemd/system/${UNIT_NAME}" >/dev/null

sudo systemctl daemon-reload
sudo systemctl enable "${UNIT_NAME}"
sudo systemctl restart "${UNIT_NAME}"

if [[ "$ENGINE" == "qwen4-pp1" ]]; then
    echo "[install_service] ${UNIT_NAME} started; waiting for Stage 1 Worker TCP port :${PP_PORT} ..."
    for _ in $(seq 1 90); do
        if systemctl is-active --quiet "${UNIT_NAME}" && ss -tln 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${PP_PORT}\$"; then
            echo "[install_service] Stage 1 Worker READY and listening on TCP :${PP_PORT}."
            echo "[install_service] Next: on Node 2, run './install_service.sh --qwen4-pp2 --peer <THIS_NODE_IP>'"
            exit 0
        fi
        sleep 1
    done
    echo "[install_service] Timed out waiting for Stage 1 TCP port :${PP_PORT}!" >&2
    sudo journalctl -u "${UNIT_NAME}" -n 50 --no-pager >&2
    exit 1
fi

echo "[install_service] ${UNIT_NAME} started; waiting for http://127.0.0.1:${PORT}/health ..."
_probe_health() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c "import urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); print(op.open('http://127.0.0.1:${PORT}/health', timeout=2).read().decode())" 2>/dev/null
    else
        exec 3<>/dev/tcp/127.0.0.1/"${PORT}" 2>/dev/null || return 1
        printf 'GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n' >&3
        cat <&3
        exec 3<&-
    fi
}

for _ in $(seq 1 90); do
    if out=$(_probe_health); then
        echo "$out"
        exit 0
    fi
    sleep 1
done

echo "[install_service] Timed out waiting for /health!" >&2
sudo journalctl -u "${UNIT_NAME}" -n 50 --no-pager >&2
exit 1
