#!/usr/bin/env bash
# Pre-start boot guard for qwen4.service (runs as root via ExecStartPre=+)
#   1) Ensures Thor GPU HugePages carveout stays at PICO_HUGEPAGES x 2 MiB (default 21760 = 42.50 GiB)
#   2) Keeps volatile /run/log/journal bounded on embedded rootfs
#   3) Masks embedded-OS storage quota auto-cleaner units (*partition*manager*.service) that can
#      automatically purge non-whitelisted directories (such as model weights) above 50% disk usage
set -euo pipefail

TARGET="${PICO_HUGEPAGES:-21760}"
MIN_HOST_RAM_GIB="${PICO_MIN_HOST_RAM_GIB:-12}"
HP_FILE="/proc/sys/vm/nr_hugepages"

# Guardrail: ensure at least 12 GiB of normal host RAM remains unallocated to HugePages
# so OS, page cache, glibc heap, and network buffers never starve into swap thrashing.
if [[ -r /proc/meminfo ]]; then
    MEM_TOTAL_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || true)"
    HP_SIZE_KB="$(awk '/^Hugepagesize:/ {print $2; exit}' /proc/meminfo 2>/dev/null || true)"
    HP_SIZE_KB="${HP_SIZE_KB:-2048}"
    if [[ -n "$MEM_TOTAL_KB" && "$MEM_TOTAL_KB" =~ ^[0-9]+$ && "$HP_SIZE_KB" =~ ^[0-9]+$ && "$HP_SIZE_KB" -gt 0 ]]; then
        MIN_HOST_KB=$(( MIN_HOST_RAM_GIB * 1024 * 1024 ))
        if (( MEM_TOTAL_KB <= MIN_HOST_KB )); then
            MAX_SAFE_HP=0
        else
            MAX_SAFE_HP=$(( (MEM_TOTAL_KB - MIN_HOST_KB) / HP_SIZE_KB ))
        fi
        if (( TARGET > MAX_SAFE_HP )); then
            echo "[pico-qwen4-guard] WARNING: requested PICO_HUGEPAGES=$TARGET would leave < ${MIN_HOST_RAM_GIB}GiB normal RAM (MemTotal=${MEM_TOTAL_KB}KiB, Hugepagesize=${HP_SIZE_KB}KiB); clamping to $MAX_SAFE_HP" >&2
            TARGET="$MAX_SAFE_HP"
        fi
    fi
fi

if [[ -r "$HP_FILE" ]]; then
    CUR="$(cat "$HP_FILE")"
    if [[ "$CUR" -ne "$TARGET" ]]; then
        echo "[pico-qwen4-guard] vm.nr_hugepages=$CUR != $TARGET, adjusting..."
        echo "$TARGET" > "$HP_FILE"
        CUR="$(cat "$HP_FILE")"
        if [[ "$CUR" -lt "$TARGET" ]]; then
            sync
            echo 3 > /proc/sys/vm/drop_caches
            echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
            echo "$TARGET" > "$HP_FILE"
            CUR="$(cat "$HP_FILE")"
        fi
        echo "[pico-qwen4-guard] vm.nr_hugepages now $CUR (target $TARGET)"
    fi
fi

# Keep volatile /run/log/journal bounded on embedded rootfs
if [[ -d /run/log/journal ]]; then
    read -r JKB _ < <(du -sk /run/log/journal 2>/dev/null || echo "0")
    if [[ -n "${JKB:-}" && "$JKB" -gt 81920 ]]; then
        echo "[pico-qwen4-guard] /run/log/journal=${JKB}KiB > 80MiB, vacuuming to 64M"
        journalctl --vacuum-size=64M >/dev/null 2>&1 || true
    fi
fi

# Guard against embedded-OS partition-quota auto-cleaner daemons that delete unrecognised
# directories on data partitions once usage crosses ~50%. Set PICO_SKIP_PARTITION_GUARD=1 to skip.
if [[ "${PICO_SKIP_PARTITION_GUARD:-0}" != "1" ]] && command -v systemctl >/dev/null 2>&1; then
    while IFS= read -r _unit; do
        [[ -z "$_unit" ]] && continue
        _state="$(systemctl is-enabled "$_unit" 2>/dev/null || true)"
        _active="$(systemctl is-active "$_unit" 2>/dev/null || true)"
        if [[ "$_state" != "masked" || "$_active" == "active" || "$_active" == "activating" ]]; then
            echo "[pico-qwen4-guard] Stopping & masking storage quota auto-cleaner '$_unit' to protect model weights"
            systemctl stop "$_unit" 2>/dev/null || true
            systemctl mask "$_unit" 2>/dev/null || true
        fi
    done < <(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}')
fi
