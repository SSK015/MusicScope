#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
unit="musicscope-build-$(date +%s)-$$"
jobs="${BUILD_JOBS:-2}"
exec systemd-run --user --unit "$unit" --wait --pipe --collect --working-directory="$PWD" -p CPUQuota="${CPU_QUOTA:-200%}" -p MemoryMax="${MEMORY_MAX:-2G}" -p MemorySwapMax=0 -p TasksMax=128 env MAX_JOBS="$jobs" OMP_NUM_THREADS="$jobs" OPENBLAS_NUM_THREADS="$jobs" GOMAXPROCS="$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" UV_CONCURRENT_BUILDS="$jobs" PYTHONUNBUFFERED=1 python3 "$root/scripts/verify_limits.py" "$@"
