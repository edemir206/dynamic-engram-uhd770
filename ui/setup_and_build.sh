#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== dynamic-engram-uhd770: Environment Check & Build ==="

# 1. Check required x86_64 CPU instruction sets
if [[ -r /proc/cpuinfo ]]; then
  CPU_FLAGS="$(grep -m1 '^flags' /proc/cpuinfo || true)"
  MISSING_FLAGS=()
  for flag in avx2 fma f16c avx_vnni; do
    if ! grep -qw "${flag}" <<< "${CPU_FLAGS}"; then
      MISSING_FLAGS+=("${flag}")
    fi
  done
  if [[ ${#MISSING_FLAGS[@]} -gt 0 ]]; then
    echo "WARNING: Your CPU is missing required flag(s): ${MISSING_FLAGS[*]}" >&2
    echo "This engine requires AVX2 + FMA3 + F16C + AVX-VNNI (e.g. Intel N95/N97/N100/N150/N200/N305, Intel 12th gen+, or AMD Zen 5+)." >&2
    echo "Continuing the build may fail or crash with SIGILL at runtime." >&2
    echo
  else
    echo "[OK] CPU supports AVX2, FMA3, F16C, and AVX-VNNI."
  fi
fi

# 2. Check RAM
if [[ -r /proc/meminfo ]]; then
  TOTAL_MIB="$(awk '/^MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)"
  echo "[INFO] Detected RAM: ${TOTAL_MIB} MiB (16 GB recommended)."
  if [[ ${TOTAL_MIB} -lt 12000 ]]; then
    echo "WARNING: Less than 12 GB RAM detected. Lower --hot-experts (e.g. 64) when running." >&2
  fi
fi

# 3. Check compiler & CMake
if ! command -v cmake >/dev/null 2>&1 || (! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1); then
  echo "ERROR: Missing CMake or C++20 compiler (g++ / clang++)." >&2
  echo "Install them first:" >&2
  echo "  Ubuntu / Debian / Linux Mint: sudo apt update && sudo apt install -y build-essential cmake" >&2
  echo "  Fedora:                       sudo dnf install -y gcc-c++ cmake" >&2
  echo "  Arch Linux:                   sudo pacman -S --needed base-devel cmake" >&2
  exit 1
fi
echo "[OK] Found cmake and C++ compiler."

# 4. Configure, compile, and run smoke tests
JOBS="$(nproc 2>/dev/null || echo 4)"
echo
echo "Building with ${JOBS} job(s)..."
cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build"
cmake --build "${ROOT_DIR}/build" -j"${JOBS}"

echo
echo "Running smoke tests (ctest)..."
ctest --test-dir "${ROOT_DIR}/build" --output-on-failure

echo
echo "=== Build & tests PASSED! ==="
echo "Next steps:"
echo "  1. Download unsloth/Qwen4-35B-A3B model files (see README.md)."
echo "  2. Build the one-time tiered v2 cache:  export MODEL_DIR=/path/to/Qwen4-35B-A3B && ./ui/build_cache.sh"
echo "  3. Start interactive chat:              ./ui/start_engram_cli.sh"
