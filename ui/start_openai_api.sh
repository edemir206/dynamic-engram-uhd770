#!/usr/bin/env bash
set -euo pipefail

export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CLI_BIN="${DYNAMIC_ENGRAM_CLI:-${ROOT_DIR}/build/dynamic_engram_cli}"
SERVER_PY="${ROOT_DIR}/tools/openai_server.py"

MODEL_DIR="${MODEL_DIR:-${HOME:-/root}/modele/Qwen4-35B-A3B}"
MODEL_GGUF="${MODEL_GGUF:-${MODEL_DIR}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM_FILE="${ENGRAM_FILE:-${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file}"
CACHE_FILE="${CACHE_FILE:-${MODEL_GGUF}.tiered_v2.n100cache}"

API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
API_KEY="${API_KEY-local-dev-key}"
API_MODEL_ID="${API_MODEL_ID:-qwen4-35b-a3b}"
API_MAX_SEQ="${API_MAX_SEQ:-131072}"
API_CORS_ORIGIN="${API_CORS_ORIGIN:-*}"
API_DEFAULT_MAX_TOKENS="${API_DEFAULT_MAX_TOKENS:-16384}"
API_DEFAULT_TEMPERATURE="${API_DEFAULT_TEMPERATURE:-0.25}"
API_THINK_TEMPERATURE="${API_THINK_TEMPERATURE:-0.45}"
API_THINK_BUDGET="${API_THINK_BUDGET:-512}"
API_SYSTEM_PROMPT="${API_SYSTEM_PROMPT:-You are a helpful, concise assistant. Reply directly in the same language as the user. Output only the final answer; never write internal reasoning, planning, or meta-commentary.}"
THREADS="${THREADS:-4}"

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "Error: ${CLI_BIN} not found. Run ./ui/setup_and_build.sh first." >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required for the OpenAI HTTP adapter." >&2
  exit 1
fi
for req in "${MODEL_GGUF}" "${ENGRAM_FILE}" "${CACHE_FILE}"; do
  if [[ ! -f "${req}" ]]; then
    echo "Error: missing required file: ${req}" >&2
    echo "Set MODEL_DIR=/path/to/Qwen4-35B-A3B or override MODEL_GGUF / ENGRAM_FILE / CACHE_FILE." >&2
    exit 1
  fi
done

exec python3 "${SERVER_PY}" \
  --cli "${CLI_BIN}" \
  --model "${MODEL_GGUF}" \
  --engram "${ENGRAM_FILE}" \
  --cache "${CACHE_FILE}" \
  --host "${API_HOST}" \
  --port "${API_PORT}" \
  --model-id "${API_MODEL_ID}" \
  --api-key "${API_KEY}" \
  --cors-origin "${API_CORS_ORIGIN}" \
  --threads "${THREADS}" \
  --max-seq "${API_MAX_SEQ}" \
  --default-max-tokens "${API_DEFAULT_MAX_TOKENS}" \
  --think-budget "${API_THINK_BUDGET}" \
  --default-temperature "${API_DEFAULT_TEMPERATURE}" \
  --think-temperature "${API_THINK_TEMPERATURE}" \
  --system-prompt "${API_SYSTEM_PROMPT}" \
  "$@"
