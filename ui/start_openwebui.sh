#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/openwebui-compose.yml"
export API_KEY="${API_KEY:-local-dev-key}"
export OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-http://host.docker.internal:8000/v1}"
export OPENWEBUI_PORT="${OPENWEBUI_PORT:-3000}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker not found. Install Docker, then run: $0" >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose plugin not found (expected 'docker compose')." >&2
  exit 1
fi

echo "Starting Open WebUI with OpenAI endpoint: ${OPENAI_API_BASE_URL}"
echo "Open WebUI URL: http://<SERVER_IP>:${OPENWEBUI_PORT} (or http://localhost:${OPENWEBUI_PORT})"
docker compose -f "${COMPOSE_FILE}" up -d "$@"
echo "First visit creates the admin account; select model 'qwen4-35b-a3b'."
