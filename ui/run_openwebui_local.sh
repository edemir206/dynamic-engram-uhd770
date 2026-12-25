#!/usr/bin/env bash
# Fallback runner for hosts where Docker cannot create mount namespaces
# (for example, an unprivileged LXC/Proxmox container).
# It runs the exact official Open WebUI image rootfs via overlayfs + chroot.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ROOTFS="${OPENWEBUI_ROOTFS:-/models/openwebui-rootfs}"
UPPER="${OPENWEBUI_UPPER:-/models/openwebui-upper}"
WORK="${OPENWEBUI_WORK:-/models/openwebui-work}"
DATA="${OPENWEBUI_DATA:-/models/openwebui-data}"
LOWER_FILE="${OPENWEBUI_LOWERDIR_FILE:-/models/openwebui-lowerdirs.txt}"
PORT="${OPENWEBUI_PORT:-3000}"
HOST="${HOST:-0.0.0.0}"
API_KEY="${API_KEY:-local-dev-key}"
API_BASE="${OPENAI_API_BASE_URL:-http://127.0.0.1:8000/v1}"

if [[ ! -s "${LOWER_FILE}" ]]; then
  echo "Error: missing Open WebUI layer list: ${LOWER_FILE}" >&2
  exit 1
fi
LOWER="$(cat "${LOWER_FILE}")"
if [[ ! -d "${LOWER%%:*}" ]]; then
  echo "Error: Open WebUI container image layers are missing under /models/docker." >&2
  exit 1
fi

mkdir -p "${ROOTFS}" "${UPPER}" "${WORK}" "${DATA}"
mount -t overlay overlay \
  -o "lowerdir=${LOWER},upperdir=${UPPER},workdir=${WORK}" \
  "${ROOTFS}"

# Provide the runtime mounts the application expects inside the chroot.
for d in proc sys dev; do
  mkdir -p "${ROOTFS}/${d}"
  mount --rbind "/${d}" "${ROOTFS}/${d}"
done
mkdir -p "${ROOTFS}/etc"
touch "${ROOTFS}/etc/resolv.conf" "${ROOTFS}/etc/hosts"
mount --bind /etc/resolv.conf "${ROOTFS}/etc/resolv.conf"
mount --bind /etc/hosts "${ROOTFS}/etc/hosts"
mkdir -p "${ROOTFS}/app/backend/data"
mount --bind "${DATA}" "${ROOTFS}/app/backend/data"

WEBUI_URL_VALUE="${WEBUI_URL:-http://localhost:${PORT}}"
WEBUI_TRUSTED_ORIGINS_VALUE="${WEBUI_TRUSTED_ORIGINS:-${WEBUI_URL_VALUE};http://127.0.0.1:${PORT};http://localhost:${PORT}}"
SECRET="${WEBUI_SECRET_KEY:-local-openwebui-secret-change-me}"

# Upstream Open WebUI checks same-origin against a single webui.url.  Allow an
# explicit semicolon-separated list so LAN and VPN addresses can both log in.
# The patch lands in the persistent upper overlay.
if [[ -f "${ROOTFS}/app/backend/open_webui/utils/sessions.py" ]]; then
  python3 "${SCRIPT_DIR}/patch_openwebui_origins.py" \
    "${ROOTFS}/app/backend/open_webui/utils/sessions.py"
fi

exec /usr/sbin/chroot "${ROOTFS}" /usr/bin/env -i \
  PATH=/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  HOME=/root \
  LANG=C.UTF-8 \
  PYTHONUNBUFFERED=1 \
  ENV=prod \
  DOCKER=true \
  HOST="${HOST}" \
  PORT="${PORT}" \
  DATA_DIR=/app/backend/data \
  OPENAI_API_BASE_URL="${API_BASE}" \
  OPENAI_API_KEY="${API_KEY}" \
  ENABLE_OLLAMA_API=false \
  ENABLE_OPENAI_API=true \
  WEBUI_URL="${WEBUI_URL_VALUE}" \
  WEBUI_TRUSTED_ORIGINS="${WEBUI_TRUSTED_ORIGINS_VALUE}" \
  WEBUI_SECRET_KEY="${SECRET}" \
  SCARF_NO_ANALYTICS=true \
  DO_NOT_TRACK=true \
  ANONYMIZED_TELEMETRY=false \
  AIOHTTP_CLIENT_TIMEOUT="${AIOHTTP_CLIENT_TIMEOUT:-3600}" \
  ENABLE_TITLE_GENERATION=false \
  ENABLE_TAGS_GENERATION=false \
  ENABLE_FOLLOW_UP_GENERATION=false \
  ENABLE_AUTOCOMPLETE_GENERATION=false \
  ENABLE_RETRIEVAL_QUERY_GENERATION=false \
  EMBEDDING_ENGINE="${EMBEDDING_ENGINE:-openai}" \
  RAG_EMBEDDING_ENGINE="${RAG_EMBEDDING_ENGINE:-openai}" \
  RAG_EMBEDDING_MODEL="${RAG_EMBEDDING_MODEL:-text-embedding-3-small}" \
  RAG_EMBEDDING_MODEL_AUTO_UPDATE=false \
  BYPASS_EMBEDDING_AND_RETRIEVAL=true \
  /bin/bash /app/backend/start.sh
