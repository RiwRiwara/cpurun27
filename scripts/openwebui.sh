#!/usr/bin/env bash
# Optional: Open WebUI in front of cpurun27 (run scripts/chat27.sh first). Needs `uv`
# (brew install uv). Opens http://127.0.0.1:3000. Background tasks (titles, tags, follow-ups,
# autocomplete) are turned off: the server runs one request at a time, and each of those would make
# you wait for an extra generation after every answer.
set -euo pipefail
command -v uvx >/dev/null || { echo "needs uv: brew install uv"; exit 1; }
export OPENAI_API_BASE_URL="http://127.0.0.1:${PORT:-8080}/v1" OPENAI_API_KEY=none
export ENABLE_OLLAMA_API=false WEBUI_AUTH=false DATA_DIR="$HOME/.cpurun27-openwebui"
export ENABLE_TITLE_GENERATION=false ENABLE_TAGS_GENERATION=false ENABLE_FOLLOW_UP_GENERATION=false
export ENABLE_AUTOCOMPLETE_GENERATION=false ENABLE_SEARCH_QUERY_GENERATION=false ENABLE_RETRIEVAL_QUERY_GENERATION=false
exec uvx --python 3.11 open-webui@latest serve --host 127.0.0.1 --port 3000
