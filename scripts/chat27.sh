#!/usr/bin/env bash
# Serve the 27B ternary model (Bonsai, GGUF) with cpurun27 and open the chat page.
#   bash scripts/chat27.sh            -> chat:  http://127.0.0.1:8080/
#                                        API:   http://127.0.0.1:8080/v1  (any OpenAI client, any api key)
# Env: PORT (8080), HOST (127.0.0.1; 0.0.0.0 to reach it from other devices on your network),
#      CTX (32768), OPEN=0 to not open the browser, MTP=0 without the MTP head (speculative
#      decoding for temperature-0 requests; ~0.6 GB more RAM).
#      MODEL=models/bonsai-2.5-27b-mtp.gguf for Bonsai 2.5 (MTP head built in).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
[ -e "$MODEL" ] || { echo "no $MODEL: run bash scripts/get_bonsai.sh first"; exit 1; }
cargo build --release -q
if [ "${OPEN:-1}" = 1 ]; then
  ( for i in $(seq 120); do curl -sf "localhost:$PORT/v1/models" >/dev/null && { open "http://127.0.0.1:$PORT/"; break; }; sleep 1; done ) &
fi
MTP_ARGS=()
MTP_FILE="${MODEL%.gguf}.mtp.gguf"
# a model file with the head built in (e.g. Bonsai 2.5 "...-mtp.gguf") is its own MTP file
case "$MODEL" in *-mtp.gguf) MTP_FILE="$MODEL" ;; esac
if [ "${MTP:-1}" = 1 ] && [ -e "$MTP_FILE" ]; then MTP_ARGS=(-d "$MTP_FILE"); fi
exec target/release/cpurun27 "$MODEL" -m serve -H "$HOST" -P "$PORT" -c "${CTX:-32768}" "${MTP_ARGS[@]}"
