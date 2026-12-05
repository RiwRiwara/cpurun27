#!/usr/bin/env bash
# Decode speed at long context (~12k-token prompt): split decode attention (CPURUN_ATTN_DEC=1, default)
# vs the old per-head path (0). The prompt is prefilled once; later servers load its state from disk,
# so every run decodes from the same 12k context. Log: bench/mac/long-decode-latest.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p bench/mac
LOG="bench/mac/long-decode-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
PORT=8096
export CPURUN_STATE_DIR="${CPURUN_STATE_DIR:-/tmp/cpurun27-long-decode-state}"
SEC='The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles.'
LONG=$( { for i in $(seq 1 400); do printf 'Section %d. %s ' $i "$SEC"; done
          printf 'Write a long, detailed story about this library and its bicycle workshop.'; } )
export LONG
start() {
  env "$@" target/release/cpurun27 "$MODEL" -m serve -P $PORT >> bench/mac/long-decode-server.log 2>&1 &
  SRV=$!
  for i in $(seq 180); do curl -sf localhost:$PORT/v1/models >/dev/null && return; sleep 1; done
}
ask() {
  python3 - "$PORT" <<'PY'
import json, os, sys, time, urllib.request
body = {"messages": [{"role": "user", "content": os.environ["LONG"]}], "temperature": 0, "max_tokens": 160}
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
t = time.time()
r = json.load(urllib.request.urlopen(req, timeout=3600))
print(f"  {r['usage']['prompt_tokens']} prompt tok, {r['usage']['completion_tokens']} generated, {time.time() - t:.1f} s: {r['choices'][0]['message']['content'][:60]!r}")
PY
}
{
  echo "# cpurun27 decode at long context — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  : > bench/mac/long-decode-server.log
  for A in 1 0 1 0; do
    echo; echo "\$ server with CPURUN_ATTN_DEC=$A"
    start CPURUN_ATTN_DEC=$A
    ask
    kill $SRV; wait $SRV 2>/dev/null; sleep 2
  done
  echo; echo "\$ server log"
  grep -E "request:|RAM" bench/mac/long-decode-server.log
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/long-decode-latest.log
echo "saved: $LOG"
