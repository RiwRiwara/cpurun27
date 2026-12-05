#!/usr/bin/env bash
# Speculative decoding in the server: the same temperature-0 requests with MTP speculation and
# without (CPURUN_SPEC=0); replies must be identical. Log: bench/mac/spec-server-latest.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p bench/mac
LOG="bench/mac/spec-server-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
MTP="${MTP:-$MODEL}"   # Bonsai 2.5: the head is in the model file
PORT=8095
export CPURUN_STATE=0   # no prompt states: both servers start cold
start() {
  env "$@" target/release/cpurun27 "$MODEL" -m serve -P $PORT -d "$MTP" >> bench/mac/spec-server.log 2>&1 &
  SRV=$!
  for i in $(seq 120); do curl -sf localhost:$PORT/v1/models >/dev/null && return; sleep 1; done
}
{
  echo "# cpurun27 speculative decoding in the server — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  cargo test --release 2>&1 | grep -E "test result|FAILED|panicked"
  : > bench/mac/spec-server.log
  for S in 1 0; do
    echo; echo "\$ server with CPURUN_SPEC=$S ($([ $S = 1 ] && echo 'MTP speculation' || echo 'plain'))"
    start CPURUN_SPEC=$S
    python3 -u eval/spec_server_test.py $PORT /tmp/spec_server_$S.json
    echo "  server RSS: $(( $(ps -o rss= -p $SRV) / 1024 )) MB"
    kill $SRV; wait $SRV 2>/dev/null; sleep 2
  done
  echo; python3 - <<'PY'
import json
a, b = json.load(open("/tmp/spec_server_1.json")), json.load(open("/tmp/spec_server_0.json"))
for k in a:
    same = a[k]["text"] == b[k]["text"]
    print(f"{k:24s} identical: {'yes' if same else 'NO '} | speedup {b[k]['seconds'] / a[k]['seconds']:.2f}x ({b[k]['seconds']} s -> {a[k]['seconds']} s)")
PY
  echo; echo "\$ server log"
  grep -E "MTP|request:" bench/mac/spec-server.log
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/spec-server-latest.log
echo "saved: $LOG"
