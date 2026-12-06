#!/usr/bin/env bash
# Prompt states on disk (agent sessions): new conversation with the same long system prompt,
# follow-up after another conversation, and reuse after a server restart. Log: bench/mac/state-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/state-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
PORT=8094
export CPURUN_STATE_DIR=/tmp/cpurun27-state-test CPURUN_STATE_MIN=512
rm -rf "$CPURUN_STATE_DIR"
start() {
  target/release/cpurun27 "$MODEL" -m serve -P $PORT >> bench/mac/state-server.log 2>&1 &
  SRV=$!
  for i in $(seq 120); do curl -sf localhost:$PORT/v1/models >/dev/null && return; sleep 1; done
}
{
  echo "# cpurun27 prompt states — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  cargo test --release 2>&1 | grep -E "test result|FAILED|panicked"
  : > bench/mac/state-server.log
  start
  python3 -u eval/state_test.py $PORT 1
  kill $SRV; wait $SRV 2>/dev/null
  echo; echo "(server restarted)"
  start
  python3 -u eval/state_test.py $PORT 2
  kill $SRV; wait $SRV 2>/dev/null
  echo; echo "\$ server log"
  grep -E "prompt state|request:" bench/mac/state-server.log
  echo; ls -la "$CPURUN_STATE_DIR" | tail -8
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/state-latest.log
echo "saved: $LOG"
