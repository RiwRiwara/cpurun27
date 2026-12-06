#!/usr/bin/env bash
# Several requests at once (CPURUN_PARALLEL): identical greedy answers, total speed, and an agent's
# side request during a long one.   MODEL=models/... N=4 TOKENS=300 bash bench/mac_parallel.sh
# (a streamed answer may end with whitespace the non-streamed one trims: reported as a difference)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
PORT="${PORT:-8190}"
cargo build --release -q
CPURUN_STATE=0 target/release/cpurun27 "$MODEL" -m serve -P "$PORT" > /tmp/cpurun-parallel.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for i in $(seq 180); do curl -sf "localhost:$PORT/v1/models" >/dev/null && break; sleep 1; done
python3 bench/agent_side.py "$PORT"
python3 bench/parallel.py "$PORT" "${TOKENS:-300}" "${N:-4}"
