#!/usr/bin/env bash
# Same benchmark + eval (eval/compare.py) against three servers on the same Bonsai 27B GGUF:
#   cpurun27 (CPU), llama.cpp GPU (Metal), llama.cpp CPU only. Results: bench/compare/*.json + summary.md
# ONLY=mlx adds PrismML's MLX pack of the same model on the GPU (bash bench/mlx/setup.sh first).
# QUICK=1: fewer questions (~10 min per backend instead of ~25). ONLY="cpurun gpu" to run a subset,
# TASKS=mmlu to redo some tasks (other results in bench/compare/*.json are kept).
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
LLAMA="${LLAMA:-third_party/llama.cpp}"   # PrismML fork: bash scripts/get_llama_prism.sh
OUT=bench/compare
mkdir -p "$OUT"
T=$(sysctl -n hw.ncpu)
if [ "${QUICK:-0}" = 1 ]; then N="--n-gsm8k 15 --n-mmlu 30 --n-thai 25"; else N="--n-gsm8k 30 --n-mmlu 60 --n-thai 50"; fi
cargo build --release -q 2>&1 | tail -3
start() { # name port cmd...
  local name=$1 port=$2; shift 2
  "$@" > "$OUT/$name.server.log" 2>&1 &
  PID=$!
  for i in $(seq 300); do curl -sf "localhost:$port/v1/models" >/dev/null && return 0; sleep 1; done
  echo "$name did not start (see $OUT/$name.server.log)"; return 1
}
run() { # name port tasks extra...
  local name=$1 port=$2 tasks=$3; shift 3
  python3 -u eval/compare.py --url "http://127.0.0.1:$port/v1" --name "$name" --out "$OUT/$name.json" --pid $PID --tasks "$tasks" "$@" 2>&1 | tee "$OUT/$name.log"
  kill $PID; wait $PID 2>/dev/null; sleep 3
}
for b in ${ONLY:-cpurun gpu cpu}; do
  case $b in
    cpurun) start cpurun27-cpu 8091 target/release/cpurun27 "$MODEL" -m serve -P 8091 -c 16384 &&
         run cpurun27-cpu 8091 ${TASKS:-speed,gsm8k,mmlu,thai,tools} $N ;;
    gpu) start llama.cpp-gpu 8092 "$LLAMA/build/bin/llama-server" -m "$MODEL" -ngl 99 -c 16384 -np 1 --cache-ram 0 --jinja --port 8092 -t $T &&
         run llama.cpp-gpu 8092 ${TASKS:-speed,gsm8k,mmlu,thai,tools} $N ;;
    # CPU llama.cpp decodes ~3 tok/s: speed only (quality = same weights as the GPU run), 8k prompt skipped
    cpu) start llama.cpp-cpu 8093 "$LLAMA/build/bin/llama-server" -m "$MODEL" -ngl 0 -c 16384 -np 1 --cache-ram 0 --jinja --port 8093 -t $T &&
         run llama.cpp-cpu 8093 speed --lengths 16,64 ;;
    # MLX keeps the weights in GPU buffers, which RSS does not count: record the macOS footprint
    mlx) start mlx-gpu 8094 "${MLX_PY:-.venv-mlx/bin/python}" -u bench/mlx/server.py "${MLX_PACK:-models/bonsai-2.5-27b-mlx}" --port 8094 &&
         run mlx-gpu 8094 ${TASKS:-speed,gsm8k,mmlu,thai,tools} $N --mem footprint ;;
  esac
done
python3 eval/compare.py --report "$OUT"/*.json | tee "$OUT/summary.md"
echo "saved: $OUT/summary.md"
