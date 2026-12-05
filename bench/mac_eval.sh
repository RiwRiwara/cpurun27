#!/usr/bin/env bash
# Quality + speed + RAM at the same memory budget (~7 GB), CPU only, thinking off, temperature 0:
#   bonsai27  cpurun27 + Ternary Bonsai 2.5 27B (MTP speculation on)       ~6-7 GB
#   qwen9     llama.cpp (CPU, -ngl 0) + Qwen3.5-9B Q4_K_M                   ~6 GB
#             (--cache-ram 0: no extra in-RAM prompt cache, which defaults to 8 GB; cpurun27 keeps
#             saved prompts on disk)
#   bonsai9   cpurun27 + Ternary Bonsai 2 9B                                ~3 GB
#   bonsai27-1bit  cpurun27 + 1-bit Bonsai 27B (Q1_0, no MTP head)          ~4.3 GB (not in the default set)
# Same questions for every backend (eval/compare.py, eval/data/). Results: bench/eval/*.json + summary.md
# ONLY="bonsai27 qwen9" for a subset, TASKS=mmlu to redo a task (other results are kept),
# QUICK=1 for a smoke test (a few questions each).
set -uo pipefail
cd "$(dirname "$0")/.."
LLAMA="${LLAMA:-third_party/llama.cpp}"   # bash scripts/get_llama_prism.sh
B27="${B27:-models/bonsai-2.5-27b-mtp.gguf}"
Q9="${Q9:-models/Qwen3.5-9B-Q4_K_M.gguf}"       # unsloth/Qwen3.5-9B-GGUF
B9="${B9:-models/Ternary-Bonsai-2-9B-PTQ1_0.gguf}" # prism-ml/Ternary-Bonsai-2-9B-gguf
B1="${B1:-models/Bonsai-27B-Q1_0.gguf}"            # prism-ml 1-bit Bonsai 27B
OUT="${OUT:-bench/eval}"
mkdir -p "$OUT"
T=$(sysctl -n hw.ncpu)
N=""
[ "${QUICK:-0}" = 1 ] && N="--n-gsm8k 3 --n-mmlu 3 --n-thai 3 --lengths 16"
cargo build --release -q 2>&1 | tail -3
start() { # name port cmd...
  local name=$1 port=$2; shift 2
  "$@" > "$OUT/$name.server.log" 2>&1 &
  PID=$!
  for i in $(seq 600); do curl -sf "localhost:$port/v1/models" >/dev/null && return 0; sleep 1; done
  echo "$name did not start (see $OUT/$name.server.log)"; kill $PID 2>/dev/null; return 1
}
run() { # name port
  local name=$1 port=$2
  python3 -u eval/compare.py --url "http://127.0.0.1:$port/v1" --name "$name" --out "$OUT/$name.json" --pid $PID \
    --tasks "${TASKS:-speed,gsm8k,mmlu,thai,tools}" $N 2>&1 | tee "$OUT/$name.log"
  kill $PID; wait $PID 2>/dev/null; sleep 5
}
echo "# $(date '+%F %T') $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, $T threads"
for b in ${ONLY:-bonsai27 qwen9 bonsai9}; do
  case $b in
    bonsai27) start bonsai27-cpurun27 8101 target/release/cpurun27 "$B27" -m serve -P 8101 -c 16384 && run bonsai27-cpurun27 8101 ;;
    qwen9) start qwen9-q4km-llamacpp 8102 "$LLAMA/build/bin/llama-server" -m "$Q9" -ngl 0 -c 16384 -np 1 --cache-ram 0 --jinja --port 8102 -t $T &&
           run qwen9-q4km-llamacpp 8102 ;;
    bonsai9) start bonsai9-cpurun27 8103 target/release/cpurun27 "$B9" -m serve -P 8103 -c 16384 && run bonsai9-cpurun27 8103 ;;
    bonsai27-1bit) start bonsai27-1bit-cpurun27 8104 target/release/cpurun27 "$B1" -m serve -P 8104 -c 16384 && run bonsai27-1bit-cpurun27 8104 ;;
  esac
done
python3 eval/compare.py --report "$OUT"/*.json | tee "$OUT/summary.md"
echo "saved: $OUT/summary.md"
