#!/usr/bin/env bash
# cpurun27 vs PrismML llama.cpp on the same Mac, same Bonsai 27B GGUF:
#   llama.cpp GPU (Metal, -ngl 99), llama.cpp CPU only (-ngl 0), cpurun27 (CPU only).
# Prefill ~512 tokens, decode 64 tokens, peak RAM. Log: bench/mac/vs-llama-latest.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p bench/mac
LOG="bench/mac/vs-llama-$(date +%Y%m%d-%H%M%S).log"
LLAMA="${LLAMA:-third_party/llama.cpp}"   # PrismML fork: bash scripts/get_llama_prism.sh
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BENCH="$LLAMA/build/bin/llama-bench"
T=$(sysctl -n hw.ncpu)
rss() { grep -E "maximum resident set size" "$1" | awk '{printf "peak RAM %.0f MB\n", $1/1048576}'; }
TEXT=$(for i in $(seq 1 17); do printf 'Section %d. The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles. ' $i; done)
{
  echo "# cpurun27 vs llama.cpp — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string) $(( $(sysctl -n hw.memsize)/1073741824 )) GB, $T cores"
  cargo build --release -q 2>&1 | tail -3
  for NGL in 99 0; do
    echo; echo "\$ llama-bench -ngl $NGL -t $T -p 512 -n 64   ($([ $NGL = 0 ] && echo 'CPU only' || echo 'GPU / Metal'))"
    /usr/bin/time -l "$BENCH" -m "$MODEL" -ngl $NGL -t $T -p 512 -n 64 -r 2 2>/tmp/lb.time | grep -E "^\|"
    rss /tmp/lb.time
  done
  # warm-up: llama-bench's runs push cpurun27's weights (<model>.tl) out of the page cache, and
  # llama-bench itself warms up before measuring, so do the same
  echo; echo "(warm-up run: load models/*.tl into the page cache)"
  target/release/cpurun27 "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1
  echo; echo "\$ cpurun27 gen (~520-token prompt, 64 tokens; CPU only)"
  /usr/bin/time -l target/release/cpurun27 "$MODEL" -m gen -i "$TEXT Summarize the sections above in one sentence." -n 64 2>&1 >/dev/null | grep -E "^prefill:|^prompt|maximum resident" | sed -E 's/^ *([0-9]+) +maximum resident set size/\1 maximum resident set size/' > /tmp/cpurun27.out
  grep -E "^prefill:|^prompt" /tmp/cpurun27.out
  rss /tmp/cpurun27.out
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/vs-llama-latest.log
echo "saved: $LOG"
