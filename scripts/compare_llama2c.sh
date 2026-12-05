#!/usr/bin/env bash
# Golden test: greedy (temperature 0) output must match Karpathy's run.c exactly.
# Usage: scripts/compare_llama2c.sh [model] [prompt]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-models/stories15M.bin}
PROMPT=${2:-"Once upon a time"}
STEPS=128

if [ ! -x ref/llama2.c/run ]; then
  mkdir -p ref
  [ -d ref/llama2.c ] || git clone --depth 1 https://github.com/karpathy/llama2.c ref/llama2.c
  (cd ref/llama2.c && cc -O3 -o run run.c -lm)
fi
cargo build --release -q

ref/llama2.c/run "$MODEL" -z models/tokenizer.bin -t 0 -n $STEPS -i "$PROMPT" 2>/dev/null \
  | sed '/^achieved tok\/s/d' > /tmp/cpurun27_ref.txt
"${CARGO_TARGET_DIR:-target}/release/cpurun27" "$MODEL" -z models/tokenizer.bin -t 0 -n $STEPS -i "$PROMPT" 2>/dev/null \
  > /tmp/cpurun27_ours.txt

# compare text only: squeeze whitespace and drop trailing whitespace (run.c ends with "\n")
norm() { tr -s '[:space:]' ' ' < "$1" | sed 's/[[:space:]]*$//'; }
if [ "$(norm /tmp/cpurun27_ref.txt)" == "$(norm /tmp/cpurun27_ours.txt)" ]; then
  echo "PASS: output matches llama2.c ($MODEL, greedy, $STEPS steps)"
else
  echo "FAIL: outputs differ"
  echo "--- llama2.c";  cat /tmp/cpurun27_ref.txt
  echo; echo "--- cpurun27"; cat /tmp/cpurun27_ours.txt
  exit 1
fi
