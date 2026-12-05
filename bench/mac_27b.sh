#!/usr/bin/env bash
# 27B ternary (Bonsai, GGUF) on the Mac: build the llama.cpp reference tool once, make reference
# logits once, then check cpurun27 against them and measure speed. Log: bench/mac/27b-latest.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p bench/mac
LOG="bench/mac/27b-$(date +%Y%m%d-%H%M%S).log"
LLAMA="${LLAMA:-third_party/llama.cpp}"   # PrismML fork: bash scripts/get_llama_prism.sh
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
THREADS=${THREADS:-4}
run() { echo; echo "\$ $*"; "$@" 2>&1; echo "[exit $?]"; }
{
  echo "# cpurun27 27B — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string) $(( $(sysctl -n hw.memsize)/1073741824 )) GB"
  [ -e "$MODEL" ] || { echo "no $MODEL: bash scripts/get_bonsai.sh"; exit 1; }
  run cargo build --release
  run cargo test --release qwen35
  if [ ! -x tools/llama_ref ]; then
    run clang++ -std=c++17 -O2 tools/llama_ref.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
      -L"$LLAMA/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/$LLAMA/build/bin" -o tools/llama_ref
  fi
  if [ ! -f "$MODEL.eval.bin" ]; then
    # CPU reference (-ngl 0) so both sides do the same kind of float math
    echo; echo "\$ tools/llama_ref $MODEL $MODEL.eval.bin 0 $THREADS"
    tools/llama_ref "$MODEL" "$MODEL.eval.bin" 0 "$THREADS" 2>&1 | tee "$MODEL.ref.txt"
  fi
  cat "$MODEL.ref.txt" 2>/dev/null | grep -E "ids:"
  IDS=$(grep -m1 "prompt ids:" "$MODEL.ref.txt" 2>/dev/null | sed 's/.*prompt ids: //')
  [ -n "$IDS" ] || IDS="248045,846,198"
  if [ ! -x tools/llama_tok ]; then
    run clang++ -std=c++17 -O2 tools/llama_tok.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
      -L"$LLAMA/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/$LLAMA/build/bin" -o tools/llama_tok
  fi
  LONG=$(tools/llama_tok "$MODEL" "$(printf '<|im_start|>user\nExplain how a CPU cache works and why it makes programs faster. Use about 150 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')" 2>/dev/null | tail -1)
  echo "long prompt ids: $LONG"
  # tokenizer from the GGUF must match llama.cpp's
  OURS=$(target/release/cpurun27 "$MODEL" -m tok -i "$(printf '<|im_start|>user\nExplain how a CPU cache works and why it makes programs faster. Use about 150 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>')" 2>/dev/null)
  if [ "$OURS" = "$LONG" ]; then echo "tokenizer: identical to llama.cpp (PASS)"; else echo "tokenizer: DIFFERENT"; echo " ours: $OURS"; echo " ref:  $LONG"; fi
  CPURUN_EVAL_DOCS=${CPURUN_EVAL_DOCS:-2} run target/release/cpurun27 "$MODEL" -m eval
  # text in, text out (Thai and English)
  TH_GEN=$(python3 -c 'import json; print(json.load(open("eval/data/thai_prompts.json", encoding="utf-8"))["gen"])')
  run target/release/cpurun27 "$MODEL" -m gen -i "$TH_GEN" -n 120   # Thai: what is Bangkok known for, 3 points
  run target/release/cpurun27 "$MODEL" -m gen -i "Write a haiku-like three-line poem of your own about a Mac mini running a big model." -n 60
  # input prep (rotate + quantize + tables) on all cores: never / >= 8192 values (default) / always
  for P in 999999999 8192 0; do
    echo; echo "\$ CPURUN_PREP_PAR=$P gen (decode speed)"
    CPURUN_PREP_PAR=$P target/release/cpurun27 "$MODEL" -m gen -i "Explain in a short paragraph why the sky is blue." -n 64 2>&1 | grep -E "time:|decode"
  done
  # OpenAI-compatible server: one chat request (non-streaming) and one streaming request
  PORT=${PORT:-8090}
  target/release/cpurun27 "$MODEL" -m serve -P $PORT > bench/mac/27b-server.log 2>&1 &
  SRV=$!
  for i in $(seq 60); do curl -sf localhost:$PORT/v1/models >/dev/null && break; sleep 1; done
  # multi-turn cache, thinking, tool calls, streaming, long context (scripts/test_server.py)
  echo; echo "\$ python3 scripts/test_server.py $PORT"
  python3 -u scripts/test_server.py $PORT 2>&1
  echo "server RSS: $(( $(ps -o rss= -p $SRV) / 1024 )) MB"
  kill $SRV; wait $SRV 2>/dev/null
  echo; grep -E 'ctx|request:' bench/mac/27b-server.log | tail -12
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/27b-latest.log
echo "saved: $LOG"
