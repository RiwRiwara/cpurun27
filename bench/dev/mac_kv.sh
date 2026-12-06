#!/usr/bin/env bash
# int8 K/V cache (default) vs f16: quality (eval KL), decode speed, and a ~12k-token prompt
# (beyond the old 8192 limit) with a fact buried in the middle. Log: bench/mac/kv-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/kv-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BIN=target/release/cpurun27
SEC='The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles.'
LONG=$( { for i in $(seq 1 200); do printf 'Section %d. %s ' $i "$SEC"; done
          printf 'Note: the vault access code is 4719. '
          for i in $(seq 201 400); do printf 'Section %d. %s ' $i "$SEC"; done
          printf 'What is the vault access code? Reply with only the number.'; } )
{
  echo "# cpurun27 K/V cache — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  cargo test --release 2>&1 | grep -E "test result|FAILED|panicked"
  $BIN "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1   # warm the page cache
  for KV in f16 q8; do
    echo; echo "\$ CPURUN_KV=$KV eval, token by token (decode path)"
    CPURUN_KV=$KV CPURUN_EVAL_DOCS=2 $BIN "$MODEL" -m eval 2>&1 | grep -E "KL|top-1|PASS|FAIL"
  done
  echo; echo "\$ CPURUN_KV=q8 CPURUN_EVAL_BATCH=128 eval (prefill path)"
  CPURUN_EVAL_BATCH=128 CPURUN_EVAL_DOCS=2 $BIN "$MODEL" -m eval 2>&1 | grep -E "KL|top-1|PASS|FAIL"
  for KV in f16 q8; do
    echo; echo "\$ CPURUN_KV=$KV gen (short prompt, decode speed)"
    CPURUN_KV=$KV $BIN "$MODEL" -m gen -i "Explain in a short paragraph why the sky is blue." -n 64 2>&1 | grep -E "^model|^prompt" | sed 's/^model: .*| ctx/ctx/'
  done
  echo; echo "\$ gen ~12k-token prompt, int8 K/V, ctx 32768 (answer should be 4719)"
  /usr/bin/time -l $BIN "$MODEL" -m gen -i "$LONG" -n 8 > /tmp/kv_out.txt 2> /tmp/kv_err.txt
  echo "answer: $(tail -c 300 /tmp/kv_out.txt | tr '\n' ' ' | sed 's/.*assistant//' )"
  grep -E "^model|^prefill:|^prompt" /tmp/kv_err.txt | sed 's/^model: .*| ctx/ctx/'
  grep -E "maximum resident set size" /tmp/kv_err.txt | awk '{printf "peak RAM %.0f MB\n", $1/1048576}'
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/kv-latest.log
echo "saved: $LOG"
