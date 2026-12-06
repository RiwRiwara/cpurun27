#!/usr/bin/env bash
# Long-prompt prefill (~12k tokens): time split (matmuls / attention / DeltaNet / rest), recall of a
# fact in the middle, and accuracy of the batched path. Log: bench/mac/long-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/long-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BIN=target/release/cpurun27
SEC='The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles.'
LONG=$( { for i in $(seq 1 200); do printf 'Section %d. %s ' $i "$SEC"; done
          printf 'Note: the vault access code is 4719. '
          for i in $(seq 201 400); do printf 'Section %d. %s ' $i "$SEC"; done
          printf 'What is the vault access code? Reply with only the number.'; } )
{
  echo "# cpurun27 long prefill — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  cargo test --release 2>&1 | grep -E "test result|FAILED|panicked"
  echo; echo "\$ cargo test --release gemm_speed -- --ignored --nocapture (was 1430 GMAC/s at nt=128)"
  cargo test --release gemm_speed -- --ignored --nocapture 2>&1 | grep -E "gemm |TL"
  $BIN "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1   # warm the page cache
  for EX in 1 0; do
    echo; echo "\$ CPURUN_GEMM_EXACT=$EX CPURUN_EVAL_BATCH=128 eval (prefill path; 1 = exact per-128 scales, 0 = new 1024 spans; was KL 0.00013)"
    CPURUN_GEMM_EXACT=$EX CPURUN_EVAL_BATCH=128 CPURUN_EVAL_DOCS=2 $BIN "$MODEL" -m eval 2>&1 | grep -E "KL|top-1|PASS|FAIL"
  done
  SHORT=$(for i in $(seq 1 24); do printf 'Section %d. %s ' $i "$SEC"; done; printf 'Summarize the sections above in one sentence.')
  for T in 128 256; do
    echo; echo "\$ CPURUN_PREFILL_T=$T gen (~730-token prompt; was 41-42 tok/s)"
    CPURUN_PREFILL_T=$T $BIN "$MODEL" -m gen -i "$SHORT" -n 16 2>&1 | grep -E "^prefill:|^prompt"
  done
  echo; echo "\$ gen ~12k-token prompt (was 326 s: matmuls 75%, attention 14%, DeltaNet 7%)"
  $BIN "$MODEL" -m gen -i "$LONG" -n 8 > /tmp/long_out.txt 2> /tmp/long_err.txt
  echo "answer: $(tail -c 200 /tmp/long_out.txt | tr '\n' ' ' | sed 's/.*assistant//')"
  grep -E "^prefill:|^prompt" /tmp/long_err.txt
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/long-latest.log
echo "saved: $LOG"
