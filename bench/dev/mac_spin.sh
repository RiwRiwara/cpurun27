#!/usr/bin/env bash
# Decode with the spinning worker pool (src/spin.rs) vs rayon (CPURUN_SPIN=0). Log: bench/mac/spin-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/spin-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BIN=target/release/cpurun27
SEC='The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles.'
SHORT=$(for i in $(seq 1 24); do printf 'Section %d. %s ' $i "$SEC"; done; printf 'Summarize the sections above in one sentence.')
{
  echo "# cpurun27 spin pool — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  cargo test --release 2>&1 | grep -E "test result|FAILED|panicked"
  echo; echo "\$ spin_speed"
  cargo test --release spin_speed -- --ignored --nocapture 2>&1 | grep -E "fork-join"
  $BIN "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1   # warm the page cache
  for R in 1 2; do
    for S in 0 1; do
      echo; echo "\$ CPURUN_SPIN=$S gen (round $R; 0 = rayon as before, 1 = spinning pool)"
      CPURUN_SPIN=$S $BIN "$MODEL" -m gen -i "Write a short story of about 150 words about a robot learning to paint." -n 128 2>&1 | grep -E "^time:|^prompt"
    done
  done
  echo; echo "\$ gen ~730-token prompt (prefill must not get slower; was 50.6 tok/s)"
  $BIN "$MODEL" -m gen -i "$SHORT" -n 16 2>&1 | grep -E "^prompt"
  echo; echo "\$ eval token by token (decode path; was KL 0.00072)"
  CPURUN_EVAL_DOCS=2 $BIN "$MODEL" -m eval 2>&1 | grep -E "KL|top-1|PASS|FAIL"
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/spin-latest.log
echo "saved: $LOG"
