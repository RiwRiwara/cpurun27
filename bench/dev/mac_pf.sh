#!/usr/bin/env bash
# Software prefetch in the decode (TL) kernel: CPURUN_PF = blocks ahead (0 = off). Log: bench/mac/pf-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/pf-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BIN=target/release/cpurun27
{
  echo "# cpurun27 prefetch — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  cargo test --release 2>&1 | grep -E "test result|FAILED|panicked"
  for PF in 0 1 2 4; do
    echo; echo "\$ CPURUN_PF=$PF probe_decode"
    CPURUN_PF=$PF cargo test --release probe_decode -- --ignored --nocapture 2>&1 | grep -E "TL8" | tail -1
  done
  $BIN "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1   # warm the page cache
  for R in 1 2; do
    for PF in 0 1 2 4; do
      echo; echo "\$ CPURUN_PF=$PF gen (round $R)"
      CPURUN_PF=$PF $BIN "$MODEL" -m gen -i "Write a short story of about 150 words about a robot learning to paint." -n 128 2>&1 | grep -E "^prompt"
    done
  done
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/pf-latest.log
echo "saved: $LOG"
