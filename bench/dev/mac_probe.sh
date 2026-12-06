#!/usr/bin/env bash
# What limits decode on this Mac? P/E cores, DRAM bandwidth, TL kernel hot vs streamed, fork-join
# cost, and decode/prefill speed vs thread count (-j). Log: bench/mac/probe-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/probe-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BIN=target/release/cpurun27
P=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo ?)
E=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)
SEC='The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles.'
SHORT=$(for i in $(seq 1 24); do printf 'Section %d. %s ' $i "$SEC"; done; printf 'Summarize the sections above in one sentence.')
{
  echo "# cpurun27 probe — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string): $P performance + $E efficiency cores"
  cargo build --release -q 2>&1 | tail -3
  echo; echo "\$ probe_decode (all threads)"
  cargo test --release probe_decode -- --ignored --nocapture 2>&1 | grep -E "DRAM|TL8|fork"
  echo; echo "\$ probe_decode (RAYON_NUM_THREADS=$P, performance cores only)"
  RAYON_NUM_THREADS=$P cargo test --release probe_decode -- --ignored --nocapture 2>&1 | grep -E "TL8|fork"
  $BIN "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1   # warm the page cache
  for J in $P $(( P + E / 2 )) $(( P + E )); do
    echo; echo "\$ gen -j $J (~730-token prompt, 64 tokens)"
    $BIN "$MODEL" -m gen -j $J -i "$SHORT" -n 64 2>&1 | grep -E "^prompt"
  done
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/probe-latest.log
echo "saved: $LOG"
