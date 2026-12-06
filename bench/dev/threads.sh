#!/usr/bin/env bash
# Thread sweep: median decode tok/s over several runs per thread count.
# Usage: bash bench/dev/threads.sh [model] [runs] [f32|q8]
# Writes a markdown table to bench/dev/results-<date>-<quant>.md
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:-models/stories110M.bin}
RUNS=${2:-3}
QUANT=${3:-f32}
BIN="${CARGO_TARGET_DIR:-target}/release/cpurun27"
[ -x "$BIN" ] || cargo build --release -q

NCPU=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
# non-efficiency cores = every perflevel except the last (same rule as the engine's default)
LEVELS=$(sysctl -n hw.nperflevels 2>/dev/null || echo 1)
PCORE=0
for ((i = 0; i < LEVELS - 1; i++)); do
  PCORE=$((PCORE + $(sysctl -n "hw.perflevel$i.physicalcpu")))
done
[ "$PCORE" -gt 0 ] || PCORE=$NCPU
CORES=$(for ((i = 0; i < LEVELS; i++)); do
  printf '%s=%s ' "$(sysctl -n "hw.perflevel$i.name" 2>/dev/null || echo "level$i")" "$(sysctl -n "hw.perflevel$i.physicalcpu" 2>/dev/null)"
done)
CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)
OUT="bench/dev/results-$(date +%Y%m%d-%H%M)-$QUANT.md"

run_once() { # $1 = threads -> prints decode tok/s and the time breakdown
  "$BIN" "$MODEL" -z models/tokenizer.bin -q "$QUANT" -t 0 -n 256 -i "Once upon a time" -j "$1" 2>&1 >/dev/null
}

{
  echo "# Thread sweep – $(date '+%Y-%m-%d %H:%M') – $CHIP – $(basename "$MODEL") – $QUANT"
  echo
  echo "core tiers: $CORES| default threads: $PCORE | total cores: $NCPU | runs per row: $RUNS"
  echo
  echo "| threads | median tok/s | all runs | time breakdown (last run) |"
  echo "|---|---|---|---|"
  for t in $(printf '%s\n' 1 2 4 6 8 "$PCORE" "$NCPU" | sort -n | uniq); do
    [ "$t" -le "$NCPU" ] || continue
    vals=""
    for _ in $(seq "$RUNS"); do
      log=$(run_once "$t")
      v=$(printf '%s\n' "$log" | sed -n 's/.*decode \([0-9.]*\) tok\/s.*/\1/p')
      vals="$vals $v"
    done
    med=$(printf '%s\n' $vals | sort -n | sed -n "$(( (RUNS + 1) / 2 ))p")
    prof=$(printf '%s\n' "$log" | grep '^decode time/token' || true)
    echo "| $t | $med |$vals | $prof |"
  done
} | tee "$OUT"
echo
echo "saved: $OUT"
