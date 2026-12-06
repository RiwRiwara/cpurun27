#!/usr/bin/env bash
# One command to build, verify and benchmark cpurun27 on the Mac itself.
# Everything is written to bench/mac/<timestamp>.log and bench/mac/latest.log,
# so the results can be read straight from the folder (no copy-paste needed).
#
# Usage: bash bench/dev/mac_run.sh            # full run
#        bash bench/dev/mac_run.sh quick      # build + tests + golden only
# Golden data for a model is made once with HF transformers (needs scripts/setup_py.sh first);
# this script creates it automatically for every models/qwen3-* directory that lacks it.
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/$(date +%Y%m%d-%H%M%S).log"
MODE=${1:-full}
BIN=target/release/cpurun27
THREADS=${THREADS:-4}
PROMPT="The capital of Thailand is"

run() { # print the command, run it, keep going on failure
  echo; echo "\$ $*"
  "$@" 2>&1
  echo "[exit $?]"
}

{
  echo "# cpurun27 mac run — $(date '+%Y-%m-%d %H:%M:%S') — mode $MODE"
  echo "chip: $(sysctl -n machdep.cpu.brand_string 2>/dev/null) | cores: $(sysctl -n hw.ncpu 2>/dev/null) | mem: $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB"

  run cargo build --release
  run cargo test --release
  run bash scripts/compare_llama2c.sh models/stories110M.bin

  for M in models/qwen3-*; do
    [ -f "$M/config.json" ] || continue
    if [ ! -f "$M/golden_full.f32" ] && [ -x .venv/bin/python ]; then
      run .venv/bin/python scripts/golden_qwen.py "$M"
    fi
    if [ ! -f "$M/imatrix.bin" ]; then
      run $BIN "$M" -m calib   # importance matrix for Q4 (once per model)
    fi
    if [ -f "$M/golden.json" ]; then
      for q in f32 q8 q4; do
        run $BIN "$M" -m golden -q $q
      done
    fi
    # larger quality eval: KL(HF || ours) over ~1k tokens (reference made once with HF)
    if [ ! -f "$M/golden_eval.bin" ] && [ -x .venv/bin/python ]; then
      run .venv/bin/python scripts/eval_qwen.py "$M"
    fi
    if [ -f "$M/golden_eval.bin" ]; then
      [ "$M" = "models/qwen3-0.6b" ] && run $BIN "$M" -m eval -q f32   # checks the eval itself (must be ~0)
      run $BIN "$M" -m eval -q q8
      run $BIN "$M" -m eval -q q4
    else
      echo; echo "(no eval data for $M: run 'bash scripts/setup_py.sh' once, then this script again)"
    fi
  done

  if [ "$MODE" = "full" ]; then
    for M in models/qwen3-*; do
      [ -f "$M/config.json" ] || continue
      run $BIN "$M" -m prefill -q q8 -j "$THREADS"
      for q in q8 q4; do
        for r in 1 2 3; do
          echo; echo "\$ decode $M $q run $r"
          $BIN "$M" -q $q -t 0 -n 200 -i "$PROMPT" -j "$THREADS" 2>&1 >/dev/null | grep -E "weights|decode"
        done
      done
    done
    # speculative decoding: 0.6B drafts for the bigger models (output must equal plain greedy)
    for M in models/qwen3-*; do
      [ -f "$M/config.json" ] || continue
      [ "$M" = "models/qwen3-0.6b" ] && continue
      [ -d models/qwen3-0.6b ] || continue
      for k in 1 2 4; do
        run $BIN "$M" -m spec -d models/qwen3-0.6b -q q8 -n 200 -k $k -j "$THREADS"
      done
    done
  fi
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"

cp "$LOG" bench/mac/latest.log
echo
echo "saved: $LOG (and bench/mac/latest.log)"
