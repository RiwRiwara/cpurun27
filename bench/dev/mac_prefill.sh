#!/usr/bin/env bash
# Prefill speed on the 27B: TL kernel (8 tokens per step) vs SMMLA GEMM (tlmm.rs, 64 per step),
# plus accuracy of the batched path. Log: bench/mac/prefill-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/prefill-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
BIN=target/release/cpurun27
run() { echo; echo "\$ $*"; "$@" 2>&1; echo "[exit $?]"; }
# ~1000-token prompt
TEXT=$(for i in $(seq 1 24); do printf 'Section %d. The city library extended its opening hours, added a reading room for students, and started a weekly workshop on repairing old bicycles. ' $i; done)
TEXT="$TEXT Summarize the sections above in one sentence."
{
  echo "# cpurun27 prefill — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  run cargo build --release
  run cargo test --release
  for cfg in "CPURUN_PREFILL_T=128" "CPURUN_PREFILL_T=256"; do
    echo; echo "\$ $cfg gen (~1000-token prompt)"
    env $cfg $BIN "$MODEL" -m gen -i "$TEXT" -n 24 2>&1 | grep -E "^prefill:|^prompt|^greedy ids" | sed 's/^greedy ids: \(.\{0,80\}\).*/greedy ids: \1.../'
  done
  # long prompt (~3700 tokens) with the defaults
  LONGTEXT="$TEXT $TEXT $TEXT $TEXT $TEXT"
  for A in 0 1; do
  echo; echo "\$ CPURUN_ATTN=$A gen (~3700-token prompt; attention 0 = per head, 1 = grouped tiles)"
  CPURUN_ATTN=$A $BIN "$MODEL" -m gen -i "$LONGTEXT" -n 16 2>&1 | grep -E "^prefill:|^prompt"
  done
  # decode must not get slower (element-wise work stays serial for one token)
  echo; echo "\$ gen (short prompt, decode speed)"
  $BIN "$MODEL" -m gen -i "Explain in a short paragraph why the sky is blue." -n 64 2>&1 | grep -E "^prompt"
  # accuracy of the batched paths (same reference as the decode eval: KL 0.00069)
  echo; echo "\$ CPURUN_EVAL_BATCH=128 eval (GEMM path)"
  CPURUN_EVAL_BATCH=128 CPURUN_EVAL_DOCS=2 $BIN "$MODEL" -m eval 2>&1 | grep -E "eval:|KL|top-1|PASS|FAIL"
  echo; echo "\$ eval (token by token: decode path, was KL 0.00069)"
  CPURUN_EVAL_DOCS=2 $BIN "$MODEL" -m eval 2>&1 | grep -E "eval:|KL|top-1|PASS|FAIL"
  echo; echo "\$ cargo test --release attention_speed -- --ignored --nocapture"
  cargo test --release attention_speed -- --ignored --nocapture 2>&1 | grep -E "^attention"
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/prefill-latest.log
echo "saved: $LOG"
