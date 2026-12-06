#!/usr/bin/env bash
# Speculative decoding with the MTP head: what one verify / draft step costs, then plain greedy
# vs MTP k=auto(0),1,3 on a story and on a code rewrite (output exactly equal; only speed differs).
# Log: bench/mac/spec-latest.log
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/mac
LOG="bench/mac/spec-$(date +%Y%m%d-%H%M%S).log"
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
MTP="${MTP:-$MODEL}"   # Bonsai 2.5: the head is in the model file
BIN=target/release/cpurun27
STORY="Write a short story about a robot who learns to paint, in about 150 words."
CODE='Add type hints and a one-line docstring to every function below. Return the whole file.

```python
import json
import os


def load_config(path):
    with open(path) as f:
        return json.load(f)


def save_config(path, config):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, path)


def get_value(config, key, default=None):
    parts = key.split(".")
    node = config
    for p in parts:
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def set_value(config, key, value):
    parts = key.split(".")
    node = config
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
    return config
```'
{
  echo "# cpurun27 speculative decoding — $(date '+%Y-%m-%d %H:%M:%S') — $(sysctl -n machdep.cpu.brand_string)"
  cargo build --release -q 2>&1 | tail -3
  $BIN "$MODEL" -m gen -i "Hi" -n 2 >/dev/null 2>&1   # warm the page cache
  echo; echo "\$ specbench (cost of verifying 1..5 tokens at once, and of one MTP draft)"
  $BIN "$MODEL" -m specbench -d "$MTP" 2>&1 | grep -E "^verify|^MTP"
  for NAME in story code; do
    P="$STORY"; [ $NAME = code ] && P="$CODE"
    echo; echo "\$ $NAME: plain greedy"
    $BIN "$MODEL" -m gen -t 0 -i "$P" -n 200 2>&1 >/tmp/spec_plain_$NAME.txt | grep -E "^prompt"
    for K in 0 1 3; do
      echo "\$ $NAME: MTP k=$K"
      $BIN "$MODEL" -m gen -t 0 -d "$MTP" -k $K -i "$P" -n 200 2>&1 >/tmp/spec_k${K}_$NAME.txt | grep -E "^prompt"
      cmp -s <(tail -c 400 /tmp/spec_plain_$NAME.txt) <(tail -c 400 /tmp/spec_k${K}_$NAME.txt) && echo "   output identical to plain: yes" || echo "   output identical to plain: NO"
    done
  done
  echo; echo "# done $(date '+%H:%M:%S')"
} 2>&1 | tee "$LOG"
cp "$LOG" bench/mac/spec-latest.log
echo "saved: $LOG"
