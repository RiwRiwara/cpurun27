#!/usr/bin/env bash
# Build PrismML's llama.cpp fork (it has the PTQ1_0 ternary kernels) into third_party/llama.cpp.
# Only needed for the comparisons: reference logits (tools/llama_ref), tokenizer check
# (tools/llama_tok) and bench/mac_compare.sh / bench/mac_vs_llama.sh. cpurun27 itself does not use it.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=third_party/llama.cpp
if [ ! -d "$DIR" ]; then
  git clone --depth 1 --branch "${BRANCH:-prism}" https://github.com/PrismML-Eng/llama.cpp "$DIR"
fi
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$DIR/build" -j --target llama llama-server
echo "built: $DIR/build/bin"
