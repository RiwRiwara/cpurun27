#!/usr/bin/env bash
# Download the tiny llama2.c models + tokenizer used for M0.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

HF=https://huggingface.co/karpathy/tinyllamas/resolve/main
for m in stories15M stories110M; do
  [ -f "models/$m.bin" ] || curl -fL -o "models/$m.bin" "$HF/$m.bin"
done
[ -f models/tokenizer.bin ] || curl -fL -o models/tokenizer.bin \
  https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin

ls -lh models
