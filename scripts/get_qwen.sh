#!/usr/bin/env bash
# Download Qwen3-0.6B (bf16 safetensors, ~1.5 GB) into models/qwen3-0.6b/
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=models/qwen3-0.6b
mkdir -p "$DIR"
HF=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main
for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  [ -f "$DIR/$f" ] || curl -fL -o "$DIR/$f" "$HF/$f"
done
ls -lh "$DIR"
