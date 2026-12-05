#!/usr/bin/env bash
# Download a Hugging Face model (single or sharded safetensors) for cpurun27.
# Usage: bash scripts/get_hf.sh Qwen/Qwen3-1.7B models/qwen3-1.7b
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${1:?usage: get_hf.sh <org/repo> <dir>}
DIR=${2:?usage: get_hf.sh <org/repo> <dir>}
HF="https://huggingface.co/$REPO/resolve/main"
mkdir -p "$DIR"

fetch() { [ -f "$DIR/$1" ] || curl -fL -o "$DIR/$1" "$HF/$1"; }
for f in config.json generation_config.json tokenizer.json tokenizer_config.json; do
  fetch "$f" || echo "(no $f)"
done

if curl -fsL -o "$DIR/model.safetensors.index.json" "$HF/model.safetensors.index.json"; then
  # sharded: download every file listed in the index
  for f in $(python3 -c "import json,sys; print('\n'.join(sorted(set(json.load(open(sys.argv[1]))['weight_map'].values()))))" "$DIR/model.safetensors.index.json"); do
    fetch "$f"
  done
else
  rm -f "$DIR/model.safetensors.index.json"
  fetch model.safetensors
fi
ls -lh "$DIR"
