#!/usr/bin/env bash
# PrismML's MLX pack of Ternary Bonsai 2.5 27B (8.6 GB, the same ternary weights as the GGUF, stored as
# 2-bit affine for MLX) and a Python 3.12 venv with the versions the pack pins.
# Then: ONLY=mlx bash bench/mac_compare.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PACK=models/bonsai-2.5-27b-mlx
hf download prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit --local-dir "$PACK"
want=$(python3 -c "import json; print(json.load(open('$PACK/files.json'))['model.safetensors']['sha256'])")
got=$(shasum -a 256 "$PACK/model.safetensors" | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "sha256 mismatch for $PACK/model.safetensors"; exit 1; }
uv venv -p 3.12 .venv-mlx
VIRTUAL_ENV=.venv-mlx uv pip install -r "$PACK/runtime/requirements.txt"
echo "ready: ONLY=mlx bash bench/mac_compare.sh"
