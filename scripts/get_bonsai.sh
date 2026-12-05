#!/usr/bin/env bash
# Download Ternary Bonsai 27B (PrismML, Apache-2.0) as a PTQ1_0 GGUF into models/.
#   bash scripts/get_bonsai.sh          -> models/bonsai-2.5-27b-mtp.gguf (Bonsai 2.5, MTP head built in, 6.2 GB)
#   bash scripts/get_bonsai.sh 2        -> models/bonsai-27b.gguf         (Bonsai 2, 5.9 GB, no MTP head)
# The first run of cpurun27 on a model also writes <model>.tl (~6 GB, repacked weights, ~40 s).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
case "${1:-2.5}" in
  2.5) REPO=prism-ml/Ternary-Bonsai-2.5-27B-GGUF; FILE=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf; OUT=models/bonsai-2.5-27b-mtp.gguf ;;
  2)   REPO=prism-ml/Ternary-Bonsai-2-27B-gguf;   FILE=Ternary-Bonsai-2-27B-PTQ1_0.gguf;       OUT=models/bonsai-27b.gguf ;;
  *) echo "usage: get_bonsai.sh [2.5|2]"; exit 1 ;;
esac
URL="https://huggingface.co/$REPO/resolve/main/$FILE"
if [ ! -f "$OUT" ]; then
  echo "downloading $URL"
  curl -fL -C - -o "$OUT.part" "$URL"
  mv "$OUT.part" "$OUT"
fi
# check against the hash Hugging Face publishes for the file
WANT=$(curl -fsI "$URL" | tr -d '\r' | sed -n 's/^x-linked-etag: "\{0,1\}\([0-9a-f]*\)"\{0,1\}$/\1/Ip' | head -1)
if [ -n "$WANT" ]; then
  GOT=$(shasum -a 256 "$OUT" | cut -d' ' -f1)
  [ "$GOT" = "$WANT" ] && echo "sha256 ok: $OUT" || { echo "sha256 MISMATCH for $OUT (got $GOT, want $WANT)"; exit 1; }
fi
