#!/usr/bin/env bash
# Move the 6 GB TL weight file (<model>.tl) from the external SSD to the Mac's internal SSD and leave
# a symlink behind, so cold starts read from the faster internal disk. Safe to run twice.
#   bash scripts/move_tl_internal.sh            (default destination: ~/cpurun27-models)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-models/bonsai-2.5-27b-mtp.gguf}"
DEST="${DEST:-$HOME/cpurun27-models}"
SRC="$MODEL.tl"
if [ -L "$SRC" ]; then
  echo "already moved: $SRC -> $(readlink "$SRC")"; exit 0
fi
[ -f "$SRC" ] || { echo "no $SRC (run the model once to build it)"; exit 1; }
need=$(( $(stat -f %z "$SRC") / 1048576 + 1024 ))
free=$(df -m "$HOME" | awk 'NR==2 {print $4}')
echo "size $(( need - 1024 )) MB, free on internal disk $free MB"
[ "$free" -gt "$need" ] || { echo "not enough free space on the internal disk"; exit 1; }
mkdir -p "$DEST"
echo "copying to $DEST ..."
time cp "$SRC" "$DEST/"
cmp -s <(head -c 1048576 "$SRC") <(head -c 1048576 "$DEST/$(basename "$SRC")") || { echo "copy check failed"; exit 1; }
[ "$(stat -f %z "$SRC")" = "$(stat -f %z "$DEST/$(basename "$SRC")")" ] || { echo "size mismatch"; exit 1; }
mv "$SRC" "$SRC.old"
ln -s "$DEST/$(basename "$SRC")" "$SRC"
echo "done: $SRC -> $DEST/$(basename "$SRC")"
echo "old copy kept as $SRC.old (6 GB); delete it once the server works: rm '$SRC.old'"
