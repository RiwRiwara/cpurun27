#!/bin/sh
# Install cpurun27 from the latest GitHub release:
#   curl -fsSL https://raw.githubusercontent.com/RiwRiwara/cpurun27/main/install.sh | sh
# Puts the binary in ~/.local/bin (CPURUN_BIN to change). Then: cpurun27 serve
set -eu
REPO=RiwRiwara/cpurun27
BIN="${CPURUN_BIN:-$HOME/.local/bin}"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) ASSET=cpurun27-macos-arm64 ;;
  Linux-aarch64|Linux-arm64) ASSET=cpurun27-linux-arm64 ;;
  Linux-x86_64)
    if ! grep -q avx2 /proc/cpuinfo; then
      echo "this x86-64 CPU has no AVX2: build from source with RUSTFLAGS='-C target-cpu=x86-64' (see README)"; exit 1
    fi
    ASSET=cpurun27-linux-x86_64 ;;
  Darwin-x86_64) echo "Intel Macs are not supported (Apple Silicon only); build from source to try"; exit 1 ;;
  *) echo "no prebuilt cpurun27 for $(uname -s) $(uname -m); build from source (see README)"; exit 1 ;;
esac
URL="https://github.com/$REPO/releases/latest/download/$ASSET.tar.gz"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "downloading $URL"
curl -fL --retry 3 -o "$TMP/a.tar.gz" "$URL"
curl -fsL -o "$TMP/a.sha256" "$URL.sha256"
WANT="$(cut -d' ' -f1 "$TMP/a.sha256")"
if command -v sha256sum >/dev/null 2>&1; then GOT="$(sha256sum "$TMP/a.tar.gz" | cut -d' ' -f1)"; else GOT="$(shasum -a 256 "$TMP/a.tar.gz" | cut -d' ' -f1)"; fi
[ "$GOT" = "$WANT" ] || { echo "sha256 mismatch ($GOT, want $WANT)"; exit 1; }
tar -C "$TMP" -xzf "$TMP/a.tar.gz"
mkdir -p "$BIN"
install -m 755 "$TMP/$ASSET/cpurun27" "$BIN/cpurun27"
echo "installed $BIN/cpurun27 ($("$BIN/cpurun27" --version))"
case ":$PATH:" in *":$BIN:"*) ;; *) echo "add it to your PATH:  export PATH=\"$BIN:\$PATH\"" ;; esac
echo
echo "next:  cpurun27 models        (which model fits this machine)"
echo "       cpurun27 serve         (downloads the recommended model, chat at http://127.0.0.1:8080)"
