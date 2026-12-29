#!/usr/bin/env bash
set -euo pipefail

# Download and verify the Kairos TurnNet v2.1 (r8) ONNX model bundle.
# Usage:
#   ./scripts/download-model.sh [dest_dir]
#   ./scripts/download-model.sh --no-parity [dest_dir]

REPO="${KAIROS_MODEL_REPO:-omni-ping/kairos}"
TAG="${KAIROS_MODEL_TAG:-v0.1.0}"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
SILERO_URL="https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx"

WITH_PARITY=1
WITH_SILERO=1
DEST=""

for arg in "$@"; do
  case "$arg" in
    --no-parity) WITH_PARITY=0 ;;
    --no-silero) WITH_SILERO=0 ;;
    -h|--help)
      echo "Usage: $0 [--no-parity] [--no-silero] [dest_dir]"
      echo "Defaults to .cache/models/kairos-turnnet-v21-ep10-w4acc4"
      exit 0
      ;;
    *) DEST="$arg" ;;
  esac
done

DEST="${DEST:-.cache/models/kairos-turnnet-v21-ep10-w4acc4}"
MODELS_ROOT="$(dirname "$DEST")"
mkdir -p "$DEST" "$MODELS_ROOT"

sha256_check() {
  local file="$1"
  local expected="$2"
  local actual
  if command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  else
    echo "error: need shasum or sha256sum to verify downloads" >&2
    exit 1
  fi
  if [ "$actual" != "$expected" ]; then
    echo "error: SHA-256 mismatch for $file" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    exit 1
  fi
}

fetch() {
  local name="$1"
  local expected="$2"
  local target="$DEST/$name"
  if [ -f "$target" ]; then
    local actual
    if command -v shasum >/dev/null 2>&1; then
      actual="$(shasum -a 256 "$target" | awk '{print $1}')"
    else
      actual="$(sha256sum "$target" | awk '{print $1}')"
    fi
    if [ "$actual" = "$expected" ]; then
      echo "[ok] $name (already verified)"
      return 0
    fi
  fi
  echo "[get] $name"
  curl -fL --retry 3 --retry-delay 2 -C - -o "$target" "${BASE_URL}/${name}"
  sha256_check "$target" "$expected"
  echo "[ok] $name"
}

fetch "turnnet_manifest.json" "83cb52c2e8c8bfef8f722221e6148c6e8ecbf2fc8591f1b6c4d0c82053d20d1d"
fetch "fusion_head.onnx"      "7c1c2dd8ec9ddbbfb512a65568b086a6b608fb0109e389125d8626674e008f04"
fetch "tokenizer.json"        "3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8"
fetch "audio_encoder_q8.onnx" "c9309d4b7ad271f565c7755d3911d8ae389ea8085f55e2a3bbdfa749ad7fe61a"
fetch "text_encoder_w4.onnx"  "f971910e18b0a4596218b08b2fa9ff44c049d7225bf02865e3a274eff7315449"

if [ "$WITH_PARITY" -eq 1 ]; then
  fetch "parity_clips.tar.gz" "c24dcbf87c37bc0235f922791e97e9453d2d517d6c4fe6ac267044ad635a6c50"
  tar -xzf "$DEST/parity_clips.tar.gz" -C "$DEST"
  rm -f "$DEST/parity_clips.tar.gz"
  echo "[ok] extracted parity_fixture.json and 20 parity WAV clips"
fi

if [ "$WITH_SILERO" -eq 1 ]; then
  SILERO_TARGET="$MODELS_ROOT/silero_vad.onnx"
  if [ ! -f "$SILERO_TARGET" ]; then
    echo "[get] silero_vad.onnx (MIT, snakers4/silero-vad v5.1.2)"
    curl -fL --retry 3 --retry-delay 2 -o "$SILERO_TARGET" "$SILERO_URL"
  fi
  echo "[ok] $SILERO_TARGET"
fi

echo
echo "Bundle ready at: $DEST"
