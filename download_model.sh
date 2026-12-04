#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFY_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEST="$COMFY_DIR/models/diffusers/Kandinsky-ImageSR-2.0"
WEIGHTS="$DEST/transformer/diffusion_pytorch_model.safetensors"
EXPECTED_SHA256="ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af"
MODEL_REVISION="124c46dec91d01085e2f13cb791bb8ca04ff5722"

for tool in hf aria2c shasum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Missing required command: $tool" >&2
    echo "macOS aria2c installation: brew install aria2" >&2
    exit 1
  fi
done

mkdir -p "$DEST/transformer" "$DEST/vae"

HF_HUB_DISABLE_XET=1 hf download kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision "$MODEL_REVISION" \
  --exclude 'transformer/diffusion_pytorch_model.safetensors' \
  --local-dir "$DEST"

aria2c -x16 -s48 -k1M -c \
  --file-allocation=none \
  --auto-file-renaming=false \
  --max-tries=0 \
  --retry-wait=2 \
  --connect-timeout=15 \
  --timeout=30 \
  --summary-interval=30 \
  --console-log-level=warn \
  --dir="$DEST/transformer" \
  --out=diffusion_pytorch_model.safetensors \
  "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/$MODEL_REVISION/transformer/diffusion_pytorch_model.safetensors?download=true" \
  "https://hf-mirror.com/kandinskylab/Kandinsky-ImageSR-2.0/resolve/$MODEL_REVISION/transformer/diffusion_pytorch_model.safetensors?download=true" \
  'https://modelscope.cn/models/kandinskylab/Kandinsky-ImageSR-2.0/resolve/master/transformer/diffusion_pytorch_model.safetensors?download=true'

ACTUAL_SHA256="$(shasum -a 256 "$WEIGHTS" | awk '{print $1}')"
if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
  echo "SHA-256 mismatch for $WEIGHTS" >&2
  echo "expected: $EXPECTED_SHA256" >&2
  echo "actual:   $ACTUAL_SHA256" >&2
  QUARANTINE="$WEIGHTS.sha256-mismatch-$(date +%Y%m%d-%H%M%S)"
  mv "$WEIGHTS" "$QUARANTINE"
  echo "Moved the invalid file to $QUARANTINE" >&2
  exit 1
fi

echo "Kandinsky ImageSR BF16 weights verified: $WEIGHTS"
