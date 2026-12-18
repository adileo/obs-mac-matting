#!/usr/bin/env bash
# Downloads the matting models to the folder the plugin reads: Robust Video Matting
# (GPL-3.0) and Background Matting V2 (MIT), both by Peter Lin et al. The "Download model"
# button in the filter does the same thing, one model at a time.
set -euo pipefail
DEST="$HOME/Library/Application Support/obs-mac-matting/models"
url_for() {
  case "$1" in
    bgmv2_*) echo "https://github.com/adileo/obs-mac-matting/releases/download/models-v1/$1" ;;
    onnx_*) echo "https://github.com/PeterL1n/BackgroundMattingV2/releases/download/v1.0.0/$1" ;;
    *) echo "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/$1" ;;
  esac
}
mkdir -p "$DEST"
for m in "${@:-rvm_resnet50_fp32.onnx rvm_mobilenetv3_fp32.onnx bgmv2_mobilenetv2_hd_base.onnx bgmv2_mobilenetv2_hd_refine.onnx}"; do
  for f in $m; do
    [ -f "$DEST/$f" ] && { echo "already there: $f"; continue; }
    echo "==> $f"
    curl -fL -o "$DEST/$f.part" "$(url_for "$f")" && mv "$DEST/$f.part" "$DEST/$f"
  done
done
