#!/usr/bin/env bash
# Downloads the build dependencies into deps/: ONNX Runtime (macOS arm64 release, with the
# CoreML execution provider) and the libobs headers of the OBS version you build against.
set -euo pipefail
cd "$(dirname "$0")/.."
ORT_VERSION="${ORT_VERSION:-1.32.0}"
OBS_VERSION="${OBS_VERSION:-33.0.3}"
mkdir -p deps

if [ ! -d "deps/onnxruntime-osx-arm64-${ORT_VERSION}" ]; then
  echo "==> ONNX Runtime ${ORT_VERSION}"
  curl -fL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-osx-arm64-${ORT_VERSION}.tgz" \
    | tar xz -C deps
fi

if [ ! -d "deps/obs-studio-${OBS_VERSION}/libobs" ]; then
  echo "==> libobs headers ${OBS_VERSION}"
  tmp="$(mktemp -d)"
  git clone -q --depth 1 --branch "${OBS_VERSION}" --filter=blob:none --sparse \
    https://github.com/obsproject/obs-studio.git "$tmp/obs-studio"
  git -C "$tmp/obs-studio" sparse-checkout set libobs
  mkdir -p "deps/obs-studio-${OBS_VERSION}"
  cp -R "$tmp/obs-studio/libobs" "deps/obs-studio-${OBS_VERSION}/"
  rm -rf "$tmp"
fi

if ! brew list simde >/dev/null 2>&1; then
  echo "==> SIMDe (header-only, needed by the libobs headers on ARM)"
  brew install simde
fi
echo "Done. Now: cmake -B build && cmake --build build && cmake --install build"
