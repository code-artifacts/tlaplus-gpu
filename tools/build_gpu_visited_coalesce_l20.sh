#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=$(realpath -m -- "${1:?Usage: build_gpu_visited_coalesce_l20.sh NEW_DIRECTORY}")
base="$repo/dist/rust-l20"
(cd "$base" && sha256sum -c SHA256SUMS)
mkdir -- "$out"
mkdir -- "$out/lib"
cp -p -- "$base"/{l20.args,README.md,LICENSE} "$out/"
cp -p -- "$base/tlc-gpu" "$out/tlc-gpu-reference"
cp -p -- "$base/lib/tla2tools.jar" "$out/lib/"
install -m 755 -- "$repo/tools/tlc-gpu-visited-coalesce.sh" "$out/tlc-gpu"
# This candidate is CUDA-host-only and introduces no JNI or Java ABI changes.
# Use the exact reference JAR, preserving all model/checking behavior and CLI defaults.
TLC_BUILD_RUST_IR=1 TLC_VERIFY_RUST_IR=0 TLC_CUDA_ARCH='' \
    bash "$repo/tools/build_gpu_checked_libraries.sh" semantic "$out/lib/libtlc_gpu_checked_semantic.so"
(cd "$out" && sha256sum lib/{tla2tools.jar,libtlc_gpu_checked_semantic.so} >SHA256SUMS)
