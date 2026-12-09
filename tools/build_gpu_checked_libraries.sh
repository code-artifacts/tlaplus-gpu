#!/usr/bin/env bash
set -euo pipefail

# Build the unified JNI library. The historical GENERIC library uses GPUGenericTla.cu.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "${1:-semantic}" in
    semantic|all) ;;
    *) echo "Usage: $0 [semantic] [output-library]" >&2; exit 2 ;;
esac
target=${2:-$repo/libtlc_gpu_checked_semantic.so}
java_home=${JAVA_HOME:-$(dirname -- "$(dirname -- "$(readlink -f -- "$(command -v javac)")")")}
temporary=$(mktemp -- "$(dirname -- "$target")/.unified.XXXXXXXX.so")
trap 'rm -f -- "$temporary"' EXIT
arch=(-gencode arch=compute_60,code=sm_89)
if [[ -n ${TLC_CUDA_ARCH:-} ]]; then arch=(-arch="$TLC_CUDA_ARCH"); fi
"${NVCC:-nvcc}" -O3 "${arch[@]}" -std=c++17 -Xcompiler -fPIC -shared --split-compile 8 \
    -I"$java_home/include" -I"$java_home/include/linux" \
    "$repo/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu" -o "$temporary"
chmod 755 "$temporary"
mv -fT -- "$temporary" "$target"
