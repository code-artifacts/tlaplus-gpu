#!/bin/bash
set -euo pipefail

# Never overwrite the legacy library or use one filename for both checked kernels.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-host}
nvcc=${NVCC:-nvcc}
java_home=${JAVA_HOME:-}
case "$mode" in
    host) backends=(host) ;;
    semantic) backends=(semantic) ;;
    all) backends=(host semantic) ;;
    *) printf 'Usage: bash tools/build_gpu_checked_libraries.sh [host|semantic|all]\n' >&2; exit 2 ;;
esac

if [[ -z "$java_home" ]]; then
    if ! javac=$(command -v javac); then
        printf 'Set JAVA_HOME or install a JDK with javac on PATH.\n' >&2
        exit 1
    fi
    java_home=$(dirname -- "$(dirname -- "$(readlink -f -- "$javac")")")
fi
if [[ ! -r "$java_home/include/jni.h" || ! -r "$java_home/include/linux/jni_md.h" ]]; then
    printf 'JNI headers were not found under %s.\n' "$java_home" >&2
    exit 1
fi

temporary=''
trap 'if [[ -n "$temporary" ]]; then rm -f -- "$temporary"; fi' EXIT
for backend in "${backends[@]}"; do
    source=GPUCheckedHostTla.cu
    command=("$nvcc" -O3 -std=c++17 -Xcompiler -fPIC -shared
        -I"$java_home/include" -I"$java_home/include/linux")
    if [[ -n "${TLC_CUDA_ARCH:-}" ]]; then
        command+=("-arch=$TLC_CUDA_ARCH")
    fi
    if [[ "$backend" == host ]]; then
        command+=(-Xlinker "--version-script=$repo/tools/gpu_checked_host.exports")
    fi
    if [[ "$backend" == semantic ]]; then source=GPUCheckedTla.cu; fi
    target="$repo/libtlc_gpu_checked_${backend}.so"
    temporary=$(mktemp "$repo/.libtlc_gpu_checked_${backend}.XXXXXX.so")
    command+=(-o "$temporary" "$repo/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/$source")
    "${command[@]}"
    chmod 755 "$temporary"
    mv -f -- "$temporary" "$target"
    temporary=''
    sha256sum "$target"
done
