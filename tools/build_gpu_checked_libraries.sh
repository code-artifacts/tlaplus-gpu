#!/bin/bash
set -euo pipefail

# Never overwrite the legacy library or use one filename for both checked kernels.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-host}
nvcc=${NVCC:-/usr/local/cuda-12.4/bin/nvcc}
java_home=${JAVA_HOME:-/usr/local/jdk/jdk-12}
case "$mode" in
    host) backends=(host) ;;
    semantic) backends=(semantic) ;;
    all) backends=(host semantic) ;;
    *) printf 'Usage: bash tools/build_gpu_checked_libraries.sh [host|semantic|all]\n' >&2; exit 2 ;;
esac

temporary=''
trap 'if [[ -n "$temporary" ]]; then rm -f -- "$temporary"; fi' EXIT
for backend in "${backends[@]}"; do
    source=GPUCheckedHostTla.cu
    command=("$nvcc" -O3 -std=c++17 -Xcompiler -fPIC -shared
        -I"$java_home/include" -I"$java_home/include/linux")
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
