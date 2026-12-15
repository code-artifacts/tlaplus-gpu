#!/usr/bin/env bash
set -euo pipefail

# Build in isolation: Ant regenerates the parser and cleans its working directories.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if (( $# < 1 || $# > 2 )) || [[ $# == 2 && $2 != --fast-new-legacy64 ]]; then
    echo "Usage: $0 NEW_PACKAGE_DIRECTORY [--fast-new-legacy64]" >&2
    exit 2
fi
output=$(realpath -m -- "$1")
if [[ ${2-} == --fast-new-legacy64 ]]; then
    export TLC_BUILD_RUST_IR=1 TLC_VERIFY_RUST_IR=0
    "${RUSTC:-rustc}" --version
fi
if [[ -e $output || -L $output ]]; then
    echo "Destination already exists: $output" >&2; exit 1
fi
mkdir -p -- "$(dirname -- "$output")"
work=$(mktemp -d -- "$(dirname -- "$output")/.tlc-gpu-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
project="$repo/tlatools/org.lamport.tlatools"
mkdir "$work/project" "$work/package" "$work/package/lib"
cp -a -- "$project"/{src,lib,javacc,doc,customBuild.xml,project.properties} "$work/project/"
(cd -- "$work/project" && ant -Dnoclean=true -f customBuild.xml compile dist)
cp -- "$work/project/dist/tla2tools.jar" "$work/package/lib/"
TLC_CUDA_ARCH='' bash "$repo/tools/build_gpu_checked_libraries.sh" semantic "$work/package/lib/libtlc_gpu_checked_semantic.so"
cp -p -- "$repo"/tlc-gpu-l20/{tlc-gpu,l20.args,LICENSE} "$work/package/"
files=(lib/tla2tools.jar lib/libtlc_gpu_checked_semantic.so)
if [[ ${2-} == --fast-new-legacy64 ]]; then
    mv -- "$work/package/tlc-gpu" "$work/package/tlc-gpu-reference"
    install -m755 "$repo/tools/tlc-gpu-visited-coalesce.sh" "$work/package/tlc-gpu"
    cp -- "$repo/tools/fast-new-legacy64.md" "$work/package/README.md"
    sed -i 's/^-Dtlc\.gpu\.checked\.identity=legacy64$/-Dtlc.gpu.checked.identity=new-legacy64/' "$work/package/l20.args"
    grep -Fx -- '-Dtlc.gpu.checked.identity=new-legacy64' "$work/package/l20.args"
    printf '%s\n' '-Dtlc.gpu.checked.finite.domain=true' >> "$work/package/l20.args"
    jar tf "$work/package/lib/tla2tools.jar" | grep -Fx 'tlc2/tool/gpu/GpuFiniteStateDomain.class'
    nm -D --defined-only "$work/package/lib/libtlc_gpu_checked_semantic.so" > "$work/symbols"
    grep -w tlc_plan_pair_members "$work/symbols"
    grep -w Java_tlc2_tool_gpu_GPUCheckedKernel_finiteStateDomainConfigure "$work/symbols"
    files+=(tlc-gpu tlc-gpu-reference l20.args)
else
    cp -p -- "$repo/tlc-gpu-l20/README.md" "$work/package/"
fi
(cd -- "$work/package" && sha256sum "${files[@]}" > SHA256SUMS)
mv -Tn -- "$work/package" "$output"
test ! -e "$work/package"
printf 'Built L20 package %s\n' "$output"
