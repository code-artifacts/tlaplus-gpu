#!/usr/bin/env bash
set -euo pipefail

# Build in isolation: Ant regenerates the parser and cleans its working directories.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
output=$(realpath -m -- "${1:?Usage: build_gpu_l20.sh NEW_PACKAGE_DIRECTORY}")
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
cp -p -- "$repo"/tlc-gpu-l20/{tlc-gpu,l20.args,README.md,LICENSE} "$work/package/"
(cd -- "$work/package" && sha256sum lib/tla2tools.jar lib/libtlc_gpu_checked_semantic.so > SHA256SUMS)
mv -Tn -- "$work/package" "$output"
test ! -e "$work/package"
printf 'Built L20 package %s\n' "$output"
