#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
task_jdk=${JAVA_HOME:-/usr/local/jdk/jdk-12}
target="$repo/tlatools/org.lamport.tlatools/dist/tla2tools.jar"
temporary=$(mktemp -d "$repo/.safety-jar.XXXXXX")
trap 'rm -rf -- "$temporary"' EXIT
mkdir "$temporary/classes"
"$task_jdk/bin/javac" -source 8 -target 8 -cp "$target" -d "$temporary/classes" \
  "$repo/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuFiniteSafetyTlaSuccessorCompiler.java"
cp -- "$target" "$temporary/tla2tools.jar"
entries=()
while IFS= read -r path; do
  entries+=(-C "$temporary/classes" "$path")
done < <(cd "$temporary/classes" && rg --files tlc2/tool/gpu -g 'GpuFiniteSafetyTlaSuccessorCompiler*.class')
if (( ${#entries[@]} == 0 )); then
  printf 'No safety compiler classes were produced\n' >&2
  exit 1
fi
"$task_jdk/bin/jar" uf "$temporary/tla2tools.jar" "${entries[@]}"
mv -f -- "$temporary/tla2tools.jar" "$target"
sha256sum "$target"
