#!/bin/bash
set -euo pipefail

# Run each mode in a fresh JVM and output directory. Validation I/O is opt-in.
semantic_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
semantic_mode=${1:-all}
semantic_output=${2:-/tmp/tlc_semantic_compare_$(date +%Y%m%d_%H%M%S)}
semantic_java=${TLC_JAVA:-${JAVA_HOME:+$JAVA_HOME/bin/}java}
semantic_config=${TLC_CONFIG:-$semantic_repo/experiment/simple/KVStore/MCKVsnap.cfg}
semantic_model=${TLC_MODEL:-$semantic_repo/experiment/simple/KVStore/MCKVsnap.tla}

case "$semantic_mode" in
    all) semantic_modes=(cpu host gpu unified) ;;
    cpu|host|gpu|unified) semantic_modes=("$semantic_mode") ;;
    *) printf 'Usage: bash tools/validate_gpu_semantic.sh [all|cpu|host|gpu|unified] [output-directory]\n' >&2; exit 2 ;;
esac

for semantic_run in "${semantic_modes[@]}"; do
    semantic_directory="$semantic_output/$semantic_run"
    mkdir -p "$semantic_directory"
    if [[ -e "$semantic_directory/run.log" || -e "$semantic_directory/layers" ]]; then
        printf 'Refusing to append to an existing run: %s\n' "$semantic_directory" >&2
        exit 2
    fi
    semantic_options=(
        -Xms2g -Xmx16g -XX:+UseParallelGC
        "-Djava.library.path=$semantic_repo"
        "-Dtlc.validation.dump.dir=$semantic_directory/layers"
        -Dtlc.validation.dump.format=fingerprints
        "-Dtlc.validation.mode=$semantic_run"
    )
    if [[ "$semantic_run" != cpu ]]; then
        semantic_options+=(
            -Dtlc2.TLCGlobals.useGPU=true
            -Dtlc.gpu.generic.force=true
            -Dtlc.gpu.generic.execution.profile=checked-auto
            -Dtlc.gpu.generic.execution.report=true
            -Dtlc.gpu.generic.frontier=gpu-segmented
            -Dtlc.gpu.generic.drain=false
            -Dtlc.gpu.generic.gc.enabled=false
            -Dtlc.gpu.generic.batch.states=65536
            -Dtlc.gpu.generic.frontier.segment.max.states=65536
            -Dtlc.gpu.generic.gpu.segment.accepted.max.states=262144
            -Dtlc.gpu.generic.gpu.segment.output.max.states=65536
            -Dtlc.gpu.generic.gpu.segment.output.heap.words=4194304
            -Dtlc.gpu.generic.gpu.segment.share.capacity=262144
            -Dtlc.gpu.generic.stack.bytes=65536
            -Dtlc.gpu.generic.max.states=65536
            -Dtlc.gpu.generic.hash.capacity=1048576
            -Dtlc.gpu.generic.heap.extra.words=33554432
            -Dtlc.gpu.checked.edge.max.states=262144
            -Dtlc.gpu.checked.invariant.cache.entries=32768
            -Dtlc.gpu.checked.live.direct=true
            -Dtlc.gpu.checked.live.gpu.trim=true
        )
        semantic_options+=("-Dtlc.gpu.checked.semantic.backend=$semantic_run")
    else
        semantic_options+=(-Dtlc2.TLCGlobals.useGPU=false)
    fi
    semantic_command=("$semantic_java" "${semantic_options[@]}"
        -jar "$semantic_repo/tlatools/org.lamport.tlatools/dist/tla2tools.jar"
        -deadlock -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0
        -metadir "$semantic_directory/states"
        -config "$semantic_config" -modelcheck "$semantic_model")
    printf '%q ' "${semantic_command[@]}" > "$semantic_directory/command.txt"
    printf '\n' >> "$semantic_directory/command.txt"
    semantic_artifacts=("$semantic_repo/tlatools/org.lamport.tlatools/dist/tla2tools.jar"
        "$semantic_config" "$semantic_model")
    case "$semantic_run" in
        host) semantic_artifacts+=("$semantic_repo/libtlc_gpu_checked_host.so") ;;
        gpu|unified) semantic_artifacts+=("$semantic_repo/libtlc_gpu_checked_semantic.so") ;;
    esac
    sha256sum "${semantic_artifacts[@]}" > "$semantic_directory/artifacts.sha256"
    LD_LIBRARY_PATH="$semantic_repo${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "${semantic_command[@]}" 2>&1 | tee "$semantic_directory/run.log"
done

if [[ "$semantic_mode" == all ]]; then
    python3 "$semantic_repo/tools/compare_gpu_semantic_layers.py" \
        "$semantic_output/cpu" "$semantic_output/host" "$semantic_output/gpu" "$semantic_output/unified" \
        | tee "$semantic_output/comparison.txt"
fi
