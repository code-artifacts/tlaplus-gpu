#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
build=$(realpath -- "${1:?Usage: bash tools/run_new_legacy64_benchmark.sh BUILD_LIB_DIR [OUTPUT_DIR]}")
run_root=$(realpath -m -- "${2:-$(mktemp -d "${TMPDIR:-/tmp}/tlc-identity-benchmark.XXXXXXXX")}")
jar="$build/tla2tools.jar"
library="$build/libtlc_gpu_checked_semantic.so"
mkdir -p -- "$run_root"
printf 'Logs: %s\n' "$run_root"

export TZ=Asia/Shanghai
export LC_ALL=C
while IFS= read -r variable; do
    case "$variable" in
        TLC_*|CUDA_*|LD_LIBRARY_PATH|JAVA_TOOL_OPTIONS|JDK_JAVA_OPTIONS|_JAVA_OPTIONS) unset "$variable" ;;
    esac
done < <(compgen -e)
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$build:/usr/local/cuda/lib64"
[[ $(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader) == 'NVIDIA L20' ]]
mkdir -p -- "$repo/states/formal-legacy64"
exec 9>"$repo/states/formal-legacy64/gpu0.lock"
flock 9
[[ -z $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]] || {
    printf 'An existing CUDA process is using GPU 0\n' >&2
    exit 1
}

sha256sum "$jar" "$library" "$repo/"{TwoPhase.tla,TwoPhase.cfg,TCommit.tla,MCPaxos.tla,MCPaxos.cfg,Paxos.tla,Voting.tla,Consensus.tla,TLAPS.tla} >"$run_root/inputs.sha256"
nvidia-smi -i 0 --query-gpu=name,uuid,driver_version --format=csv >"$run_root/gpu.csv"
/usr/bin/java -version >"$run_root/java.txt" 2>&1
common=(
    -Xms512m -Xmx32g -XX:+UseParallelGC
    "-Djava.library.path=$build"
    -Dtlc2.TLCGlobals.useGPU=true
    -Dtlc.gpu.generic.force=true
    -Dtlc.gpu.generic.execution.profile=checked-auto
    -Dtlc.gpu.checked.semantic.backend=unified
    -Dtlc.gpu.checked.visited.resume=true
    -Dtlc.gpu.checked.fingerprint.traversal=cursor
    -Dtlc.gpu.generic.execution.report=true
    -Dtlc.gpu.checked.performance.report=false
    -Dtlc.gpu.checked.visited.layout.report=true
    -Dtlc.gpu.generic.frontier=gpu-segmented
    -Dtlc.gpu.generic.drain=false
    -Dtlc.gpu.generic.gc.enabled=false
    -Dtlc.gpu.generic.batch.states=65536
    -Dtlc.gpu.generic.max.states=131072
    -Dtlc.gpu.generic.frontier.segment.max.states=131072
    -Dtlc.gpu.generic.gpu.segment.accepted.max.states=524288
    -Dtlc.gpu.generic.gpu.segment.output.max.states=131072
    -Dtlc.gpu.generic.gpu.segment.output.heap.words=33554432
    -Dtlc.gpu.generic.gpu.segment.share.capacity=1048576
    -Dtlc.gpu.generic.gpu.segment.java.batch.bytes=134217728
    -Dtlc.gpu.generic.stack.bytes=98304
    -Dtlc.gpu.generic.heap.extra.words=536870912
    -Dtlc.gpu.checked.edge.max.states=2097152
    -Dtlc.gpu.generic.gpu.segment.generation.max.states=0
    -Dtlc.gpu.checked.next.layout=auto
    -Dtlc.gpu.checked.generation.adaptive=true
)
printf 'model\ttrial\tidentity\tTLC Finished in\n' >"$run_root/timings.tsv"
for trial in 1 2 3; do
    order=(legacy64 new-legacy64)
    if [[ $trial == 2 ]]; then order=(new-legacy64 legacy64); fi
    for model in TwoPhase MCPaxos; do
        hash_capacity=268435456
        if [[ $model == TwoPhase ]]; then hash_capacity=536870912; fi
        for identity in "${order[@]}"; do
            out="$run_root/$model-$trial-$identity"
            mkdir -- "$out"
            sha256sum --check --strict --status "$run_root/inputs.sha256"
            command=(/usr/bin/java "${common[@]}" "-Dtlc.gpu.checked.identity=$identity"
                "-Dtlc.gpu.generic.hash.capacity=$hash_capacity" "-Djava.io.tmpdir=$out"
                "-Xlog:library=debug:file=$out/library.log" -jar "$jar"
                -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0
                -metadir "$out/states" -config "$repo/$model.cfg" -modelcheck "$repo/$model.tla")
            {
                printf 'cd %q && \\\n' "$out"
                printf '%q ' env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "${command[@]}"
                printf '\n'
            } >"$out/command.sh"
            printf '%s %s\n' "$(date -Is)" "$out"
            (cd "$out" && "${command[@]}") >"$out/run.log" 2>&1
            grep -Fq "identityMode=$identity" "$out/run.log"
            grep -Fq 'enabled=state invariants, deadlock checking' "$out/run.log"
            grep -Fq 'GPU visited: resumable probe enabled' "$out/run.log"
            grep -Fq "Loaded library $library" "$out/library.log"
            grep -Fq 'Model checking completed. No error has been found.' "$out/run.log"
            grep -E '^[0-9]+ states generated, [0-9]+ distinct states found, 0 states left on queue\.$' "$out/run.log" >"$out/totals.txt"
            if grep -Eq '^VISITED_PROBE|^INV_CALL|^NORMALIZED_FUSED_EVENT' "$out/run.log"; then
                printf 'Unexpected diagnostic counters in %s/run.log\n' "$out" >&2
                exit 1
            fi
            sed -nE 's/^GPU progress:.*depth=([0-9]+), frontier=([0-9]+), generated=([0-9]+), distinct=([0-9]+),.*/\1\t\2\t\3\t\4/p' "$out/run.log" >"$out/layers.tsv"
            test -s "$out/layers.tsv"
            if ! cmp -s -- "$run_root/$model-1-legacy64/layers.tsv" "$out/layers.tsv" ||
                    ! cmp -s -- "$run_root/$model-1-legacy64/totals.txt" "$out/totals.txt"; then
                printf 'Layer counts differ for %s. See %s/layers.tsv\n' "$model" "$out" >&2
                exit 1
            fi
            finished=$(sed -n 's/^Finished in \(.*\) at (.*/\1/p' "$out/run.log")
            test -n "$finished"
            printf '%s\t%s\t%s\t%s\n' "$model" "$trial" "$identity" "$finished" >>"$run_root/timings.tsv"
        done
    done
done
