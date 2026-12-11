#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
build=$(realpath -- "${1:?Usage: bash tools/run_new_legacy64_benchmark.sh BASELINE_LIB_DIR [OUTPUT_DIR] [CANDIDATE_LIB_DIR] [PAIRS]}")
run_root=$(realpath -m -- "${2:-$(mktemp -d "${TMPDIR:-/tmp}/tlc-identity-benchmark.XXXXXXXX")}")
candidate=
if [[ -n ${3:-} ]]; then candidate=$(realpath -- "$3"); fi
pairs=${4:-3}
[[ $pairs =~ ^[1-9][0-9]*$ ]]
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
    printf 'Waiting for existing CUDA work on GPU 0\n' >&2
    while [[ -n $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 10; done
}

libraries=("$build/"{tla2tools.jar,libtlc_gpu_checked_semantic.so})
if [[ -n $candidate ]]; then libraries+=("$candidate/"{tla2tools.jar,libtlc_gpu_checked_semantic.so}); fi
sha256sum "${libraries[@]}" "$repo/"{TwoPhase.tla,TwoPhase.cfg,TwoPhaseRM7.cfg,TCommit.tla,MCPaxos.tla,MCPaxos.cfg,Paxos.tla,Voting.tla,Consensus.tla,TLAPS.tla} >"$run_root/inputs.sha256"
nvidia-smi -i 0 --query-gpu=name,uuid,driver_version --format=csv >"$run_root/gpu.csv"
/usr/bin/java -version >"$run_root/java.txt" 2>&1
common=(
    -Xms512m -Xmx32g -XX:+UseParallelGC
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
printf 'model\ttrial\tarm\twall_s\tgenerated\tdistinct\tdepth\texpanded\tTLC Finished in\n' >"$run_root/timings.tsv"
run_model() {
    local model=$1 config=$2 trial=$3 arm=$4 lib=$5 identity=$6 hash_capacity=$7
    shift 7
    local out="$run_root/$model-$trial-$arm" jar="$lib/tla2tools.jar" library="$lib/libtlc_gpu_checked_semantic.so"
    local finished wall depth generated distinct expanded
    mkdir -- "$out"
    sha256sum --check --strict --status "$run_root/inputs.sha256"
    local -a command=(/usr/bin/java "${common[@]}" "-Djava.library.path=$lib"
        "-Dtlc.gpu.checked.identity=$identity" "-Dtlc.gpu.generic.hash.capacity=$hash_capacity"
        "$@" "-Djava.io.tmpdir=$out" "-Xlog:library=debug:file=$out/library.log" -jar "$jar"
        -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0
        -metadir "$out/states" -config "$repo/$config" -modelcheck "$repo/$model.tla")
    local -a env_args=(env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "LD_LIBRARY_PATH=$lib:/usr/local/cuda/lib64")
    {
        printf 'cd %q && ' "$out"
        printf '%q ' "${env_args[@]}" "${command[@]}"
        printf '\n'
    } >"$out/command.sh"
    printf '%s %s\n' "$(date -Is)" "$out"
    (cd "$out" && /usr/bin/time -f '%e' -o wall.txt "${env_args[@]}" "${command[@]}") >"$out/run.log" 2>&1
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
    sed -nE 's/^GPU progress:.*depth=([0-9]+), frontier=([0-9]+), generated=([0-9]+), distinct=([0-9]+),.*/\1\t\2\t\3\t\4/p'         "$out/run.log" >"$out/layers.tsv"
    test -s "$out/layers.tsv"
    depth=$(tail -n1 "$out/layers.tsv" | cut -f1)
    read -r generated _ _ distinct _ <"$out/totals.txt"
    # Completed safety BFS with no queue remainder expanded every admitted state.
    expanded=$distinct
    finished=$(sed -n 's/^Finished in \(.*\) at (.*/\1/p' "$out/run.log")
    wall=$(cat "$out/wall.txt")
    test -n "$finished"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n'         "$model" "$trial" "$arm" "$wall" "$generated" "$distinct" "$depth" "$expanded" "$finished" >>"$run_root/timings.tsv"
}

if [[ -n $candidate ]]; then
    for arm in before after; do
        lib=$build
        if [[ $arm == after ]]; then lib=$candidate; fi
        run_model TwoPhase TwoPhaseRM7.cfg warmup "$arm" "$lib" new-legacy64 1048576             -Dtlc.gpu.generic.heap.extra.words=33554432
    done
fi

for ((trial=1; trial<=pairs; trial++)); do
    order=(legacy64 new-legacy64)
    if [[ -n $candidate ]]; then order=(before after); fi
    if (( trial % 2 == 0 )); then order=("${order[1]}" "${order[0]}"); fi
    for model in MCPaxos TwoPhase; do
        hash_capacity=268435456
        if [[ $model == TwoPhase ]]; then hash_capacity=536870912; fi
        for arm in "${order[@]}"; do
            lib=$build
            identity=$arm
            if [[ -n $candidate ]]; then
                identity=new-legacy64
                if [[ $arm == after ]]; then lib=$candidate; fi
            fi
            run_model "$model" "$model.cfg" "$trial" "$arm" "$lib" "$identity" "$hash_capacity"
        done
        if [[ -n $candidate ]]; then
            a="$run_root/$model-$trial-before"
            b="$run_root/$model-$trial-after"
        else
            a="$run_root/$model-1-legacy64"
            b="$run_root/$model-$trial-new-legacy64"
        fi
        if ! cmp -s -- "$a/layers.tsv" "$b/layers.tsv" || ! cmp -s -- "$a/totals.txt" "$b/totals.txt"; then
            diff -u "$a/layers.tsv" "$b/layers.tsv" >"$b/layer-count-diff.txt" || true
            printf 'Layer or total counts differ for %s trial %s. Logs: %s %s\n' "$model" "$trial" "$a" "$b" >&2
            if [[ -z $candidate ]]; then exit 1; fi
        fi
    done
done
