#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export LC_ALL=C
build=$(realpath -- "${1:?Usage: run_new_legacy64_validation.sh BUILD_DIRECTORY [OUTPUT_DIRECTORY]}")
out=$(realpath -m -- "${2:-$(mktemp -d "$repo/states/new-legacy64-check.XXXXXXXX")}")
models="$repo/gpu_generic_tests/new_legacy64"
mkdir -p "$out/classes"
printf 'Logs %s\n' "$out"
while IFS= read -r variable; do
    case "$variable" in
        TLC_*|CUDA_*|LD_LIBRARY_PATH|JAVA_TOOL_OPTIONS|JDK_JAVA_OPTIONS|_JAVA_OPTIONS) unset "$variable" ;;
    esac
done < <(compgen -e)
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$build:/usr/local/cuda/lib64"
jar="$build/tla2tools.jar"
cd "$repo"
sha256sum "$jar" "$build/libtlc_gpu_checked_semantic.so" >"$out/build.sha256"

javac --release 11 -cp "$jar" -d "$out/classes" \
    "$repo/tools/"{GpuNewLegacy64Checks,GpuLegacy64Checks,GpuCurrentFrontierOracle,GpuModelWorkloadProbe}.java
gpu=(
    "-Djava.library.path=$build"
    -Dtlc2.TLCGlobals.useGPU=true
    -Dtlc.gpu.generic.force=true
    -Dtlc.gpu.generic.execution.profile=checked-auto
    -Dtlc.gpu.checked.semantic.backend=unified
    -Dtlc.gpu.checked.visited.resume=true
    -Dtlc.gpu.checked.visited.layout.report=true
    -Dtlc.gpu.generic.frontier=gpu-segmented
    -Dtlc.gpu.generic.heap.extra.words=4194304
    -Dtlc.gpu.generic.max.states=1024
    -Dtlc.gpu.generic.batch.states=1024
    -Dtlc.gpu.generic.frontier.segment.max.states=1024
    -Dtlc.gpu.generic.gpu.segment.accepted.max.states=4096
    -Dtlc.gpu.generic.gpu.segment.output.max.states=1024
    -Dtlc.gpu.generic.gpu.segment.output.heap.words=1048576
    -Dtlc.gpu.generic.gpu.segment.share.capacity=65536
    -Dtlc.gpu.generic.stack.bytes=98304
    -Dtlc.gpu.generic.hash.capacity=2048
)
witnesses=(LegacyWitness FunctionWitness RecordWitness SetWitness LayoutWitness NestedWitness LegacyStateMerge)
for mode in legacy64 new-legacy64; do
    cmd=(java "${gpu[@]}" "-Dtlc.gpu.checked.identity=$mode" -cp "$out/classes:$jar" tlc2.tool.gpu.GpuNewLegacy64Checks)
    if [[ $mode == new-legacy64 ]]; then
        "${cmd[@]}" >"$out/identity.log" 2>&1
    fi
    for witness in "${witnesses[@]}"; do
        "${cmd[@]}" "$models/$witness.tla" >"$out/$witness-$mode-keys.log" 2>&1
    done
done

for witness in "${witnesses[@]}" RecordValueWitness; do
    for mode in cpu legacy64 new-legacy64; do
        options=(-Dtlc2.TLCGlobals.useGPU=false)
        if [[ $mode != cpu ]]; then options=("${gpu[@]}" "-Dtlc.gpu.checked.identity=$mode"); fi
        run="$out/$witness-$mode"
        mkdir -p "$run"
        cmd=(java "${options[@]}" "-Djava.io.tmpdir=$run" "-Xlog:library=debug:file=$run/library.log"
            -jar "$jar" -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0
            -metadir "$run/states" -config "$models/Witness.cfg" -modelcheck "$models/$witness.tla")
        printf '%q ' env CUDA_VISIBLE_DEVICES=0 "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "${cmd[@]}" >"$run/command.sh"
        printf '\n' >>"$run/command.sh"
        status=0
        (cd "$run" && "${cmd[@]}") >"$run/run.log" 2>&1 || status=$?
        printf '%s\n' "$status" >"$run/exit-code"
        case "$mode:$witness" in
            cpu:*)
                [[ $status == 12 ]]
                grep -Eq 'Invariant FirstOnly is violated' "$run/run.log" ;;
            legacy64:*)
                [[ $status == 0 ]]
                grep -Eq '2 states generated, 1 distinct states found, 0 states left on queue' "$run/run.log" ;;
            new-legacy64:*)
                [[ $status != 0 ]]
                grep -Eq 'checked GPU invariant 0 is violated' "$run/run.log"
                java -cp "$out/classes:$jar" tlc2.tool.gpu.GpuNewLegacy64Checks \
                    "$models/$witness.tla" "$run/run.log" >"$run/counterexample.log" 2>&1 ;;
        esac
        if [[ $mode != cpu ]]; then
            grep -Fq "Loaded library $build/libtlc_gpu_checked_semantic.so" "$run/library.log"
            grep -Fq "identityMode=$mode" "$run/run.log"
            grep -Fq 'GPU visited: resumable probe enabled' "$run/run.log"
        fi
        printf '%s %s exit=%s\n' "$witness" "$mode" "$status"
    done
done

run_case() {
    local label=$1 expected=$2 model=$3 config=$4
    shift 4
    local run="$out/$label" status=0
    mkdir -- "$run"
    local -a cmd=(java "$@" "-Djava.io.tmpdir=$run" "-Xlog:library=debug:file=$run/library.log"
        "-Dtlc.validation.dump.dir=$run/layers" -jar "$jar"
        -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0
        -metadir "$run/states" -config "$config" -modelcheck "$model")
    {
        printf 'cd %q && \\\n' "$run"
        printf '%q ' env CUDA_VISIBLE_DEVICES=0 "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "${cmd[@]}"
        printf '\n'
    } >"$run/command.sh"
    (cd "$run" && "${cmd[@]}") >"$run/run.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$run/exit-code"
    if [[ $expected == 0 ]]; then
        [[ $status == 0 ]]
    else
        [[ $status != 0 ]]
    fi
}

compare_layers() {
    local cpu=$1 device=$2 layer
    local -a cpu_layers=("$cpu"/layer-*.states) device_layers=("$device"/layer-*.states)
    test -s "${cpu_layers[0]}"
    [[ ${#cpu_layers[@]} == "${#device_layers[@]}" ]]
    for layer in "${cpu_layers[@]}"; do
        test -s "$device/${layer##*/}"
        diff -q <(LC_ALL=C sort "$layer") <(LC_ALL=C sort "$device/${layer##*/}")
    done
}

equal_set="$models/EqualSetRepresentations"
run_case EqualSet-cpu 0 "$equal_set.tla" "$equal_set.cfg" -Dtlc2.TLCGlobals.useGPU=false
for resume in false true; do
    run_case "EqualSet-resume-$resume" 0 "$equal_set.tla" "$equal_set.cfg" "${gpu[@]}" \
        -Dtlc.gpu.checked.identity=new-legacy64 "-Dtlc.gpu.checked.visited.resume=$resume"
    compare_layers "$out/EqualSet-cpu/layers" "$out/EqualSet-resume-$resume/layers"
done
for arm in cpu resume-false resume-true; do
    grep -Fq '2 states generated, 1 distinct states found, 0 states left on queue.' "$out/EqualSet-$arm/run.log"
done
printf 'PASS equal interval and enum set with and without resumable probing\n'

integer_set="$models/NarrowIntegerSetFunction"
run_case NarrowIntegerSet-cpu 0 "$integer_set.tla" "$integer_set.cfg" -Dtlc2.TLCGlobals.useGPU=false
for resume in false true; do
    label="NarrowIntegerSet-resume-$resume"
    run_case "$label" 0 "$integer_set.tla" "$integer_set.cfg" "${gpu[@]}" \
        -Dtlc.gpu.checked.identity=new-legacy64 "-Dtlc.gpu.checked.visited.resume=$resume"
    grep -Fq 'identityMode=new-legacy64' "$out/$label/run.log"
    compare_layers "$out/NarrowIntegerSet-cpu/layers" "$out/$label/layers"
done
for arm in cpu resume-false resume-true; do
    grep -Fq '2 states generated, 1 distinct states found, 0 states left on queue.' "$out/NarrowIntegerSet-$arm/run.log"
done
printf 'PASS narrow integer function domains with and without resumable probing\n'

scalar_set="$models/ScalarSetDomains"
run_case ScalarSet-cpu 0 "$scalar_set.tla" "$scalar_set.cfg" -Dtlc2.TLCGlobals.useGPU=false
for resume in false true; do
    label="ScalarSet-resume-$resume"
    run_case "$label" 0 "$scalar_set.tla" "$scalar_set.cfg" "${gpu[@]}" \
        -Dtlc.gpu.checked.identity=new-legacy64 "-Dtlc.gpu.checked.visited.resume=$resume"
    grep -Fq 'identityMode=new-legacy64' "$out/$label/run.log"
    grep -Fq '2 states generated, 1 distinct states found, 0 states left on queue.' "$out/$label/run.log"
done
grep -Fq '2 states generated, 1 distinct states found, 0 states left on queue.' "$out/ScalarSet-cpu/run.log"
printf 'PASS wide integer and interval domains with and without resumable probing\n'

semantic_values="$models/SemanticEqualityAndScalarDomains"
run_case SemanticValues-cpu 0 "$semantic_values.tla" "$semantic_values.cfg" -Dtlc2.TLCGlobals.useGPU=false
grep -Fq '3 states generated, 2 distinct states found, 0 states left on queue.' "$out/SemanticValues-cpu/run.log"
for resume in false true; do
    label="SemanticValues-resume-$resume"
    run_case "$label" 0 "$semantic_values.tla" "$semantic_values.cfg" "${gpu[@]}" \
        -Dtlc.gpu.checked.identity=new-legacy64 "-Dtlc.gpu.checked.visited.resume=$resume"
    grep -Fq '3 states generated, 2 distinct states found, 0 states left on queue.' "$out/$label/run.log"
    compare_layers "$out/SemanticValues-cpu/layers" "$out/$label/layers"
done
printf 'PASS semantic equality and scalar domains with and without resumable probing\n'

for scenario in CompositeMixedMany CrossMappingOperations; do
    model="$models/$scenario"
    run_case "$scenario-cpu" 0 "$model.tla" "$model.cfg" -Dtlc2.TLCGlobals.useGPU=false
    grep -Fq '2 states generated, 1 distinct states found, 0 states left on queue.' "$out/$scenario-cpu/run.log"
    for resume in false true; do
        label="$scenario-resume-$resume"
        run_case "$label" 0 "$model.tla" "$model.cfg" "${gpu[@]}" \
            -Dtlc.gpu.checked.identity=new-legacy64 "-Dtlc.gpu.checked.visited.resume=$resume"
        grep -Fq '2 states generated, 1 distinct states found, 0 states left on queue.' "$out/$label/run.log"
        compare_layers "$out/$scenario-cpu/layers" "$out/$label/layers"
    done
    printf 'PASS %s with and without resumable probing\n' "$scenario"
done

probe="$models/VisitedProbe.tla"
for scenario in InitialInvariant SuccessorInvariant Deadlock VisitedAction VisitedLiveness VisitedLivenessViolation; do
    case "$scenario" in
        InitialInvariant) cpu_notice='Invariant InitiallyFalse is violated'; gpu_notice=$cpu_notice ;;
        SuccessorInvariant) cpu_notice='Invariant EventuallyFalse is violated'; gpu_notice='checked GPU invariant 1 is violated' ;;
        Deadlock) cpu_notice='Deadlock reached'; gpu_notice='checked GPU deadlock detected' ;;
        VisitedAction) cpu_notice='Action property Forward is violated'; gpu_notice='checked GPU action property 0 is violated' ;;
        VisitedLiveness) cpu_notice='Model checking completed. No error has been found.'; gpu_notice=$cpu_notice ;;
        VisitedLivenessViolation) cpu_notice='Temporal properties were violated'; gpu_notice=$cpu_notice ;;
    esac
    expected=error
    if [[ $scenario == VisitedLiveness ]]; then expected=0; fi
    run_case "$scenario-cpu" "$expected" "$probe" "$models/$scenario.cfg" -Dtlc2.TLCGlobals.useGPU=false
    grep -Fq "$cpu_notice" "$out/$scenario-cpu/run.log"
    for resume in false true; do
        label="$scenario-resume-$resume"
        run_case "$label" "$expected" "$probe" "$models/$scenario.cfg" \
            "${gpu[@]}" -Dtlc.gpu.checked.identity=new-legacy64 "-Dtlc.gpu.checked.visited.resume=$resume"
        log="$out/$label/run.log"
        grep -Fq "$gpu_notice" "$log"
        grep -Fq "Loaded library $build/libtlc_gpu_checked_semantic.so" "$out/$label/library.log" || [[ $scenario == InitialInvariant ]]
        if [[ $scenario != InitialInvariant ]]; then
            if [[ $resume == true ]]; then
                grep -Fq 'GPU visited: resumable probe enabled' "$log"
            elif grep -Fq 'GPU visited: resumable probe enabled' "$log"; then
                printf 'Unexpected resumable probing in %s\n' "$log" >&2
                exit 1
            fi
        fi
        case "$scenario" in
            InitialInvariant) grep -Fxq 'x = 0' "$log" ;;
            SuccessorInvariant|VisitedAction)
                source=1
                target=2
                if [[ $scenario == VisitedAction ]]; then target=0; fi
                # In the value ABI an integer header has tag 2 in bits 63:56.
                # Prefix the results so awk compares the 64-bit words as text.
                awk -v source="w$(((2 << 56) | source))" -v target="w$(((2 << 56) | target))" '
                    /^GPU_WITNESS sourceRoots / { src=$3 }
                    /^GPU_WITNESS targetRoots / { dst=$3 }
                    /^GPU_WITNESS object / { words[$3]=$4 }
                    END { if ("w" words[src] != source || "w" words[dst] != target) exit 1 }
                ' "$log" ;;
            Deadlock|VisitedLiveness|VisitedLivenessViolation)
                compare_layers "$out/$scenario-cpu/layers" "$out/$label/layers"
                if [[ $scenario == VisitedLiveness ]]; then
                    grep -Fq 'GPU CSR direct liveness: vertices=2, edges=2' "$log"
                fi ;;
        esac
    done
    printf 'PASS %s with and without resumable probing\n' "$scenario"
done

run_case VisitedCapacity error "$probe" "$models/VisitedCapacity.cfg" "${gpu[@]}" \
    -Dtlc.gpu.checked.identity=new-legacy64 -Dtlc.gpu.generic.hash.capacity=512
grep -Eq 'status=1[,)]' "$out/VisitedCapacity/run.log"
printf 'PASS visited capacity exhaustion\n'

run_case RM7-cpu 0 "$repo/TwoPhase.tla" "$repo/TwoPhaseRM7.cfg" -Dtlc2.TLCGlobals.useGPU=false
for mode in legacy64 new-legacy64 normalized64 fp64-digest; do
    run_case "RM7-$mode" 0 "$repo/TwoPhase.tla" "$repo/TwoPhaseRM7.cfg" "${gpu[@]}" \
        "-Dtlc.gpu.checked.identity=$mode" -Dtlc.gpu.generic.hash.capacity=1048576 \
        -Dtlc.gpu.generic.heap.extra.words=33554432 -Dtlc.gpu.generic.max.states=131072 \
        -Dtlc.gpu.generic.batch.states=65536 -Dtlc.gpu.generic.frontier.segment.max.states=131072 \
        -Dtlc.gpu.generic.gpu.segment.accepted.max.states=524288 \
        -Dtlc.gpu.generic.gpu.segment.output.max.states=131072 \
        -Dtlc.gpu.generic.gpu.segment.output.heap.words=4194304 \
        -Dtlc.gpu.generic.gpu.segment.share.capacity=1048576 \
        -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
        -Dtlc.gpu.checked.generation.adaptive=true
    grep -Fq '2744706 states generated, 296448 distinct states found, 0 states left on queue.' "$out/RM7-$mode/run.log"
    compare_layers "$out/RM7-cpu/layers" "$out/RM7-$mode/layers"
    printf 'PASS RM7 %s matches CPU state values on every layer\n' "$mode"
done

rejection="$out/rejected-single-fp64.log"
if java "${gpu[@]}" -Dtlc.gpu.checked.identity=fp64 "-Djava.io.tmpdir=$out" -jar "$jar" \
        -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
        -metadir "$out/rejected-states" -config "$models/Witness.cfg" \
        -modelcheck "$models/LegacyWitness.tla" >"$rejection" 2>&1; then
    printf 'The retired GPU identity was accepted\n' >&2
    exit 1
fi
grep -Fq "GPU single FP64 identity 'fp64' has been removed" "$rejection"
sha256sum --check --strict --status "$out/build.sha256"
printf 'PASS retired GPU identity rejected by TLC\n'
