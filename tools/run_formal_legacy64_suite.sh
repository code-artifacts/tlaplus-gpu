#!/usr/bin/env bash
set -euo pipefail

script=$(realpath -- "${BASH_SOURCE[0]}")
repo=$(cd -- "$(dirname -- "$script")/.." && pwd)
gpu_build=/home/ubuntu/unified-next-capacity.fUtS038S/selected
run_root="$repo/states/formal-legacy64"
export TZ=Asia/Shanghai

if [[ $# == 0 ]]; then
    mkdir -p -- "$run_root"
    run_dir=$(mktemp -d "$run_root/$(date +%Y%m%d-%H%M%S).XXXXXXXX")
    unit="tlc-legacy64-${run_dir##*/}.service"
    printf '%s\n' "$unit" > "$run_dir/unit.txt"
    printf '日志目录 %s\n' "$run_dir"
    sudo -n systemd-run --unit="$unit" --uid="$UID" --property=Type=exec \
        --description="TLC formal legacy64 GPU suite" \
        /bin/bash "$script" --run "$run_dir"
    exit
fi

if [[ $# != 2 || $1 != --run ]]; then
    printf '用法 bash %s\n' "$script" >&2
    exit 2
fi

run_dir=$2
exec >> "$run_dir/suite.log" 2>&1
trap 'status=$?; printf "[%s] 批次退出码 %s\n" "$(date -Iseconds)" "$status"' EXIT
printf 'model\tstart\tend\texit_code\tresult\tlog\n' > "$run_dir/summary.tsv"

configs=(TwoPhase.cfg MCPaxos.cfg MCPaxosSmall.cfg TwoPhaseRM7.cfg)
specs=(TwoPhase.tla MCPaxos.tla MCPaxosSmall.tla TwoPhase.tla)
capacities=(536870912 268435456 536870912 268435456)
for input in "${configs[@]}" "${specs[@]}"; do
    test -r "$repo/$input"
done
(
    cd -- "$gpu_build" || exit 1
    sha256sum -c build.sha256 >&2 || exit 1
    sha256sum "$gpu_build/tla2tools.jar" "$gpu_build/libtlc_gpu_checked_semantic.so" || exit 1
    sha256sum "${configs[@]/#/$repo/}" "${specs[@]/#/$repo/}"
) > "$run_dir/inputs.sha256"

while IFS= read -r variable; do
    case "$variable" in
        TLC_*|CUDA_*|JAVA_TOOL_OPTIONS|JDK_JAVA_OPTIONS|_JAVA_OPTIONS) unset "$variable" ;;
    esac
done < <(compgen -e)
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64"

printf '[%s] 等待本脚本的 GPU 运行锁\n' "$(date -Iseconds)"
exec 9>"$run_root/gpu0.lock"
flock 9

suite_status=0
for index in "${!configs[@]}"; do
    config=${configs[index]}
    model_dir="$run_dir/${config%.cfg}"
    mkdir -- "$model_dir"
    log="$model_dir/run.log"
    command=(
        /usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC
        "-Djava.library.path=$gpu_build"
        "-Djava.io.tmpdir=$model_dir"
        "-Xlog:library=debug:file=$model_dir/library.log"
        -Dtlc2.TLCGlobals.useGPU=true
        -Dtlc.gpu.generic.force=true
        -Dtlc.gpu.generic.execution.profile=checked-auto
        -Dtlc.gpu.checked.semantic.backend=unified
        -Dtlc.gpu.checked.identity=legacy64
        -Dtlc.gpu.checked.fingerprint.traversal=cursor
        -Dtlc.gpu.generic.execution.report=true
        -Dtlc.gpu.checked.performance.report=false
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
        "-Dtlc.gpu.generic.hash.capacity=${capacities[index]}"
        -Dtlc.gpu.generic.gpu.segment.generation.max.states=0
        -Dtlc.gpu.checked.next.layout=auto
        -Dtlc.gpu.checked.generation.adaptive=true
        -jar "$gpu_build/tla2tools.jar"
        -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0
        -metadir "$model_dir/states"
        -config "$repo/$config"
        -modelcheck "$repo/${specs[index]}"
    )
    {
        printf 'cd %q\n' "$model_dir"
        printf 'CUDA_VISIBLE_DEVICES=%q LD_LIBRARY_PATH=%q ' "$CUDA_VISIBLE_DEVICES" "$LD_LIBRARY_PATH"
        printf '%q ' "${command[@]}"
        printf '\n'
    } > "$model_dir/command.sh"

    printf '[%s] %s 等待 L20 GPU 0 空闲\n' "$(date -Iseconds)" "$config"
    while true; do
        gpu_processes=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
        [[ -n $gpu_processes ]] || break
        sleep 15
    done

    start=$(date -Iseconds)
    printf '[%s] 开始 %s\n' "$start" "$config"
    status=0
    (cd -- "$model_dir" && "${command[@]}") > "$log" 2>&1 || status=$?
    end=$(date -Iseconds)
    result=failed
    if [[ $status == 0 ]] &&
        /usr/bin/grep -Fq 'Model checking completed. No error has been found.' "$log" &&
        /usr/bin/grep -Fq 'identityMode=legacy64' "$log" &&
        /usr/bin/grep -Fq "Loaded library $gpu_build/libtlc_gpu_checked_semantic.so" "$model_dir/library.log"; then
        result=passed
    else
        suite_status=1
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$config" "$start" "$end" "$status" "$result" "$log" >> "$run_dir/summary.tsv"
    printf '[%s] 结束 %s %s，退出码 %s\n' "$end" "$config" "$result" "$status"
done

exit "$suite_status"
