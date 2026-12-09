#!/usr/bin/env bash
set -euo pipefail

script=$(realpath -- "${BASH_SOURCE[0]}")
repo=$(cd -- "$(dirname -- "$script")/.." && pwd)
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build
run_root="$repo/states/visited-resume-legacy64"
mp_dir="$repo/experiment/simple/MultiPaxos-SMR"
export TZ=Asia/Shanghai

models=(TwoPhase-P11 MCPaxos MCPaxosSmall TwoPhaseRM7 TwoPhaseRM12 MultiPaxos_MCno)
prefixes=(twophase-p11 mcpaxos mcpaxos-small twophase-rm7 twophase-rm12 multipaxos-mcno)
configs=("$repo/TwoPhase.cfg" "$repo/MCPaxos.cfg" "$repo/MCPaxosSmall.cfg"
         "$repo/TwoPhaseRM7.cfg" "$repo/TwoPhase_P12.cfg" "$mp_dir/MultiPaxos_MCno.cfg")
specs=("$repo/TwoPhase.tla" "$repo/MCPaxos.tla" "$repo/MCPaxosSmall.tla"
       "$repo/TwoPhase.tla" "$repo/TwoPhase.tla" "$mp_dir/MultiPaxos_MC.tla")
hash_capacities=(536870912 268435456 536870912 268435456 0 536870912)
rm12_reason='CPU 完整检测得到 2,193,563,648 个不同状态，超过该 GPU 构建的正数 int 状态 ID 上限 2,147,483,647'

render_command() {
    local index=$1 model_dir=${2:-}
    printf 'cd %q && ' "$repo"
    if [[ -n $model_dir ]]; then
        printf 'run_dir=%q && \\\n' "$model_dir"
    else
        printf 'run_dir=$(mktemp -d /tmp/%s-visited-resume-legacy64.XXXXXXXX) && \\\n' "${prefixes[index]}"
    fi
    printf 'gpu_build=%q && \\\n' "$gpu_build"
    cat <<'COMMAND'
printf '运行日志 %s/run.log\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64" \
/usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC \
  "-Djava.library.path=$gpu_build" \
  "-Djava.io.tmpdir=$run_dir" \
  "-Xlog:library=debug:file=$run_dir/library.log" \
  -Dtlc2.TLCGlobals.useGPU=true \
  -Dtlc.gpu.generic.force=true \
  -Dtlc.gpu.generic.execution.profile=checked-auto \
  -Dtlc.gpu.checked.semantic.backend=unified \
  -Dtlc.gpu.checked.identity=legacy64 \
  -Dtlc.gpu.checked.visited.resume=true \
  -Dtlc.gpu.checked.fingerprint.traversal=cursor \
  -Dtlc.gpu.generic.execution.report=true \
  -Dtlc.gpu.checked.performance.report=false \
  -Dtlc.gpu.generic.frontier=gpu-segmented \
  -Dtlc.gpu.generic.drain=false \
  -Dtlc.gpu.generic.gc.enabled=false \
  -Dtlc.gpu.generic.batch.states=65536 \
  -Dtlc.gpu.generic.max.states=131072 \
  -Dtlc.gpu.generic.frontier.segment.max.states=131072 \
  -Dtlc.gpu.generic.gpu.segment.accepted.max.states=524288 \
  -Dtlc.gpu.generic.gpu.segment.output.max.states=131072 \
  -Dtlc.gpu.generic.gpu.segment.output.heap.words=33554432 \
  -Dtlc.gpu.generic.gpu.segment.share.capacity=1048576 \
  -Dtlc.gpu.generic.gpu.segment.java.batch.bytes=134217728 \
  -Dtlc.gpu.generic.stack.bytes=98304 \
  -Dtlc.gpu.generic.heap.extra.words=536870912 \
  -Dtlc.gpu.checked.edge.max.states=2097152 \
COMMAND
    printf '  -Dtlc.gpu.generic.hash.capacity=%s \\\n' "${hash_capacities[index]}"
    cat <<'COMMAND'
  -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
  -Dtlc.gpu.checked.next.layout=auto \
  -Dtlc.gpu.checked.generation.adaptive=true \
  -jar "$gpu_build/tla2tools.jar" \
  -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
  -metadir "$run_dir/states" \
COMMAND
    printf '  -config %q \\\n' "${configs[index]}"
    printf '  -modelcheck %q \\\n' "${specs[index]}"
    printf '%s\n' '  >"$run_dir/run.log" 2>&1'
}

if [[ $# == 1 && $1 == --commands ]]; then
    printf '# GPU 逐模型终端命令\n\n'
    for index in "${!models[@]}"; do
        printf '## %s\n\n' "${models[index]}"
        if [[ ${hash_capacities[index]} == 0 ]]; then
            printf '%s。批次会记录为 `blocked` 并继续运行 MultiPaxos。\n\n' "$rm12_reason"
        else
            printf '```bash\n'
            render_command "$index"
            printf '```\n\n'
        fi
    done
    exit
fi

if [[ $# == 0 ]]; then
    mkdir -p -- "$run_root"
    run_dir=$(mktemp -d "$run_root/$(date +%Y%m%d-%H%M%S).XXXXXXXX")
    unit="tlc-visited-resume-${run_dir##*/}.service"
    printf '%s\n' "$unit" >"$run_dir/unit.txt"
    printf '日志目录 %s\n' "$run_dir"
    sudo -n systemd-run --unit="$unit" --uid="$UID" --property=Type=exec \
        --description="TLC visited resume legacy64 GPU suite" \
        /bin/bash "$script" --run "$run_dir"
    exit
fi

if [[ $# != 2 || $1 != --run || ! -d $2 ]]; then
    printf '用法 bash %s [--commands]\n' "$script" >&2
    exit 2
fi

run_dir=$(realpath -- "$2")
exec >>"$run_dir/suite.log" 2>&1
trap 'status=$?; printf "[%s] 批次退出码 %s\n" "$(date -Iseconds)" "$status"' EXIT
printf 'model\tstart\tend\texit_code\tresult\ttlc_elapsed\tlog\n' >"$run_dir/summary.tsv"

(
    cd -- "$gpu_build"
    sha256sum -c build.sha256 >&2
    sha256sum tla2tools.jar libtlc_gpu_checked_semantic.so
    sha256sum "${configs[@]}" "${specs[@]}"
) >"$run_dir/inputs.sha256"
gpu_name=$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)
if [[ $gpu_name != 'NVIDIA L20' ]]; then
    printf 'GPU 0 为 %s，批次要求 NVIDIA L20\n' "$gpu_name" >&2
    exit 1
fi

while IFS= read -r variable; do
    case "$variable" in
        TLC_*|CUDA_*|JAVA_TOOL_OPTIONS|JDK_JAVA_OPTIONS|_JAVA_OPTIONS) unset "$variable" ;;
    esac
done < <(compgen -e)

mkdir -p -- "$repo/states/formal-legacy64"
exec 9>"$repo/states/formal-legacy64/gpu0.lock"
flock 9

suite_status=0
for index in "${!models[@]}"; do
    model=${models[index]}
    model_dir="$run_dir/$model"
    mkdir -- "$model_dir"
    log="$model_dir/run.log"
    if [[ ${hash_capacities[index]} == 0 ]]; then
        timestamp=$(date -Iseconds)
        printf '%s\n' "$rm12_reason" >"$log"
        printf '%s\t%s\t%s\t-\tblocked\t-\t%s\n' "$model" "$timestamp" "$timestamp" "$log" >>"$run_dir/summary.tsv"
        printf '[%s] %s blocked，%s\n' "$timestamp" "$model" "$rm12_reason"
        suite_status=1
        continue
    fi

    render_command "$index" "$model_dir" >"$model_dir/command.sh"
    printf '[%s] %s 等待 L20 GPU 0 空闲\n' "$(date -Iseconds)" "$model"
    while true; do
        gpu_processes=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
        [[ -n $gpu_processes ]] || break
        sleep 15
    done
    start=$(date -Iseconds)
    printf '[%s] 开始 %s\n' "$start" "$model"
    status=0
    : >"$log"
    /bin/bash "$model_dir/command.sh" || status=$?
    end=$(date -Iseconds)
    elapsed=$(sed -n 's/^Finished in \(.*\) at (.*/\1/p' "$log" | tail -n 1)
    result=failed
    if [[ $status == 0 && -n $elapsed ]] &&
        /usr/bin/grep -Fq 'Model checking completed. No error has been found.' "$log" &&
        /usr/bin/grep -Eq '^[0-9]+ states generated, [0-9]+ distinct states found, 0 states left on queue\.$' "$log" &&
        /usr/bin/grep -Fq 'GPU visited: resumable probe enabled' "$log" &&
        /usr/bin/grep -Fq 'identityMode=legacy64' "$log" &&
        /usr/bin/grep -Fq 'enabled=state invariants, deadlock checking' "$log" &&
        /usr/bin/grep -Fq "Loaded library $gpu_build/libtlc_gpu_checked_semantic.so" "$model_dir/library.log"; then
        result=passed
    else
        suite_status=1
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$model" "$start" "$end" "$status" "$result" "${elapsed:--}" "$log" >>"$run_dir/summary.tsv"
    printf '[%s] 结束 %s %s，退出码 %s，TLC 耗时 %s\n' "$end" "$model" "$result" "$status" "${elapsed:--}"
done

exit "$suite_status"
