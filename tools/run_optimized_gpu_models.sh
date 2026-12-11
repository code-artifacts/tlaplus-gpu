#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
launcher=./states/unknown-gpu-speed.s1wSQ9ow/candidate/tlc-gpu

if [[ ! -x $launcher ]]; then
    printf '找不到可执行的 GPU 候选入口：%s/%s\n' "$PWD" "$launcher" >&2
    exit 1
fi

failed=()
run_model() {
    local name=$1 model=$2 config=$3 rc
    printf '\n=== %s ===\n' "$name"
    if time "$launcher" "$model" "$config"; then
        printf '完成：%s\n' "$name"
    else
        rc=$?
        if (( rc == 130 || rc == 143 )); then
            exit "$rc"
        fi
        printf '未成功：%s（退出码 %d），继续下一项。\n' "$name" "$rc" >&2
        failed+=("$name（退出码 $rc）")
    fi
}

run_model 'TwoPhase RM10' TwoPhase.tla TwoPhase_P10.cfg
run_model 'MCPaxos' MCPaxos.tla MCPaxos.cfg
run_model 'SlushLarge' experiment/middle/Slush/Slush.tla experiment/middle/Slush/SlushLarge.cfg
run_model 'TwoPhase RM11' TwoPhase.tla TwoPhase.cfg
run_model 'MCPaxosB4' MCPaxos.tla MCPaxosB4.cfg

if (( ${#failed[@]} )); then
    printf '\n未成功的模型：\n' >&2
    printf '  %s\n' "${failed[@]}" >&2
    exit 1
fi
printf '\n五项模型检测均已完成。\n'
