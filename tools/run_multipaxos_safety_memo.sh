#!/bin/bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" \
  TLC_GPU_SAFETY_HOT_IR=1 \
  TLC_GPU_SAFETY_ACTION_TASKS=1 \
  TLC_GPU_SAFETY_NEXT_MEMO="${TLC_GPU_SAFETY_NEXT_MEMO:-1}" \
  TLC_GPU_SAFETY_INVARIANT_PLAN="${TLC_GPU_SAFETY_INVARIANT_PLAN:-1}" \
  TLC_GPU_SAFETY_PROFILE="${TLC_GPU_SAFETY_PROFILE:-0}" \
  TLC_GPU_SAFETY_DIAGNOSTICS=0 \
  TLC_GPU_SAFETY_TIMELINE=0 \
  TLC_GPU_SAFETY_SEGMENT_REPORT="${TLC_GPU_SAFETY_SEGMENT_REPORT:-0}" \
  LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:$repo:${LD_LIBRARY_PATH:-}" \
  /usr/local/jdk/jdk-12/bin/java \
    -Xms2g -Xmx16g -XX:+UseParallelGC \
    -Djava.library.path="$repo" \
    -Dtlc2.TLCGlobals.useGPU=true \
    -Dtlc.gpu.generic.force=true \
    -Dtlc.gpu.generic.execution.profile=checked-auto \
    -Dtlc.gpu.generic.execution.report=true \
    -Dtlc.gpu.checked.semantic.backend=host \
    -Dtlc.gpu.checked.safety.enabled=true \
    -Dtlc.gpu.checked.generic.enabled=false \
    -Dtlc.gpu.generic.frontier=gpu-segmented \
    -Dtlc.gpu.generic.drain=false \
    -Dtlc.gpu.generic.gc.enabled=false \
    -Dtlc.gpu.generic.batch.states=8192 \
    -Dtlc.gpu.generic.frontier.segment.max.states=65536 \
    -Dtlc.gpu.generic.gpu.segment.accepted.max.states=262144 \
    -Dtlc.gpu.generic.gpu.segment.output.max.states=16384 \
    -Dtlc.gpu.generic.gpu.segment.output.heap.words=4194304 \
    -Dtlc.gpu.generic.gpu.segment.share.capacity=262144 \
    -Dtlc.gpu.generic.stack.bytes=65536 \
    -Dtlc.gpu.generic.max.states=65536 \
    -Dtlc.gpu.generic.hash.capacity=67108864 \
    -Dtlc.gpu.generic.heap.extra.words=67108864 \
    -Dtlc.gpu.checked.safety.frontier.native=true \
    -Dtlc.gpu.checked.safety.frontier.pinned.bytes="${TLC_GPU_SAFETY_FRONTIER_PINNED_BYTES:-536870912}" \
    -Dtlc.gpu.checked.safety.frontier.device.cache.bytes="${TLC_GPU_SAFETY_FRONTIER_DEVICE_BYTES:-268435456}" \
    -Dtlc.gpu.checked.live.direct=true \
    -Dtlc.gpu.checked.live.gpu.trim=true \
    -jar "$repo/tlatools/org.lamport.tlatools/dist/tla2tools.jar" \
    -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
    -metadir "/tmp/tlc_multipaxos_safety_memo_$(date +%Y%m%d_%H%M%S)_$$" \
    -config "$repo/experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.cfg" \
    -modelcheck "$repo/experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.tla"
