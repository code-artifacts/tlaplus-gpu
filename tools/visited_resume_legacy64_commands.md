# GPU 逐模型终端命令

## TwoPhase-P11

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/twophase-p11-visited-resume-legacy64.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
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
  -Dtlc.gpu.generic.hash.capacity=536870912 \
  -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
  -Dtlc.gpu.checked.next.layout=auto \
  -Dtlc.gpu.checked.generation.adaptive=true \
  -jar "$gpu_build/tla2tools.jar" \
  -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
  -metadir "$run_dir/states" \
  -config /home/ubuntu/tlaplus-gpu/TwoPhase.cfg \
  -modelcheck /home/ubuntu/tlaplus-gpu/TwoPhase.tla \
  >"$run_dir/run.log" 2>&1
```

## MCPaxos

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/mcpaxos-visited-resume-legacy64.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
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
  -Dtlc.gpu.generic.hash.capacity=268435456 \
  -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
  -Dtlc.gpu.checked.next.layout=auto \
  -Dtlc.gpu.checked.generation.adaptive=true \
  -jar "$gpu_build/tla2tools.jar" \
  -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
  -metadir "$run_dir/states" \
  -config /home/ubuntu/tlaplus-gpu/MCPaxos.cfg \
  -modelcheck /home/ubuntu/tlaplus-gpu/MCPaxos.tla \
  >"$run_dir/run.log" 2>&1
```

## MCPaxosSmall

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/mcpaxos-small-visited-resume-legacy64.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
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
  -Dtlc.gpu.generic.hash.capacity=536870912 \
  -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
  -Dtlc.gpu.checked.next.layout=auto \
  -Dtlc.gpu.checked.generation.adaptive=true \
  -jar "$gpu_build/tla2tools.jar" \
  -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
  -metadir "$run_dir/states" \
  -config /home/ubuntu/tlaplus-gpu/MCPaxosSmall.cfg \
  -modelcheck /home/ubuntu/tlaplus-gpu/MCPaxosSmall.tla \
  >"$run_dir/run.log" 2>&1
```

## TwoPhaseRM7

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/twophase-rm7-visited-resume-legacy64.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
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
  -Dtlc.gpu.generic.hash.capacity=268435456 \
  -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
  -Dtlc.gpu.checked.next.layout=auto \
  -Dtlc.gpu.checked.generation.adaptive=true \
  -jar "$gpu_build/tla2tools.jar" \
  -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
  -metadir "$run_dir/states" \
  -config /home/ubuntu/tlaplus-gpu/TwoPhaseRM7.cfg \
  -modelcheck /home/ubuntu/tlaplus-gpu/TwoPhase.tla \
  >"$run_dir/run.log" 2>&1
```

## TwoPhaseRM12

CPU 完整检测得到 2,193,563,648 个不同状态，超过该 GPU 构建的正数 int 状态 ID 上限 2,147,483,647。批次会记录为 `blocked` 并继续运行 MultiPaxos。

## MultiPaxos_MCno

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/multipaxos-mcno-visited-resume-legacy64.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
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
  -Dtlc.gpu.generic.hash.capacity=536870912 \
  -Dtlc.gpu.generic.gpu.segment.generation.max.states=0 \
  -Dtlc.gpu.checked.next.layout=auto \
  -Dtlc.gpu.checked.generation.adaptive=true \
  -jar "$gpu_build/tla2tools.jar" \
  -noGenerateSpecTE -workers 1 -fp 80 -seed -4330492216481199137 -checkpoint 0 \
  -metadir "$run_dir/states" \
  -config /home/ubuntu/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg \
  -modelcheck /home/ubuntu/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.tla \
  >"$run_dir/run.log" 2>&1
```

