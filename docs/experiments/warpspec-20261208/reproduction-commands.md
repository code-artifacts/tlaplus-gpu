# TLC GPU 与 warpspec GPU 复现命令

以下命令记录实验主机上的路径。换一台机器复跑时，请按[实验路径表](../README.md#实验路径)替换仓库根目录、构建目录、WarpSpec 可执行文件和缓存目录，并核对 [SHA-256 清单](inputs.sha256)。

每个 Bash 代码块可单独复制执行。命令沿用实测参数和 warpspec 的 PTX 缓存，为每次复现创建独立日志目录，并打印目录路径。TLC 保存 run.log 和 library.log，warpspec 保存 run.json 和 stderr.log，两边都保存 wall.time。

## 逐模型命令

### TwoPhase P11

**TLC GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/tlc-twophase-p11.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
printf '运行日志 %s/run.log\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64" \
/usr/bin/time -p -o "$run_dir/wall.time" /usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC \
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

**warpspec GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/warpspec-twophase-p11.XXXXXXXX) && \
printf '运行日志 %s/run.json\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p -o "$run_dir/wall.time" \
  /home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/bin/warpspec \
  check --gpu --json --cache-dir /home/ubuntu/tlaplus-gpu/states/warpspec-comparison/20261208.rpuHV9jJ/cache \
  --slots 536870912 --frontier 67108864 \
  /home/ubuntu/tlaplus-gpu/TwoPhase.tla /home/ubuntu/tlaplus-gpu/TwoPhase.cfg \
  >"$run_dir/run.json" 2>"$run_dir/stderr.log"
```

### MCPaxos

**TLC GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/tlc-mcpaxos.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
printf '运行日志 %s/run.log\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64" \
/usr/bin/time -p -o "$run_dir/wall.time" /usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC \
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

**warpspec GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/warpspec-mcpaxos.XXXXXXXX) && \
printf '运行日志 %s/run.json\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p -o "$run_dir/wall.time" \
  /home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/bin/warpspec \
  check --gpu --json --cache-dir /home/ubuntu/tlaplus-gpu/states/warpspec-comparison/20261208.rpuHV9jJ/cache \
  --slots 16777216 --frontier 2097152 \
  /home/ubuntu/tlaplus-gpu/MCPaxos.tla /home/ubuntu/tlaplus-gpu/MCPaxos.cfg \
  >"$run_dir/run.json" 2>"$run_dir/stderr.log"
```

### MCPaxosSmall

**TLC GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/tlc-mcpaxos-small.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
printf '运行日志 %s/run.log\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64" \
/usr/bin/time -p -o "$run_dir/wall.time" /usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC \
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

**warpspec GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/warpspec-mcpaxos-small.XXXXXXXX) && \
printf '运行日志 %s/run.json\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p -o "$run_dir/wall.time" \
  /home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/bin/warpspec \
  check --gpu --json --cache-dir /home/ubuntu/tlaplus-gpu/states/warpspec-comparison/20261208.rpuHV9jJ/cache \
  --slots 536870912 --frontier 33554432 \
  /home/ubuntu/tlaplus-gpu/MCPaxosSmall.tla /home/ubuntu/tlaplus-gpu/MCPaxosSmall.cfg \
  >"$run_dir/run.json" 2>"$run_dir/stderr.log"
```

### TwoPhaseRM7

**TLC GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/tlc-twophase-rm7.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
printf '运行日志 %s/run.log\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64" \
/usr/bin/time -p -o "$run_dir/wall.time" /usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC \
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

**warpspec GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/warpspec-twophase-rm7.XXXXXXXX) && \
printf '运行日志 %s/run.json\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p -o "$run_dir/wall.time" \
  /home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/bin/warpspec \
  check --gpu --json --cache-dir /home/ubuntu/tlaplus-gpu/states/warpspec-comparison/20261208.rpuHV9jJ/cache \
  --slots 1048576 --frontier 262144 \
  /home/ubuntu/tlaplus-gpu/TwoPhase.tla /home/ubuntu/tlaplus-gpu/TwoPhaseRM7.cfg \
  >"$run_dir/run.json" 2>"$run_dir/stderr.log"
```

### MultiPaxos MCno

**TLC GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/tlc-multipaxos-mcno.XXXXXXXX) && \
gpu_build=/home/ubuntu/tlc-visited-resume.oGG1MeGr/build && \
printf '运行日志 %s/run.log\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$gpu_build:/usr/local/cuda/lib64" \
/usr/bin/time -p -o "$run_dir/wall.time" /usr/bin/java -Xms512m -Xmx32g -XX:+UseParallelGC \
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

**warpspec GPU**

该命令在 v0.2.1 的模型生成阶段返回退出码 1，JSON 中记录了涉及 pending 序列的生成错误。

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/warpspec-multipaxos-mcno.XXXXXXXX) && \
printf '运行日志 %s/run.json\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p -o "$run_dir/wall.time" \
  /home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/bin/warpspec \
  check --gpu --json --cache-dir /home/ubuntu/tlaplus-gpu/states/warpspec-comparison/20261208.rpuHV9jJ/cache \
  --slots 536870912 --frontier 67108864 \
  /home/ubuntu/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.tla /home/ubuntu/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg \
  >"$run_dir/run.json" 2>"$run_dir/stderr.log"
```

### TwoPhaseRM12

**TLC GPU**

本次批次在容量预检阶段跳过该模型。该模型的 2,193,563,648 个不同状态超过当前构建的正数状态 ID 上限。

**warpspec GPU**

```bash
cd /home/ubuntu/tlaplus-gpu && run_dir=$(mktemp -d /tmp/warpspec-twophase-rm12.XXXXXXXX) && \
printf '运行日志 %s/run.json\n' "$run_dir" && \
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p -o "$run_dir/wall.time" \
  /home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/bin/warpspec \
  check --gpu --json --cache-dir /home/ubuntu/tlaplus-gpu/states/warpspec-comparison/20261208.rpuHV9jJ/cache \
  --slots 4294967296 --frontier 536870912 \
  /home/ubuntu/tlaplus-gpu/TwoPhase.tla /home/ubuntu/tlaplus-gpu/TwoPhase_P12.cfg \
  >"$run_dir/run.json" 2>"$run_dir/stderr.log"
```

