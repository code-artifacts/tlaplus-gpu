# Nano Medium：generation 与压缩时间账本、递归 launch 实验准备

本轮没有取得新的 GPU 计时，不能可靠排定 generation、成功压缩和失败压缩的耗时顺序，也没有接受新的性能优化。当前环境不暴露 NVIDIA 设备。实际完成的是：冻结验收基线，制作独立 observer 和递归 launch 实验，隔离构建及主机验证，保存后续 GPU 验收命令。实验保留在证据目录，生产实现和默认产物均不替换。

证据目录：`/data/tmp/nano-medium-timeline-20261115`；入口为该目录的 `delivery-index.json`、`evidence-sha256.json`。本轮使用了 `tla-performance-profiling`、`tla-call-chain-analysis`、`tla-model-validation`。此前的两份报告及 evidence index 已阅读，历史数据只作为旧基线引用。

## 环境、基线与工作保护

HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`。当前 691 项生产源码与已验收 `candidate-compaction-abort/manifest.json` 完全一致，准备步骤逐项核对源码和产物摘要，随后复制独立快照。`baseline/source`、`baseline/manifest.json`、`baseline/dirty.patch` 和 `baseline/status.txt` 保存基线。

| 项目 | SHA-256 |
|---|---|
| 验收 JAR | `435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a` |
| 验收 semantic native | `77e3ab9f0fefe18dbdc1cb142fc87d19c42479fceee8dcea1b3e7e34b81c3d64` |
| 默认 dist JAR，保护项 | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| 根目录 semantic native，保护项 | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |

实际 CPU/JVM/CUDA/驱动、设备节点、内存和磁盘命令及退出码保存于 `final/commands.json` 和对应日志。CUDA 12.4 编译工具可运行，目标保留既有 `sm_60`、`-O3 -lineinfo -std=c++17 -Xptxas=-v`。Java 采用既有 JDK 12；普通完整 GPU 实验计划保持 `-Xms128m -Xmx4g -XX:+UseParallelGC` 及既有模型、FP80、seed1、worker1 和容量属性。

本轮 `nvidia-smi` 无法连接驱动，指定的 `/dev/nvidia0`、`/dev/nvidia1`、`/dev/nvidiactl` 和 `/dev/nvidia-uvm` 均不存在。因此没有启动任何新的 GPU 模型、sanitizer 或端到端计时；没有重试上轮失败的审批请求。驱动版本文件可读并不表示设备可访问。历史 P100（56 SM）数据不能当作本轮设备测量。

工作区新增文件仅位于 `tools/gpu_profile/` 和本报告。实验修改应用于证据目录中的 Java/CUDA 快照。`final/protection.json` 核对原 tracked diff、691 项源码、Nano 模型/cfg、验收产物及默认产物；既有 untracked 路径保留。没有提交 Git。

## 实际调用链和观测边界

下列位置使用冻结的生产源码行号；新 observer 的行号会因插入计时语句而移动。

```mermaid
flowchart TD
    A[GpuTlaCheckedFrontier.stepGpuSegmented] --> B[GpuCheckedNativeBackend.genericFrontierRunGpuSegment]
    B --> C[GPUCheckedKernel JNI genericFrontierRunGpuSegment]
    C --> D[gpuSegmentProcessInput: source descriptor]
    D --> E[genericResidentStepKernel: 融合 Next / 检查 / VIEW / FP与digest / visited与ID]
    E --> F[既有 generation control fence]
    F --> G[gpuSegmentCompactEdgeChunk: 完整边目标]
    G -->|HEAP或SHARE错误时缩半| G
    G --> H[accepted输出压缩]
    H -->|HEAP或SHARE错误时缩半| H
    H --> I[payload与JNI结果]
    I --> J[原CPU检查 / CSR awaitDrained]
    J --> K[genericFrontierCommitLayer]
    K --> L[发布下一层Java frontier]
```

主要锚点：

| 文件/位置 | 内容 |
|---|---|
| `GpuTlaCheckedFrontier.java:542` | Java 分层循环、native 调用、CPU accepted 检查 |
| `GpuCheckedNativeBackend.java:179` | semantic backend 分派 |
| `GPUCheckedTla.cu:10428` | JNI 输入及 descriptor 调度 |
| `GPUCheckedTla.cu:9914` | `gpuSegmentProcessInput` |
| `GPUCheckedTla.cu:10120` | generation 的 source 分段和递归上限 |
| `GPUCheckedTla.cu:10218` 附近 | generation control 及既有 stream fence |
| `GPUCheckedTla.cu:9525` | 完整边目标压缩重试 |
| `GPUCheckedTla.cu:10318` | accepted 压缩重试 |
| `GPUCheckedTla.cu:9481` | accepted payload 的既有完成 fence |
| `GPUCheckedTla.cu:10793` | native 层提交 |

压缩重试仍然只重复保存 roots 的值图遍历、压缩和搬运。没有把 Next、递归求值、性质检查、canonicalization 或 visited 重做记入重试成本。visited 与稳定 ID 已在 generation 改变，层提交仍位于全部检查和 drain 成功之后；没有增加回滚或改变 fail-stop 协议。

### observer 的实现和字段

`tools/gpu_profile/build_segment_experiments.py` 通过唯一锚点变换制作快照；匹配不唯一时直接失败。`SegmentTimeline.h` 是 host observer，编译时由 `TLC_GPU_TIMELINE_BUILD` 隔离，运行时由 `TLC_GPU_TIMELINE=1` 开启。配套 Java observer 使用 `-Dtlc.gpu.checked.timeline=true`。普通性能产品不包含 observer。

每条 `GPU_TIMELINE` JSON 都注明 schema、layer 和 descriptor；异步 payload 在提交时保存原 descriptor 上下文，在原有完成 fence 后读取，不借用 flush 时的另一个 source 上下文。

| 记录 | 字段/时间边界 |
|---|---|
| descriptor | source base/count、host 起止、是否正常完成 |
| generation | 原 Next launch 循环前后 CUDA events、source 数、accepted/edge 数、status |
| compaction attempt | edge/accepted、first/count、attempt、heap/share 容量、status、reported words、需求是否完整 |
| 压缩阶段 | Mark、Measure、scan、Assign、Copy、Map 的独立 CUDA event 区间 |
| scan host | 整个 `thrust::exclusive_scan` 调用及异常处理的主机墙钟；属于 attempt 的内部时间 |
| payload | 原 copy stream 上的 CUDA event 区间、字节数、first/count |
| edge records D2H | 同步 `cudaMemcpy` 调用的主机区间 |
| Java layer | JNI wall、CPU edge sidecar、accepted check、CSR drain、commit、其他时间和层总墙钟 |

所有 event 查询均放在原有 fence 之后；observer 不新增 `cudaEventSynchronize` 或 `cudaStreamSynchronize`。事件创建/记录/查询失败、遗漏 fence、记录未完成或 pending slot 被覆盖均产生无效记录，分析程序拒绝使用。

失败压缩的 reported words 可能只是部分分配结果，不能当作完整容量需求；这类记录明确 `demand_complete=false`。在真实设备上确认完整性和 observer 开销之前，不能根据这些字段接受候选。

### 时间账本的口径及剩余观测限制

`summarize_segment_timeline.py` 验证以下条件后才汇总：每层提交齐全、每 descriptor 恰有一次 generation、attempt 连续、缩半策略一致、成功块完整覆盖输入 roots、payload 一一匹配、accepted 与 Java 提交一致、下一层 source 数等于上一层 accepted、host 分区闭合。

计算流上分别汇总 generation、成功压缩、失败压缩；压缩进一步按 edge/accepted 与 OK/HEAP/SHARE 分类。scan 主机时间单列为嵌套时间，六个阶段不能再次加到整个 attempt 上。payload 在另一条 stream，保留为独立账本，不加到 compute 分母。native host 区间取并集，差额作为 `native_unexplained_host_ns`，不通过重复相加闭合。

CUDA event 测到的是 stream 时间区间。generation 区间围住整个 launch 循环，可能包含 host 提交间隙；scan 区间也可能包含 Thrust 分配、提交或空闲间隙。它们不是 kernel-active cycles。generation 融合了递归及其他工作，当前没有拆出“递归调用本身”的时间。需要 Nsight/kernel 级追踪才能进一步归因，不能把 generation 区间直接命名为递归耗时。

Java 的 CPU edge/accepted 检查计时保留原执行位置。若执行组合采用异步 CSR worker，其中的处理可与 native 重叠，`csr_drain_wall_ns` 仅是调用线程的 drain 等待，不是该 worker 的全部 CPU 时间。报告不得把重叠的处理耗时与层墙钟直接相加。Nano 的本轮待测配置沿用既有完整边路径；其他 CSR 组合的 observer 覆盖尚未在设备上验证。

**目前 generation、成功压缩、失败压缩的实际占比、observer 开销、未解释时间均为 UNKNOWN。** 已有每次约 164 次尝试、50–51 次失败的计数不能用于推算耗时份额。

## 递归 launch 实验及所有权审查

`RecursiveLaunchPolicy.h` 和 `launch_cuda` 仅用于独立 `launch-experiment` 快照：

1. resident program 准备时读取 `TLC_GPU_RECURSIVE_BLOCKS`，只接受 8、16、32、64；未设置保持 8。非法值明确失败。
2. 配套调用 `gpuTlaEnsureCallScratch` 分配相应 lanes，并校验乘法和范围；没有只删除原保护。
3. 每次 generation launch 的 source 上限为 `min(batchStates, requestedLanes)`。实际 launch 按 128 线程向上取整，启动前确认 arena 能覆盖实际 lanes。
4. source 区间仍互不重叠，单 lane 处理一个 source，没有 grid-stride 改写、状态丢弃或额外重试。
5. 不改变 IR、递归帧/延迟实参、词法绑定、primed 依赖、身份及检查代码。

`GPUCheckedTlaEvalBody.cuh:15` 使用 `blockIdx.x*blockDim.x+threadIdx.x` 索引私有帧切片，并检查 `dCallScratchCount`。同 compute stream 的顺序 launch 可复用同一 arena。`gpuTlaEnsureCallScratch`（CUDA 源码 `:3389`）处理分配、符号发布和失败；实验没有替换它。metadata/stuttering 组合原来按完整 descriptor 扩展 arena 的行为保留，因此下表是 generation arena 预算，不能视为所有执行组合的实际峰值。

| blocks × 128 | lanes | generation arena MiB | 相比 8 blocks 增量 MiB |
|---|---:|---:|---:|
| 8 | 1,024 | 53.258 | 0 |
| 16 | 2,048 | 106.516 | 53.258 |
| 32 | 4,096 | 213.031 | 159.773 |
| 64 | 8,192 | 426.063 | 372.805 |

以上使用既有 ABI 核验的 `sizeof(GpuTlaCallData)=54,536`，是算术预算；没有新的显存余量、并发竞争、吞吐或 occupancy 实测。非递归模板和其 kernel 参数不改变。增加 blocks 的运行时正确性以及性能收益仍为 NOT_VALIDATED。

## 隔离构建和主机验证

准备和构建命令如下；脚本拒绝覆盖既有 root 或 native。运行记录保存在每个产品的 `native-command.json`、`native-build.log`、`manifest.json`，Java observer 另有 `java-command.json` 和 `java-build.log`。

```bash
cd /root/tlaplus-gpu
python3 tools/gpu_profile/build_segment_experiments.py prepare --root /data/tmp/nano-medium-timeline-20261115
python3 tools/gpu_profile/build_segment_experiments.py build --root /data/tmp/nano-medium-timeline-20261115 --product observer
python3 tools/gpu_profile/build_segment_experiments.py build --root /data/tmp/nano-medium-timeline-20261115 --product launch-experiment
```

`observer` 为纯观测产品，保留 8-block 形状；`launch-experiment` 为无观测实验，JAR 与验收 JAR 完全相同。`launch-observer` 仅准备组合快照，未构建、未运行。它供确认观察开销后研究 launch 扫描使用，不作为性能样本。

构建和 JNI/SASS 审计的实际结果见后续的产物审计附录及 `product-audit/result.json`。device-free JNI linkage、SASS 和 resource dump 比较不能证明 GPU 运行、容量、无数据竞争或效率。

新增主机验证实际执行：

```bash
python3 tools/gpu_profile/test_segment_profile.py --output /data/tmp/nano-medium-timeline-20261115/host-validation-complete
python3 tools/gpu_profile/run_segment_host_regressions.py --root /data/tmp/nano-medium-timeline-20261115 --output /data/tmp/nano-medium-timeline-20261115/host-junit
```

- 12 项 Python 账本测试全部通过；覆盖嵌套和重叠时间、缺失 attempt、错误缩半、未完成块、缺失 payload/commit、错误 host 分区及下一层 source 与前一层提交的匹配。
- 5 个独立 C++ 模式全部退出 0；覆盖关闭观测不创建事件、事件所有权、分配失败、缺失 fence、未完成记录，并验证 launch 解析、整数乘法/取整和 source 覆盖。
- C++ 使用 `-ftrapv -D_GLIBCXX_ASSERTIONS`。首次 UBSan 构建因系统缺少 `-lubsan` 失败，原 `host-validation/host-build.log` 保留。后续普通 host 构建通过不等于 UBSan 通过。
- 已有 JUnit 的 12 个 CPU 方法在验收 JAR 和 observer JAR 各用独立 JVM 执行，共 24 次通过。包括递归编译/调用包拒绝、递归动作拒绝、VIEW 组合拒绝和 CSR wire header 检查。没有选择依赖设备且会被 Assume 跳过的方法。
- 没有运行合并 JUnit 套件，没有重跑或修复旧合并失败和全库测试编译问题。GPU 递归、primed、容量/fail-stop、重试运行回归及四种 sanitizer 均未执行。

### 新 CPU CLI 对照未完成

尝试用验收 JAR 启动新的纯 CPU 参考，失败分三组保留：

| 目录 | 退出码 | 原因 |
|---|---:|---|
| `cpu-reference` | 每项 1 | 手工组装 JAR 不能通过 `java -jar` 启动 |
| `cpu-reference-corrected` | 每项 1 | 改用 classpath 后缺少外部 mail 依赖 |
| `cpu-reference-with-dependencies` | 每项 255 | 补齐历史依赖；解析成功，FPSet 初始化的 RMI 监听被沙箱禁止 |

最后一组实际错误为 `java.rmi.server.ExportException: Listen failed on port: 0`，内部为 `java.net.SocketException: Operation not permitted`。`FPSet` 继承 `UnicastRemoteObject`，当前没有通过改动生产源码或替换 visited 来绕过这一限制。8 项均在探索开始前失败，不作为 CPU 正确性或性能样本。每项完整 argv、预期和实际退出码、模型/cfg/JAR 哈希及原始输出均保留。运行期间存在编译负载，即使成功也只会作为语义参考。

修正后的脚本采用历史 CPU classpath 依赖，不携带任何 checked-auto/GPU Java 属性；失败不覆盖前一组目录。

## 待执行验收、性能判断及决定

`prepare_segment_validation.py` 保存 67 条尚未执行的 GPU 命令到 `pending-gpu-plans.json`，每条显式为 `NOT_RUN_GPU_UNAVAILABLE`。包括纯 observer 开启/关闭及原产物的完整 Medium，8/16/32/64-block 的六层预检和十层观测、四种 sanitizer、完整后继/身份 oracle，以及各 launch 候选的固定完整性能顺序。

普通性能顺序预先固定为 warm A/B，随后 AB/BA/AB；每次为独立进程，A 使用验收 JAR/native，B 使用无 observer 的 launch 实验。每个 launch 规模分别归因，不根据最好的单次时间挑选。恢复设备后仍须先验证 observer 完整性和开销，执行资源采样及上限，再按结果选择是否进行完整候选验收。

完整 edge oracle 使用已有 `GpuRecursiveEdgeAudit` 和独立 `edge-audit-java` 观测 JAR，以 CPU TLC 对 GPU 实际完整代表逐 source 枚举完整后继多重集，核对 VIEW fingerprint、稳定 ID 双射和最终结果；它不驱动 GPU visited。只有普通完整候选通过此 oracle、相关错误语义和 sanitizer，且至少三对端到端样本有稳定收益，才能考虑接受。任何公共路径变化还需要非递归定向退化实验。这些 pending 命令和门槛不是已通过的证据。

本轮没有新建模型或缩小原 cfg，没有运行 Large。递归 VIEW、高阶递归实参、生成后继中的递归动作的既有限制没有扩展；不能将这些拒绝路径算作递归功能验证通过。

| 问题 | 本轮结论 |
|---|---|
| 压缩是否重新执行递归 Next | 已有源码证据确认不会，本轮观测保持该边界 |
| generation、成功/失败压缩实测排序 | UNKNOWN，设备不可用 |
| 8-block 是否为首要瓶颈 | NOT_VALIDATED |
| 16/32/64-block 端到端收益及显存峰值 | NOT_VALIDATED |
| Medium 新 GPU 正确性/后继/VIEW/ID 对照 | NOT_RUN；历史验收仅适用于原产物 |
| 普通完整三对实验、MAD/范围/配对差值 | 无新样本，不能计算 |
| 其他模型性能回退 | 无新候选运行数据；生产源码和默认产物未改变 |

唯一可引用的 Medium GPU 普通完整时间仍是历史的 324.38 / 318.61 / 324.60 秒，中位数 324.38 秒；CPU 32.84 秒也是历史中位数。历史 Medium 为 generated 1,120,079、distinct 530,587、queue 0、depth 11，TypeInvariant、SafetyInvariant 和死锁检查通过，原配置未声明活性性质。这些不是新 observer/launch 实验的检测结论。

**决定：保留实验，不接受新优化。** 当前验收实现继续保留。不能宣称剩余瓶颈已定位、递归并发增加已提速、性能问题已解决或新候选不影响其他模型效率。

## 产物审计附录

两套 native 独立构建均退出 0；observer 用时 1,251.35 秒，launch-experiment 用时 1,262.17 秒。构建时间不属于模型性能数据。编译期间包含正常的递归栈大小不能静态确定的 ptxas 警告，完整日志保留。

| 产物 | SHA-256 |
|---|---|
| observer JAR | `8425d1fc44da50e00d56847dd6aa74e1cbe49a81a4ae1b58e09c65125d1f1961` |
| observer native | `7f98f64a612c6d4f0dc13cf06e8eb890ce2fb83b29e29812eafbb9950200c3fe` |
| launch-experiment JAR | `435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a` |
| launch-experiment native | `349ec6f0d21e1a48846d9d83da1d3eb52bd939f7664c5473cd98a63b3f0f7260` |

`NativeLoadProbe` 在验收、observer、launch-experiment 三个独立 JVM 中均退出 0，读取既有 visited ABI=1。该入口不查询设备、不执行 kernel，不能把 JNI 加载成功算作 GPU 验证通过。

产物审计命令：

```bash
python3 tools/gpu_profile/audit_segment_products.py --root /data/tmp/nano-medium-timeline-20261115 --output /data/tmp/nano-medium-timeline-20261115/product-audit
```

审计重新核对每个快照的源码摘要与产物摘要，并保存逐函数 device 指令摘要、完整 SASS、resource dump 和 Java class 差异。`REG:255`、`STACK:UNKNOWN`、`LOCAL:0` 是编译产物声明，不能证明被调用函数没有动态栈、spill 或运行时占用问题。

实际比较结果：两套新 native 的 **81 个 device 函数指令摘要均与验收产物相同**。resource dump 原始文件仅有两行 source `identifier` 路径差异；只去掉这些路径行后，全部 resource 字段完全相同。raw `resource_dump_identical=false` 保留于原审计 JSON；补充结果见 `resource-comparison.json`，没有删除或忽略寄存器、栈、local/shared memory 等字段。

```bash
python3 tools/gpu_profile/audit_segment_products.py --output /data/tmp/nano-medium-timeline-20261115/product-audit --compare-existing-resources
```

launch 实验 JAR 与验收 JAR 逐项一致；observer JAR 仅 `GpuTlaCheckedFrontier.java` 生成的 12 个 class 有字节变化，其他 entries 一致。上述检查支持“device evaluator 和既有 kernel 编译资源未被此次 host 改动改变”，不能替代 launch 并发安全、运行时内存峰值、observer 扰动或端到端效率实验。
