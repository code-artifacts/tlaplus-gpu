# 通用 GPU TLC 优化与 L20 对照实验

随仓库归档的[模型清单](../docs/experiments/optimization/general-20261201/models.tsv)和[最终矩阵日志](../docs/experiments/optimization/general-20261201/final-matrix.log)可从[实验索引](../docs/experiments/README.md)查阅。

在 TLA+ 模型所生成的 IR 和值布局上选择固定计划。分支、性质与指纹优化均不读取模型名、变量名、常量取值签名或文件路径。基于 `Cfinal` 运行基线和两个修订阶段的独立产物。仓库既有 JAR 与原生库仍供旧入口使用，这轮通过显式路径加载实验产物。[Git 起点](/home/ubuntu/tlc-general.jiCsOUD7/initial.status) · [基线哈希](/home/ubuntu/tlc-general.jiCsOUD7/baseline.sha256) · [设备](/home/ubuntu/tlc-general.jiCsOUD7/gpu.txt) · [CPU 拓扑](/home/ubuntu/tlc-general.jiCsOUD7/cpu.txt)

## 完整进程墙钟

单位为秒。每格依次给出中位数、最小值至最大值和有效次数。CPU 用 1、8、24、48 worker，表中的多核比值取 8、24、48 三个中位数的最小值。48 个逻辑 CPU、24 个物理核、单张 L20。使用相同模型配置、指纹种子和终止条件。GPU 生产构建为 CUDA `-O3 -arch=sm_89`，正式样本只启用轻量 CUDA 事件，诊断计数单独构建。原矩阵交错执行 CPU 与第一版 GPU，修订后的两阶段另交错执行。部分早期样本与编译同时发生，原始样本一并保留。峰值为每进程的 `nvidia-smi` 轮询采样。[模型清单](/home/ubuntu/tlc-general.jiCsOUD7/models.tsv) · [原矩阵](/home/ubuntu/tlc-general.jiCsOUD7/matrix.log) · [最终两阶段矩阵](/home/ubuntu/tlc-general.jiCsOUD7/final-matrix.log)

| 模型及分组 | CPU 1 | CPU 8 | CPU 24 | CPU 48 | GPU 基线 | 加排序缓存 | 加性质优化 | 加分支计划 | 最快多核 CPU ÷ 最终 GPU | GPU 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nested / development | 0.844 (0.842–0.849, n=3) | 0.850 (0.848–0.851, n=3) | 0.878 (0.868–0.897, n=3) | 0.914 (0.894–0.929, n=3) | 1.579 (1.575–1.580, n=3) | 1.580 (1.580–1.584, n=3) | 1.582 (1.566–1.584, n=3) | 1.573 (1.568–1.579, n=3) | 0.540× | 21286 |
| structures / development | 105.880 (103.430–121.475, n=3) | 23.867 (23.633–27.039, n=3) | 10.650 (9.904–12.198, n=3) | 9.089 (7.936–10.060, n=3) | 2.728 (2.725–2.819, n=3) | 2.734 (2.719–2.751, n=3) | 2.719 (2.707–2.736, n=3) | 2.769 (2.759–2.778, n=3) | 3.282× | 21466 |
| coffee / holdout | 1.631 (1.630–1.639, n=3) | 1.651 (1.532–1.654, n=3) | 1.547 (1.544–1.682, n=3) | 1.585 (1.524–1.839, n=3) | 1.753 (1.752–1.761, n=3) | 1.779 (1.772–1.780, n=3) | 1.767 (1.764–1.783, n=3) | 1.766 (1.764–1.792, n=3) | 0.876× | 22562 |
| dynamic / holdout | 0.845 (0.845–0.846, n=3) | 0.854 (0.853–0.858, n=3) | 0.883 (0.871–0.883, n=3) | 0.898 (0.894–0.905, n=3) | 1.574 (1.572–1.574, n=3) | 1.571 (1.567–1.572, n=3) | 1.570 (1.570–1.578, n=3) | 1.572 (1.567–1.581, n=3) | 0.544× | 22440 |
| recursive / holdout | 0.867 (0.863–0.877, n=3) | 0.872 (0.868–0.875, n=3) | 0.900 (0.892–0.901, n=3) | 0.933 (0.929–0.952, n=3) | 1.607 (1.601–1.608, n=3) | 1.606 (1.605–1.606, n=3) | 1.605 (1.603–1.605, n=3) | 1.608 (1.596–1.610, n=3) | 0.542× | 23264 |
| paxos / regression | — | — | — | — | — | — | — | — | — | — |
| slush / regression | — | — | — | — | — | — | — | 139.077 (139.077–139.077, n=1) | — | 22510 |
| choice / regression | 0.853 (0.850–0.856, n=3) | 0.857 (0.850–0.862, n=3) | 0.900 (0.882–0.907, n=3) | 0.923 (0.916–0.941, n=3) | 1.580 (1.575–1.603, n=3) | 1.577 (1.574–1.582, n=3) | 1.588 (1.581–1.590, n=3) | 1.578 (1.569–1.582, n=3) | 0.543× | 22424 |
| wide / development | 1.045 (1.041–1.064, n=3) | 1.045 (1.032–1.048, n=3) | 1.071 (1.039–1.110, n=3) | 1.161 (1.146–1.169, n=3) | 2.119 (2.108–2.128, n=3) | 2.026 (2.023–2.033, n=3) | 1.946 (1.942–1.956, n=3) | 2.251 (2.244–2.254, n=3) | 0.464× | 22440 |

开发集 **0/3** 达到 5×，留出集 **0/3**。GGpuComplexAllSyntax4096 的 3.28× 是最终版最快的 CPU 对照，旧 GPU 基线已达到约 3.33×。WideSubset 的排序缓存阶段缩短约 4.4%，性质阶段继续缩短约 3.9%，加上分支并行后比上一步慢约 15.6%，比原 GPU 基线慢约 6.2%。小图和其他用例中的亚百分比变化落在进程噪声量级。

以下吞吐量为 TLC 生成计数扣除一个初始状态后除以完整进程中位数，可能包含重复后继。CoffeeCan 有多个初始状态，该换算仍包括其余初始状态。融合时间以 CUDA 事件相加。

```text
nested baseline throughput=2 fused=0.0038  ['5', '4', '0']
nested fingerprint throughput=2 fused=0.0038 delta=+0.12% ['5', '4', '0']
nested invariants-v2 throughput=2 fused=0.0040 delta=+0.09% ['5', '4', '0']
nested next-v2 throughput=2 fused=0.0040 delta=-0.55% ['5', '4', '0']
nested total change -0.34915985880430433
structures baseline throughput=98397127 fused=1.0020  ['268435457', '16384', '0']
structures fingerprint throughput=98177547 fused=1.0153 delta=+0.22% ['268435457', '16384', '0']
structures invariants-v2 throughput=98719850 fused=1.0073 delta=-0.55% ['268435457', '16384', '0']
structures next-v2 throughput=96940646 fused=1.0485 delta=+1.84% ['268435457', '16384', '0']
structures total change 1.502446717007877
coffee baseline throughput=16425 fused=0.0025  ['28802', '7380', '0']
coffee fingerprint throughput=16187 fused=0.0026 delta=+1.47% ['28802', '7380', '0']
coffee invariants-v2 throughput=16296 fused=0.0027 delta=-0.67% ['28802', '7380', '0']
coffee next-v2 throughput=16312 fused=0.0028 delta=-0.10% ['28802', '7380', '0']
coffee total change 0.6946030297934724
dynamic baseline throughput=4 fused=0.0038  ['8', '4', '0']
dynamic fingerprint throughput=4 fused=0.0039 delta=-0.18% ['8', '4', '0']
dynamic invariants-v2 throughput=4 fused=0.0039 delta=-0.08% ['8', '4', '0']
dynamic next-v2 throughput=4 fused=0.0040 delta=+0.12% ['8', '4', '0']
dynamic total change -0.1419666113792628
recursive baseline throughput=1 fused=0.0049  ['4', '4', '0']
recursive fingerprint throughput=1 fused=0.0049 delta=-0.09% ['4', '4', '0']
recursive invariants-v2 throughput=1 fused=0.0051 delta=-0.04% ['4', '4', '0']
recursive next-v2 throughput=1 fused=0.0051 delta=+0.16% ['4', '4', '0']
recursive total change 0.026972073966469168
slush next-v2 throughput=468362 fused=129.9272  ['65138523', '9886336', '0']
choice baseline throughput=22 fused=0.0039  ['37', '13', '0']
choice fingerprint throughput=22 fused=0.0040 delta=-0.18% ['37', '13', '0']
choice invariants-v2 throughput=22 fused=0.0041 delta=+0.69% ['37', '13', '0']
choice next-v2 throughput=22 fused=0.0040 delta=-0.62% ['37', '13', '0']
choice total change -0.11593180878275433
wide baseline throughput=28314 fused=0.5370  ['60001', '36001', '0']
wide fingerprint throughput=29611 fused=0.4480 delta=-4.38% ['60001', '36001', '0']
wide invariants-v2 throughput=30827 fused=0.3766 delta=-3.94% ['60001', '36001', '0']
wide next-v2 throughput=26658 fused=0.6823 delta=+15.64% ['60001', '36001', '0']
wide total change 6.212149257484767
```

## 实现范围

- **指纹。** `FingerprintOrder::prepare` 按设备堆和相对深度缓存已经验证的排序下标。每条最多 32 项、4,096 槽，约 576 KiB。只接受当前输入段不可变的堆对象和置换编号 0，碰撞、无法发布和其他置换沿用原排序。段间在计算流清空，仍扣除原工作区额度，保留深度、比较方向、失败状态和词序。未引入跨段缓存。[GPUCheckedFingerprintPresort.cuh](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedFingerprintPresort.cuh) · [段初始化与缓存释放](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu)
- **不变量。** 语义表达式描述符载入已证明的读取集合。在同一 warp、同一不变量序号内按依赖根偏移精确分组，共享代表的成功结果。特殊的有限域成员判断使用协作归约，要求左侧是显式集合，且谓词是已审核的直接读值与成员判断序列。类型不符沿用原求值。可证明无需分配的性质不领取工作值堆尾部的私有切片。只为最多 19 个可编码根槽做该分析。一般量词、多重绑定、跨状态历史验证缓存和按规模独立预算的临时池尚未实现。[GpuCheckedTlaIR.java](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIR.java) · [GpuCheckedTlaSuccessorIR.java](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaSuccessorIR.java)
- **Next。** 设备上的固定任务表保存分支和外层选项步幅，最多 32 条描述符。内核用隐式索引枚举源状态任务，按源状态窗口分批，保留原候选和每源后继计数。现有编译标记只拆可证明安全的首个枚举域，依赖的内层仍在建立绑定后由同一游标求值。关系程序、超出计划大小的分支沿用旧路径。任意候选任务可暂停续跑的显式设备队列、依赖内域的二次派发和减少段间同步尚未实现。[任务建立与内核调度](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu)
- **容量。** 保留现有 CUDA 可用显存检查、位宽与原生容量错误。工作堆仍用 64 位 word 和 32 位 offset。位宽、私有区的尾部布局及指纹容量随模式不同。实验另外扩大配置的 visited 槽和工作堆增量，并记录实际峰值。现有 `checked-auto` 的状态及 Action 约束边界、`normalized64` 对 VIEW 和非平凡对称性的边界仍适用。VIEW、对称性验证使用 `fp64-digest`。[后端计划](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedExecutionPlan.java)

### 独立诊断构建

累计字段中的候选指性质求值机会或由新任务计划生成的候选。协作组可只有一个活跃 lane。`dynamic` 的组数小于候选数，`recursive` 继续执行原路径。

- `wide` 的末次快照为 `fingerprintLookups=60000 fingerprintHits=53855 invariantCandidates=60000 invariantGroups=13500 cooperativeGroups=13500 nextCandidates=60000`。[run.log](/home/ubuntu/tlc-general.jiCsOUD7/runs/wide-diagnosticr-1-diagnostic-fixed/run.log)
- `dynamic` 的末次快照为 `fingerprintLookups=6 fingerprintHits=3 invariantCandidates=7 invariantGroups=5 cooperativeGroups=0 nextCandidates=7`。[run.log](/home/ubuntu/tlc-general.jiCsOUD7/runs/dynamic-diagnosticr-1-diagnostic-fixed/run.log)
- `recursive` 的末次快照为 `fingerprintLookups=0 fingerprintHits=0 invariantCandidates=0 invariantGroups=0 cooperativeGroups=0 nextCandidates=0`。[run.log](/home/ubuntu/tlc-general.jiCsOUD7/runs/recursive-diagnosticr-1-diagnostic-fixed/run.log)

最终无 VIEW、无调用版通用展开内核由 ptxas 报出 255 registers、63,088 字节栈帧、444 字节 spill stores 和 472 字节 spill loads。原构建对应为 255、60,256、408、460。新增工作计划目前没有解除每线程资源限制。[最终 ptxas 输出](/home/ubuntu/tlc-general.jiCsOUD7/next-v2/build.log)

### 大容量回归

| visited 槽 | 工作堆追加 words | 峰值 MiB | 完整进程秒 | 退出码 | 日志 |
|---:|---:|---:|---:|---:|---|
| 536,870,912 | 1,073,741,824 | 29,608 | 2.323 | 0 | [run.log](/home/ubuntu/tlc-general.jiCsOUD7/runs/wide-next-v2-1-capacity-large/run.log) |
| 1,073,741,824 | 1,342,177,280 | 37,800 | 2.435 | 0 | [run.log](/home/ubuntu/tlc-general.jiCsOUD7/runs/wide-next-v2-1-capacity-larger/run.log) |

WideSubset 的固定配置峰值为 22,440 MiB，visited 为 268,435,456 槽，工作堆追加 536,870,912 个 word。扩容样本的终态为 60,001 generated、36,001 distinct、0 on queue。最大一组 `normalized64` visited 的 key 与 ID 主体合计 12 GiB，工作堆增量 10 GiB。原排序工作区 128 MiB，新增缓存约 576 KiB，性质切片最多 1 GiB，任务计划最大 384 字节。数据证明该配置能分配并完成检测，实际只访问了 36,001 个不同状态，尚无十亿状态检测数据。

## 正确性与回归

- `choice` 共 18 个成功 GPU 进程，逐层计数一致。
- `coffee` 共 18 个成功 GPU 进程，逐层计数一致。
- `dynamic` 共 18 个成功 GPU 进程，逐层计数一致。
- `nested` 共 18 个成功 GPU 进程，逐层计数一致。
- `paxos-prefix` 共 6 个成功 GPU 进程，逐层计数一致。
- `recursive` 共 18 个成功 GPU 进程，逐层计数一致。
- `slush` 共 1 个成功 GPU 进程，逐层计数一致。
- `structures` 共 18 个成功 GPU 进程，逐层计数一致。
- `wide` 共 18 个成功 GPU 进程，逐层计数一致。

- CPU oracle 对若干小模型比较逐层完整已接受状态。缩小的 WideSubset 分别用 `cursor` 和 `presort`、`normalized64` 与 `fp64-digest` 比较内容。另核对递归与 VIEW 的完整转移边、逐值 FP64/digest/normalized64 探针、重复目标的 Action 违反、指定死锁与不变量见证。孤立的 JUnit 用例共 6 次通过，覆盖 VIEW 与对称性的组合以及 GPU 性质失败。[validation-v2.log](/home/ubuntu/tlc-general.jiCsOUD7/validation-v2.log) · [extra-validation-v2.log](/home/ubuntu/tlc-general.jiCsOUD7/extra-validation-v2.log) · [junit-v2.log](/home/ubuntu/tlc-general.jiCsOUD7/junit-v2.log)
- 通用 oracle 的关系组合用例受标准 CPU TLC 对 Action composition 的支持限制。修正 primed fixture 的模块名与配置名后，旧版和新版均与 CPU oracle 匹配。`GGpuSymmetrySmall` 在指纹阶段和最终版的通用 oracle 均报告非法分段数据形状。对称性的通过证据来自上述 JUnit 用例。早期宽前沿 oracle 使用较小的工作堆导致基线溢出，正式测量使用固定容量，状态对照使用缩小后的实例。完整小图与有限测试范围以原始日志为准。
- 独立的空枚举与短路除零测试在 CPU、GPU 基线和最终版均得到 3 generated、2 distinct、0 on queue。使用 checked-auto 的默认容量和指纹参数时，留出的动态枚举与递归模型运行成功。CoffeeCan 在旧版和新版均在首层报告 `status=5`，仅改为 `normalized64` 仍复现。表中 CoffeeCan 成绩使用与其他正式 GPU 对照相同的固定实验配置。 [空枚举、短路与默认配置记录](/home/ubuntu/tlc-general.jiCsOUD7/smoke.log) · [CoffeeCan 旧新版复核](/home/ubuntu/tlc-general.jiCsOUD7/coffee-default.log) · [primed 对照](/home/ubuntu/tlc-general.jiCsOUD7/short-validation.log)
- 构建哈希与 JVM 库路径核验出现差异的记录为 []。[artifact-audit.json](/home/ubuntu/tlc-general.jiCsOUD7/artifact-audit.json)

- MCPaxos 前 11 层，`baseline-prefix` 完整进程中位数 7.377 秒，范围 7.366–7.393 秒，n=3。使用测量专用 JAR，结束时保留 48,572 个待展开状态。
- MCPaxos 前 11 层，`next-v2-prefix` 完整进程中位数 7.462 秒，范围 7.459–7.551 秒，n=3。使用测量专用 JAR，结束时保留 48,572 个待展开状态。
- SlushMedium 全程新版 139.077 秒，采样峰值 22,510 MiB，进程退出码 0，一轮回归。旧构建历史中位数为 110.320 秒。GPU 参数相同，新旧 90 层的 generated、distinct、frontier 完全一致。该模型的 60 个分支超过当前任务表上限，回到原 Next 调度。[run.log](/home/ubuntu/tlc-general.jiCsOUD7/runs/slush-next-v2-1-1-fixed/run.log) · [历史基线](/home/ubuntu/tlaplus-gpu/research/GPU_TLC_L20_Optimization_20261130.md)

## 复现

```bash
cd /home/ubuntu/tlc-general.jiCsOUD7
./build-stage.sh invariants-v2
./build-stage.sh next-v2
python3 measure.py wide baseline 1 reproduce
python3 measure.py wide next-v2 1 reproduce
python3 measure.py wide cpu 8 reproduce
python3 summarize.py
python3 audit.py
```

各阶段目录保存源码快照、JAR、动态库和构建日志。每个运行目录的 `command.json` 带完整命令和 SHA-256，`lib.log` 带实际加载路径，`result.json` 带进程计时。原工作区修改的起始补丁单独记录。[原始运行目录](/home/ubuntu/tlc-general.jiCsOUD7/runs) · [起始补丁](/home/ubuntu/tlc-general.jiCsOUD7/initial.patch) · [历史模型回归及容量结果](/home/ubuntu/tlc-general.jiCsOUD7/regressions.log) · [最终产物哈希](/home/ubuntu/tlc-general.jiCsOUD7/next-v2/sha256)
