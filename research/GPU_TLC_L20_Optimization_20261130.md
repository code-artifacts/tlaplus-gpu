# L20 上的 GPU TLC 优化实验

截至 2026-12-01 14:40:49（服务器本地时间）。表中仅计入已退出且终态计数吻合的完整进程。n 表示有效重复数，括号内给出最小值和最大值。

## 完整检测

| 模型 | generated / distinct | 最快多核 CPU | CPU 秒 | 原 step3 秒 | 最终 C 秒 | CPU ÷ 最终 GPU | 最终 GPU 峰值 MiB |
|---|---:|---:|---|---|---|---:|---:|
| MCPaxos | 70,696,917 / 8,220,065 | 48 worker | 95.381（91.373–99.389，n=2） | 3126.492（3117.674–3135.310，n=2） | 1793.417（1793.247–1795.681，n=3） | 0.0532× | 22518 |
| SlushMedium | 65,138,523 / 9,886,336 | 24 worker | 27.822（27.541–28.525，n=3） | 87.155（85.951–87.226，n=3） | 110.320（109.643–113.869，n=3） | 0.2522× | 22510 |
| GGpuChoiceReuse | 37 / 13 | 8 worker | 0.858（0.851–0.863，n=3） | 1.178（1.168–1.197，n=3） | 1.172（1.168–1.174，n=3） | 0.7319× | 13674 |

比较同一模型、常量、性质和终止条件。最快多核配置取 8、24、48 worker 各组完整墙钟中位数的最小值。GPU 使用一张 L20 和一个 Java worker。GPU 完整进程启用 TLC_GPU_NORMALIZED64_EVENTS=1 进行融合事件计时，前缀使用相同性质设置。显存为 nvidia-smi 对该进程的采样最大值。少数早期样本采集时有独立 CPU 任务或构建负载。正式检查保留各构建的实际样本数。

## 分阶段完整进程

| 模型 | 构建或 CPU worker | 墙钟秒（范围、次数） | 候选/s | 融合事件秒 | 相对前一阶段的时间变化 |
|---|---|---|---:|---:|---:|
| MCPaxos | CPU 1 | 1669.044（1666.991–1671.097，n=2） | 42,358 | — | — |
| MCPaxos | CPU 8 | 238.117（237.009–239.225，n=2） | 296,900 | — | — |
| MCPaxos | CPU 24 | 106.275（101.684–110.866，n=2） | 665,225 | — | — |
| MCPaxos | CPU 48 | 95.381（91.373–99.389，n=2） | 741,208 | — | — |
| MCPaxos | step3 | 3126.492（3117.674–3135.310，n=2） | 22,612 | 1977.157 | — |
| MCPaxos | neg | 第 9 层工作堆溢出，完成 8 层 | — | — | — |
| MCPaxos | A1r | 5451.857（5368.928–5507.298，n=3） | 12,967 | 5439.549 | — |
| MCPaxos | A2r | 5470.976（5444.151–5583.503，n=3） | 12,922 | 5458.711 | +0.4% |
| MCPaxos | Br | 2038.169（2025.748–2050.589，n=2） | 34,686 | 2026.167 | -62.7% |
| MCPaxos | Cfinal | 1793.417（1793.247–1795.681，n=3） | 39,420 | 1781.930 | -12.0% |
| SlushMedium | CPU 1 | 210.026（208.893–211.997，n=3） | 310,146 | — | — |
| SlushMedium | CPU 8 | 40.421（39.957–40.704，n=3） | 1,611,511 | — | — |
| SlushMedium | CPU 24 | 27.822（27.541–28.525，n=3） | 2,341,290 | — | — |
| SlushMedium | CPU 48 | 28.034（27.046–28.923，n=3） | 2,323,540 | — | — |
| SlushMedium | step3 | 87.155（85.951–87.226，n=3） | 747,389 | 77.921 | — |
| SlushMedium | neg | 87.783（86.853–90.524，n=3） | 742,037 | 79.430 | +0.7% |
| SlushMedium | A1r | 116.425（113.103–118.532，n=3） | 559,487 | 106.039 | +32.6% |
| SlushMedium | A2r | 112.795（110.813–114.356，n=3） | 577,494 | 103.933 | -3.1% |
| SlushMedium | Br | 115.129（112.633–115.537，n=3） | 565,788 | 104.910 | +2.1% |
| SlushMedium | Cfinal | 110.320（109.643–113.869，n=3） | 590,452 | 102.036 | -4.2% |
| GGpuChoiceReuse | CPU 1 | 0.865（0.850–0.868，n=3） | 42 | — | — |
| GGpuChoiceReuse | CPU 8 | 0.858（0.851–0.863，n=3） | 42 | — | — |
| GGpuChoiceReuse | CPU 24 | 0.889（0.889–0.897，n=3） | 41 | — | — |
| GGpuChoiceReuse | CPU 48 | 0.974（0.937–0.984，n=3） | 37 | — | — |
| GGpuChoiceReuse | step3 | 1.178（1.168–1.197，n=3） | 31 | 0.004 | — |
| GGpuChoiceReuse | neg | 1.170（1.159–1.189，n=3） | 31 | 0.004 | -0.7% |
| GGpuChoiceReuse | A1r | 1.178（1.178–1.188，n=3） | 31 | 0.004 | +0.7% |
| GGpuChoiceReuse | A2r | 1.176（1.170–1.185，n=3） | 31 | 0.004 | -0.2% |
| GGpuChoiceReuse | Br | 1.171（1.169–1.190，n=3） | 31 | 0.004 | -0.4% |
| GGpuChoiceReuse | Cfinal | 1.172（1.168–1.174，n=3） | 31 | 0.004 | +0.1% |

## 完整检测阶段结论

- MCPaxos 最终 GPU 相对本轮 step3 的墙钟变化为 -42.6%。
- MCPaxos 的最大阶段收益来自 B。A2 → B 节省 3432.8 秒，B → C 节省 244.8 秒。
- SlushMedium 最终 GPU 相对本轮 step3 的墙钟变化为 +26.6%。
- GGpuChoiceReuse 最终 GPU 相对本轮 step3 的墙钟变化为 -0.5%。
- 最终 GPU 在已有完整对照的模型中超过最快实测多核 CPU 的模型数为 0。

吞吐按（generated − 1 个初始状态）÷ 完整进程墙钟计算。负值表示用时下降。早期样本中 Java 和原生输出偶有行交错，表内融合事件总时间仅合计可解析事件。

## 阶段的实现与证据

- A1 沿用直接检查函数集成员、记录字段和子集的 IR。新增性质常量折叠、同环境且已通过的首个不变量复用、有界线程私有临时区，以及单次性质内至多八个封闭函数构造结果的复用。私有区保存本次布尔求值的对象，性质仅返回布尔值；候选根和下一层根只来自 Next。原分段工作堆的容量参数保持固定，另加有界暂存区。MCPaxos 与 SlushMedium 上新增区为 1 GiB。由于每个执行线程拥有一片暂存区，实际每次启动最多 8,192 个线程。C 的四路并行因此最多同时提交 2,048 个源状态。两次分配量应区分全段累计与单次峰值。
- A2 在活跃 warp 中逐一匹配完整状态的所有变量根偏移，同一堆上不可变且逐项完全相等才共享检查结果。初始状态沿用 TLC 验证，Java 接管的性质沿用原计划。checked-auto 在编译计划阶段拒绝包含状态或 Action 约束的配置，因此本轮没有约束外候选可供设备端共享。VIEW 投影、对称代表、指纹或 visited 命中均不能单独触发共享。每条边仍先统计原始后继并检查 Action，再做不变量和指纹；层发布仍等待所有检查。最终版在性质错误时由赢得状态码 CAS 的同一线程记录性质号、源序号与候选根，再从工作堆取出两状态可达对象作为见证。
- B 在 presort 中先按记录字段个数分组，组内用原形状证明能否安全排序；不能证明或超出工作空间时保留原方向敏感的比较。cursor 保持独立。归一化、对称置换和 visited 插入规则沿用原路径。
- C 的编译期标记只接受单变量读取或常量返回的首个枚举域；每批固定四个工作线程分担一个可拆源状态。Cfinal 将外层选项作为大小为 1 的任务，线程跨步处理后续选项。依赖外层的内域先绑定再按原游标展开。关系程序及无法证明独立的分支按原方案执行。MCPaxos 命中 6 个表达式，Slush 命中 0 个。Cr 是早期按域长度均分四段的版本，单独保留。

[ir.before](/home/ubuntu/tlc-study.4mewt5Lk/ir.before) · [ir.A1r](/home/ubuntu/tlc-study.4mewt5Lk/ir.A1r) · [mixed/run.log](/home/ubuntu/tlc-study.4mewt5Lk/mixed/run.log) · [check.log](/home/ubuntu/tlc-study.4mewt5Lk/check.log) · [campaign.log](/home/ubuntu/tlc-study.4mewt5Lk/campaign.log) · [verify-final.log](/home/ubuntu/tlc-study.4mewt5Lk/verify-final.log) · [extra.log](/home/ubuntu/tlc-study.4mewt5Lk/extra.log) · [neg-test.log](/home/ubuntu/tlc-study.4mewt5Lk/neg-test.log) · [junit.log](/home/ubuntu/tlc-study.4mewt5Lk/junit.log)

## 固定深度

以下 GPU 旧版本计入已提交的前 11 层；观察日志后终止的进程还可能开始下一层，故这组只使用层累计时间。

| MCPaxos 前 11 层 | 层累计秒 |
|---|---|
| step3 | 14.080（14.030–14.131，n=2） |
| neg | — |
| A1r | 10.261（10.260–10.585，n=3） |
| A2r | 10.381（10.335–10.521，n=3） |
| Br | 6.436（6.363–6.452，n=3） |
| Cr | 5.610（5.563–5.671，n=3） |

前 15 层均使用 step3 JAR 在 Java 检查性质，两次交错替换 B 的原生库后，层累计中位数由 137.766 秒降至 105.887 秒。融合内核时间由 51.751 秒降至 18.911 秒。[prefix-supplement.log](/home/ubuntu/tlc-study.4mewt5Lk/prefix-supplement.log)

以下前缀使用专用测量 JAR。CPU 扩展 TLC level ≤ 指定深度的源，GPU 提交同一深度后结束。最终进程的 generated 含一个初始状态，GPU 层日志仅计算后继。MCPaxos 与 GGpuChoiceReuse 采用 Worker 深度截断。SlushMedium 的原截断样本中，CPU 48 worker 与 GPU 的边界计数出现差异。SlushMedium 的正式 CPU 前缀使用临时 JAR，在 StateQueue 实施层屏障并保留边界 Frontier。两种测量 JAR 只用于固定深度实验。纳入的每个样本均核对 generated 和 distinct。

| 模型及深度 | 构建 | 进程墙钟秒 | CPU ÷ 最终 GPU |
|---|---|---|---:|
| MCPaxos 11 层 | cpu-prefix / 1 | 12.280（12.224–12.515，n=3） | — |
| MCPaxos 11 层 | cpu-prefix / 8 | 4.027（3.913–4.082，n=3） | — |
| MCPaxos 11 层 | cpu-prefix / 24 | 3.023（2.907–3.027，n=3） | — |
| MCPaxos 11 层 | cpu-prefix / 48 | 3.052（3.049–3.111，n=3） | — |
| MCPaxos 11 层 | Cfinal-prefix / 1 | 7.350（7.348–7.450，n=3） | 0.4113× |
| SlushMedium 40 层 | cpu-layered-prefix / 1 | 51.533（50.822–51.555，n=3） | — |
| SlushMedium 40 层 | cpu-layered-prefix / 8 | 11.228（11.101–11.240，n=3） | — |
| SlushMedium 40 层 | cpu-layered-prefix / 24 | 8.337（8.253–8.689，n=3） | — |
| SlushMedium 40 层 | cpu-layered-prefix / 48 | 8.741（8.514–8.918，n=3） | — |
| SlushMedium 40 层 | Cfinal-prefix / 1 | 24.097（23.940–24.240，n=3） | 0.3460× |
| GGpuChoiceReuse 2 层 | cpu-prefix / 1 | 0.860（0.858–0.860，n=3） | — |
| GGpuChoiceReuse 2 层 | cpu-prefix / 8 | 0.861（0.855–0.861，n=3） | — |
| GGpuChoiceReuse 2 层 | cpu-prefix / 24 | 0.900（0.884–0.904，n=3） | — |
| GGpuChoiceReuse 2 层 | cpu-prefix / 48 | 0.931（0.927–0.933，n=3） | — |
| GGpuChoiceReuse 2 层 | Cfinal-prefix / 1 | 1.189（1.182–1.195，n=3） | 0.7244× |

SlushMedium 的 48 worker 原截断测量产生 15,710,177 个状态和 2,588,474 个不同状态，层屏障比较使用 15,710,891 和 2,588,572。原样本留档。[runs/slush-cpu-prefix-48-prefix0/run.log](/home/ubuntu/tlc-study.4mewt5Lk/runs/slush-cpu-prefix-48-prefix0/run.log) · [CPU 前缀测量队列源码](/home/ubuntu/tlc-study.4mewt5Lk/continuation/exact-prefix/StateQueue.java) · [固定深度补测日志](/home/ubuntu/tlc-study.4mewt5Lk/continuation/prefix-matrix-exact.log)

## 设备性质诊断

同深度前 8 层。每次运行独立启动。累计 words 是分配工作量，单次最大值是一次性质调用内累计申请的 words。每个 opcode 的明细在原始日志中。上表的动态指令数是每个 opcode 的调用计数之和。OP 次数与性质调用次数使用不同计数器。

| 版本 | 性质序号 | 动态 IR 指令 | 分配 words | 单次最大 words |
|---|---:|---:|---:|---:|
| diag-neg8 | 0 | 28,631,080 | 14,325,598 | 374 |
| diag-neg8 | 1 | 1,493,081,693 | 394,241,495 | 15,403 |
| diag8 | 0 | 23,104,331 | 5,257,784 | 136 |
| diag8 | 1 | 1,462,986,552 | 377,813,121 | 14,979 |
| diag-fn8 | 0 | 23,104,331 | 5,257,784 | 136 |
| diag-fn8 | 1 | 135,897,312 | 94,799,037 | 2,484 |

MCPaxos 第 8 层的最后一份诊断快照为 42,581 个候选、42,581 次代表检查、0 次共享。诊断构建未进入正式计时。[诊断日志](/home/ubuntu/tlc-study.4mewt5Lk/runs/paxos-Cdiag-1-diag8/run.log)

使用 96 个不同初始状态产生同一个目标的回归中，97 个后继候选只执行了 5 次代表检查，复用了 92 次。不变量失败时，两端均报告失败，并可从 GPU 的见证解码出失败候选 x = 100。[正向复用与失败见证日志](/home/ubuntu/tlc-study.4mewt5Lk/continuation/group-reuse/check.log)

## 正确性与构建

小模型按整层接受状态内容、递归模型按完整转移边集合对照 CPU oracle，另测空枚举、恒假守卫、重复目标上的 Action 违反、不变量失败和死锁。异形记录探针对 fp64-digest 与 normalized64 分别比较，cursor 和 presort 分开对照旧构建。大模型全程核对逐层 generated/distinct/frontier，逐层计数不能证明完整大图逐条一致。[validation](/home/ubuntu/tlc-study.4mewt5Lk/validation) · [mixed/run.log](/home/ubuntu/tlc-study.4mewt5Lk/mixed/run.log) · [extra.log](/home/ubuntu/tlc-study.4mewt5Lk/extra.log) · [verify-final.log](/home/ubuntu/tlc-study.4mewt5Lk/verify-final.log)

| 构建 | 无 VIEW、无调用帧的展开内核 ptxas 记录 |
|---|---|
| A1r | 60240 bytes stack frame, 376 bytes spill stores, 420 bytes spill loads，Used 255 registers, used 0 barriers, 60240 bytes cumulative stack size, 544 bytes cmem[0], 496 bytes cmem[2] |
| A2r | 60240 bytes stack frame, 376 bytes spill stores, 420 bytes spill loads，Used 255 registers, used 0 barriers, 60240 bytes cumulative stack size, 544 bytes cmem[0], 1056 bytes cmem[2] |
| Br | 60240 bytes stack frame, 376 bytes spill stores, 420 bytes spill loads，Used 255 registers, used 0 barriers, 60240 bytes cumulative stack size, 544 bytes cmem[0], 1056 bytes cmem[2] |
| Cr | 60224 bytes stack frame, 412 bytes spill stores, 464 bytes spill loads，Used 255 registers, used 0 barriers, 60224 bytes cumulative stack size, 548 bytes cmem[0], 944 bytes cmem[2] |
| Cfinal | 60256 bytes stack frame, 408 bytes spill stores, 460 bytes spill loads，Used 255 registers, used 0 barriers, 60256 bytes cumulative stack size, 548 bytes cmem[0], 944 bytes cmem[2] |

## 复现与原始产物

分支 clean-master，起点 40e477c4cd4d4746bc7f7981aa14cfa308d32f64。主机为单卡 L20 48 GB、24 个物理核、48 个逻辑 CPU。原仓库一元负号修复保留。各新阶段独立保存 JAR、原生库与修改源文件的快照。旧基线保留原产物和工作区差异，仓库默认运行入口仍使用旧构建。每个样本的 command.json 给出 JVM 命令、环境变量、JAR 及库的 SHA-256，GPU 的 lib.log 给出实际加载路径。

[status](/home/ubuntu/tlc-study.4mewt5Lk/status) · [initial.patch](/home/ubuntu/tlc-study.4mewt5Lk/initial.patch) · [initial.sha256](/home/ubuntu/tlc-study.4mewt5Lk/initial.sha256) · [initial-library.txt](/home/ubuntu/tlc-study.4mewt5Lk/initial-library.txt) · [cpu.txt](/home/ubuntu/tlc-study.4mewt5Lk/cpu.txt) · [gpu.txt](/home/ubuntu/tlc-study.4mewt5Lk/gpu.txt) · [gpu-command.json](/home/ubuntu/tlc-study.4mewt5Lk/gpu-command.json) · [runs](/home/ubuntu/tlc-study.4mewt5Lk/runs) · [bench.py](/home/ubuntu/tlc-study.4mewt5Lk/bench.py) · [build-prefix.py](/home/ubuntu/tlc-study.4mewt5Lk/build-prefix.py)

```bash
cd /home/ubuntu/tlc-study.4mewt5Lk
build_dir=$(mktemp -d -p . rebuild-final.XXXXXXXX)
cp Cfinal/*.java Cfinal/*.cu Cfinal/*.cuh "$build_dir/"
./java-snapshot.sh "$build_dir"
./native-snapshot.sh "$build_dir"
python3 bench.py paxos Cfinal 1 reproduce-paxos
python3 bench.py paxos cpu 48 reproduce-paxos-cpu
```

基线和正式版使用相同的检测参数。小前沿模型另外使用一套缩小的固定容量，同一模型各版本一致。实验标签只在测量驱动中选择输入、容量与重复次序。

## 测量边界与后续热点

探索性 Cr 首次跑完 MCPaxos 33 层为 1826.013 秒，含短时同卡探针。历史 step3 约 3073 秒；这两个样本单列。Slush 第一轮 Cr 为 107.450 秒，step3 为 87.155 秒。Cfinal 的正式重复另见上表。[layer-check.txt](/home/ubuntu/tlc-study.4mewt5Lk/layer-check.txt) · [runs/priority-full/result.json](/home/ubuntu/tlc-study.4mewt5Lk/runs/priority-full/result.json)

融合事件覆盖 Next、性质、指纹和 visited。可将下一轮工作集中在 genericCheckedEvaluateSemanticInvariants 的函数构造遍历、以及 genericResidentStepKernel 的寄存器、栈和每次启动的实际源状态数；尚不能从单个融合事件拆出上述子过程的独立墙钟。


## 主机检查与设备耗时

| 模型 | 版本 | 全进程秒 | 融合事件秒 | Java 等待原生扩展秒 | Java accepted 检查秒 |
|---|---|---:|---:|---:|---:|
| MCPaxos | step3 | 3126.492 | 1977.157 | 1986.693 | 1137.835 |
| MCPaxos | A1r | 5451.857 | 5439.549 | 5450.081 | 0.000 |
| MCPaxos | A2r | 5470.976 | 5458.711 | 5469.196 | 0.000 |
| MCPaxos | Br | 2038.169 | 2026.167 | 2036.375 | 0.000 |
| MCPaxos | Cfinal | 1793.417 | 1781.930 | 1791.625 | 0.000 |
| SlushMedium | step3 | 87.155 | 77.921 | 85.353 | 0.000 |
| SlushMedium | A1r | 116.425 | 106.039 | 114.672 | 0.000 |
| SlushMedium | A2r | 112.795 | 103.933 | 111.076 | 0.000 |
| SlushMedium | Br | 115.129 | 104.910 | 113.357 | 0.000 |
| SlushMedium | Cfinal | 110.320 | 102.036 | 108.590 | 0.000 |
| GGpuChoiceReuse | step3 | 1.178 | 0.004 | 0.005 | 0.000 |
| GGpuChoiceReuse | A1r | 1.178 | 0.004 | 0.005 | 0.000 |
| GGpuChoiceReuse | A2r | 1.176 | 0.004 | 0.005 | 0.000 |
| GGpuChoiceReuse | Br | 1.171 | 0.004 | 0.005 | 0.000 |
| GGpuChoiceReuse | Cfinal | 1.172 | 0.004 | 0.005 | 0.000 |

原生扩展时间包含融合内核，两个字段有重叠。各列单独取中位数。MCPaxos 的 step3 由 Java 检查两个不变量，最终版在 GPU 执行这两个不变量。SlushMedium 的旧版已经具备 GPU 不变量路径。SlushMedium 未命中 C 的分区计划，因此表内 B → C 的用时变化不能归为候选级并行收益。


## 变更定位

- 性质编译与常量、构造结果复用。[不变量编译](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIRCompiler.java:124) · [常量及封闭构造分析](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIR.java:328) · [按顺序编译性质](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaSuccessorCompiler.java:134) · [复用编码布局](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:324) · [解释器复用点](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTlaEvalBody.cuh:836)
- 设备不变量执行、完整根匹配及反例见证。[性质求值](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6356) · [Warp 内检查复用](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6413) · [反例回传](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10348)
- 记录兼容性检查与枚举任务。[按字段数认证](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedFingerprintPresort.cuh:147) · [编译期枚举标记](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaSuccessorIR.java:136) · [内核工作分配](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6780)
- 专用测试与分层核对。[负号回归](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/test/tlc2/tool/gpu/GpuCheckedExpressionAnalysisTest.java:32) · [分层及库哈希复核](/home/ubuntu/tlc-study.4mewt5Lk/continuation/layer-and-artifact-audit.json) · [verify-final.log](/home/ubuntu/tlc-study.4mewt5Lk/verify-final.log) · [junit.log](/home/ubuntu/tlc-study.4mewt5Lk/junit.log)
