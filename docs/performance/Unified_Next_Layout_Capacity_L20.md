# Unified Next 线程排列与容量选段

随仓库归档的[原始计时](../experiments/optimization/next-capacity/timings.tsv)、[构建哈希](../experiments/optimization/next-capacity/build.sha256)和[验证日志](../experiments/optimization/next-capacity/final-checks.log)可从[实验索引](../experiments/README.md)查阅。

主实验使用 L20、一个 TLC worker 和 compute_60 → sm_89。MCPaxos 使用根目录模型。正式时间取独立进程的 TLC Finished in，逐层结果与 33 层冻结参照比较。

| 配置 | 基线三次（秒） | 最终候选三次（秒） | 每对节省（秒） | 中位数之差 |
|---|---|---|---|---:|
| 完整安全检查 | 659 / 666 / 661 | 619 / 615 / 620 | 40 / 51 / 41 | +42 秒（+6.35%） |
| 三项全关 | 55 / 55 / 56 | 41 / 41 / 41 | 14 / 14 / 15 | +14 秒（+25.45%） |

交错顺序为 AB、BA、AB。每次完整正例的最终结果均为 70,696,917 generated、8,220,065 distinct、队列 0。

| 策略 | 全关中位数及范围 s | 全开中位数及范围 s | 全关/全开最高工作堆 MiB | 全关/全开设备占用采样高值 MiB | 选择 |
|---|---|---|---|---|---|
| 32768 + 原排列 | 55（55–56） | 661（659–666） | 338.4 / 323.9 | 23284 / 24438 | 保留基线 |
| 32768 + 强制源相邻 | 49（单次） | 1058（单次） | 327.4 / 360.4 | 23284 / 24438 | 符合分支条件且无融合不变量时显式启用 |
| 容量选段 + 原排列 | 48（单次） | 618（单次） | 832.0 / 827.3 | 23352 / 24506 | 依资源条件显式启用 |
| 容量选段 + 自动排列 | 41（41–41） | 619（615–620） | 841.3 / 828.9 | 23352 / 24506 | 依动作结构、检查配置及容量显式启用 |

首轮全检查只按分支结构选择时，基线 667 秒，重排加选段 1,020 秒。最终 auto 增加了 GPU 融合不变量条件。全开时它选择原排列与自适应段长。全关只将额外源数切分改为 0（无自适应、原排列）的完整时间为 46 秒。

| 全程 profiling | 融合生成 s | 输入段 | launches | 累计输出段 | 压缩重试 | 工作堆 MiB |
|---|---:|---:|---:|---:|---:|---:|
| none / base | 43.846 | 996 | 1206 | 915 | 0 | 322.2 |
| none / both | 30.626 | 359 | 758 | 337 | 0 | 840.0 |
| all / base | 643.228 | 1001 | 4602 | 921 | 0 | 321.7 |
| all / both | 604.868 | 415 | 4268 | 389 | 0 | 827.3 |

## 跨模型检查

| 模型与范围 | 基线进程墙钟 s | 候选进程墙钟 s | 末层 generated / distinct / frontier | 实际布局 |
|---|---|---|---|---|
| SlushLarge，12 层 | 1.794 / 1.785 | 1.785 / 1.794 | 497456 / 104288 / 47408 | branches=79 split=0 taskTable=0 adjacentSources=0 |
| MultiPaxos-SMR，12 层 | 5.330 / 5.326 | 5.328 / 5.328 | 263454 / 115573 / 67614 | branches=46 split=0 taskTable=0 adjacentSources=0 |

代表模型逐层对照当前 unified 基线，墙钟包含 JVM 启动。两次有界样本仅用于识别回退信号。

实验使用根目录 MCPaxos.tla 和 MCPaxos.cfg。基线是当时工作区的源码快照，Git HEAD 为 40e477c4cd4d4746bc7f7981aa14cfa308d32f64，包含之前尚未提交的不变量、访问表和输入优化。baseline 与 candidate 均隔离编译 629 个 Java 源文件，使用原分发包的依赖和资源，GPU 库以 CUDA 12.8 的 compute_60 → sm_89 编译。prefix.jar 仅用于有界测量，额外加载既有诊断版 TLC 层数限制。正式 33 层从各自重建的 tla2tools.jar 启动。一个 JVM worker，物理 L20，同一访问表容量、输出池、工作堆、JVM 参数。

## 线程排列

tlc.gpu.checked.next.layout 可设为 baseline、sources、auto，默认为 baseline。在 gpu-segmented、unified、无 VIEW、无 SYMMETRY 且不收集活性边时生效。显式任务表已按任务分组，再按源状态排列，两侧沿用同一映射。备用枚举中，sources 使用 source = task % count，partition = task / count；baseline 使用 source = task / partitions，partition = task % partitions。两种分解都对区间 [0,count*partitions) 形成一一映射，最后一个不完整 block 的越界线程在除法前退出。每个分区继续处理 firstOption + n*stride 的选项，分区集合互斥且并集覆盖整个域。分区数为 1 时原调度自然覆盖所有源。最终 auto 还要求 GPU 融合不变量列表为空。存在融合不变量时使用原排列；其他条件为任务表装不下、确有可分区分支且大多数分支不分区。sources 允许显式强制备用分区排列。递归求值、候选安全检查、visited 和逐层提交均复用既有入口。

## 容量选择

tlc.gpu.checked.generation.adaptive=true 开启按容量选段，默认关闭。tlc.gpu.generic.gpu.segment.generation.max.states 的正数是用户硬上限，0 允许规划器使用既有 descriptor 和容量上限。规划器只进一步拆分原 descriptor。源根切片引用同一份完整输入 heap，拆根不会缩小这份 heap。每个 Java 输入批次取其中 descriptor 最大的输入 heap 长度，得到该批次的保守段长。此处的段和一次 kernel launch 不同。

launch 前可读取的是已分配的 source 负载容量、accepted 槽数、工作堆总词数、此次固定前缀和输入 heap 大小。使用成功处理过、状态数至少 128 的 descriptor，记录生成阶段每源新增词数和每源 accepted 的向上取整最高平均值。状态数阈值对应一个 CUDA block。初始化时清零，未知时最多使用 1,024 个源；段长始终限制到至少 1。对工作堆可用词数及 accepted 槽数各留一半余量，再除以各自的历史平均值。不同输入和检查配置的未来扇出可能超过历史平均，估计值不能证明下一段必定容纳。输出压缩缓冲、输入字节、边容量和 GPU launch 原有限制仍然生效。容量失败走已有 FAILED 流程，已经写入 visited 的生成不会重试。容量紧张、成本变化较大或有专门小段要求的模型可加正数显式上限。

## 验收口径

checks.sh 从生产候选得到逐层 accepted 状态内容，与独立 CPU oracle 对比。另从该候选源码生成记录 branch ID 的诊断库，用独立编译每个 TLC action 得到的分支区间映射为 action 序号。按源、action、具体目标和重复数逐个消费 CPU 预期记录，并验证新旧分类及运行内 ID 双射。正式计时的二进制不包含候选 trace。MCPaxos 前六层记录 5,896 个后继、1,773 个新增状态。65 初态、5 选项、输入分块上限 31 的小模型覆盖 2 分支显式任务表（5 tasks）和 36 分支备用四分区，两者的 CPU 对照分别覆盖 414、448 个后继、71 个 stable ID。仅自环及目标已访问、确实无后继、不变量违反、accepted 容量、commit 前后注入和递归 Next 均有独立验证日志。定向 memcheck 检查实际候选，正式全程核对全部 33 层 generated、distinct、frontier 和最终队列。

每次运行目录保存命令、环境、实际加载库、输入与产物哈希、TLC 日志和退出码。正式计时使用 TLC Finished in，外部墙钟作为补充；峰值显存为 nvidia-smi 采样值，工作堆以 8 字节 word 计。事件观测独立进行，NORMALIZED_FUSED_EVENT 覆盖一个输入段内的融合生成区间，含多个 launch 和观测开销。CHECKED_NEXT_SEGMENT 行数用于统计实际设备输入段。

两份最终候选配置各自通过 MCPaxos 前六层精确 CPU oracle。工作区在长实验期间有来自其他任务的 Java 默认配置改动，另行隔离重建、比对有界 oracle 并对两个布局入口运行 memcheck。正式配对使用冻结候选产物。

死锁开关固定的前 12 层，基线仅 Inv 的融合时间约 4.887 秒，仅 TypeOK 约 1.321 秒，同时启用约 4.819 秒。下一项应在宽 frontier 中测 Inv 子表达式调用、短路与复用次数及耗时，继续覆盖已访问目标。各测量含共享求值开销。

## 复现与原始证据

```bash
cd /home/ubuntu/unified-next-capacity.fUtS038S
bash rebuild.sh
bash replay.sh all base
bash replay.sh all both
bash replay.sh none base
bash replay.sh none both
```

每次运行的 command.json、library.log、run.log、result.json 包含实际参数、加载路径、原始耗时与逐层结果。[最小源码差异](/home/ubuntu/unified-next-capacity.fUtS038S/implementation.patch) · [原始计时](/home/ubuntu/unified-next-capacity.fUtS038S/timings.tsv) · [配对及逐层核对](/home/ubuntu/unified-next-capacity.fUtS038S/status.json) · [最终候选 oracle](/home/ubuntu/unified-next-capacity.fUtS038S/final-checks.log) · [工作区集成验证](/home/ubuntu/unified-next-capacity.fUtS038S/integration-check.log)

附注。首轮强制重排的独立全检查 profiler 在策略改选后终止，归档退出码 143；其部分数据不参与决策。用户中断期间的一次最终候选第二对进程停在中途，重开 JVM 从初态完成该样本，原始部分日志在 interrupted/。历史 37 秒组合使用另一冻结源码和无额外源数切分；本轮采用当前基线、带容量估计，单独使用同期基线计算收益。

完整运行的两项开关分别是 -Dtlc.gpu.checked.next.layout=baseline|auto|sources 和 -Dtlc.gpu.checked.generation.adaptive=true|false。原配置下启用 auto 和 adaptive 并将 tlc.gpu.generic.gpu.segment.generation.max.states 设为 0 复现最终组合。还可以给该属性设置正数，以便在模型值大小变化较大时限定段长。

Paxos.tla 中 Inv 的第一个合取项是 TypeOK，之后还有对 Acceptor 与 msgs 的遍历。优先从这些子表达式取样，同时记录已有不变量复用的命中和未命中。源码结构本身不能定量说明重算耗时。
