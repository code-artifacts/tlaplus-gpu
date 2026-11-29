# GPU 语义指纹游标续扫分析

2026-11-24，依据 11 月 19 日的游标差分实验及 11 月 20 日的同构建对照整理。

将显式域函数和记录的指纹条目选取改为游标续扫后，32 项夹具的选取槽位访问由 16,896 降至 1,024。历史 FP64 + digest 对照中，MCno 前七层 BFS 墙钟中位数下降 3.30%，整个 JVM 进程墙钟中位数上升 3.58%。在后续同构建对照的两种身份模式下，游标的前七层 BFS 均比预排序快。 [游标原始配对](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/cursor-results-final.json) · [同构建配对](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/paired-results.json)

## 算法与调用范围

旧实现为每个序号重新选择前缀。对于有效的 n 项记录或显式域函数，第 k 次请求扫描 k 轮，每轮访问 n 个槽位，所以完整遍历为 `n²(n+1)/2` 次槽位访问。游标保存上一项，每轮从全部物理条目中选出严格大于上一项的最小条目，完整遍历为 `n²` 次槽位访问。这里的复杂度只计条目选取。嵌套键的语义比较还可能递归访问其子值。 [按排名读取](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1780) · [函数游标](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1888) · [记录游标](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1930)

显式域函数保留带置换信息的语义键引用，并用选中的物理下标读取对应值。记录按 TLC 字段 token 选择条目。枚举集合沿用既有基数计算和严格递增游标。元组和区间域函数按位置读取。每层只增加常量大小的游标，活跃指纹深度为 D 时，游标变量使用 `O(D)` 空间。JNI 会话在 `cursor` 下分配零字节排序工作区。 [枚举集合选择](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1706) · [集合基数](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1746) · [工作区容量](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:7981)

首个初始状态经 `genericResidentLoadInitialKernel`，批量初始状态经 `genericGpuAppendInitialKernel`，普通后继经 `genericCheckedStageExplicitEdge`。身份分派后，FP64 + digest 进入 `semanticCanonicalFingerprint` 和 `fingerprintPair`，normalized64 进入 `normalizedState64` 和 `fingerprintNormalized`。游标的实际遍历函数分别为 `semanticValueFingerprintPair` 和 `normalizedValue64`。独立 FP 或 digest 经 `fingerprintSingle` 进入 `semanticValueFingerprint`。语义比较器及表达式中的按排名读取接口继续保留。 [初态内核](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5756) · [后继入口](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6296) · [身份与遍历分派](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5588) · [单指纹遍历](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2170)

## 指纹与模型验收

历史对照用 CUDA 12.4 的完整 `-O3 -lineinfo`、`sm_60` 库，在同一 P100、相同 JAR、相同 MCno 配置和 96 KiB CUDA 栈预算下比较旧版与游标版。两种身份模式都通过第 0 至 7 层完整 accepted 状态值和逐层计数对照。七次后继展开共生成 2,886 个候选，累计不同状态 1,399 个，含 1 个初始状态。两个不变量和死锁检查通过该前缀。 [构建及验证记录](/root/tlaplus-gpu/research/GPU_Fingerprint_Cursor_Continuation_20261119.md) · [实验运行参数](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/baseline-A/command.json)

FP64 + digest 的独立指纹测试使用 118 个 CPU 前缀状态，逐值比对 FP64 和 digest，并校验 GPU FP64 与 CPU 结果。normalized64 的逐键证据来自组件夹具。完整游标库的 MCno FP64 + digest 前四层通过 memcheck、initcheck、racecheck 和 synccheck。 [独立指纹日志](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/identity/candidate-A/run.log) · [组件验证](/root/tlaplus-gpu/research/GPU_Fingerprint_Cursor_20261119.md) · [完整库 memcheck](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-sanitizer-memcheck/run.log)

## 性能与资源

固定 32 项记录的字段 token 查询从 16,896 降到 1,024 次，显式域函数的 `semanticCompare` 调用从 26,784 降到 1,488 次。四个对应合成夹具的完整指纹设备速度比为 11.21× 至 12.86×。 [操作计数](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/revised-fixture/fixture-count-run/run.log) · [设备原始样本](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/revised-fixture/fixture-timing-run/run.log)

历史 MCno 性能对照使用 FP64 + digest。双方预热后按 AB、BA、AB 执行三组配对。表中为各模式三次样本的中位数，耗时变化按两侧中位数计算。独立设备耗时只取验证内核，JNI 墙钟还包含主机调用及数据搬运。BFS 墙钟为七次 `WORKLOAD_LAYER` 之和。 [原始配对与统计](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/cursor-results-final.json)

| 指标 | 旧版按排名重扫 | 游标续扫 | 耗时变化 |
|---|---:|---:|---:|
| 118 状态的独立指纹内核 | 13.958 ms | 13.000 ms | −6.86% |
| 独立指纹 JNI 墙钟 | 14.374 ms | 13.251 ms | −7.81% |
| 融合内核 CUDA event 合计 | 2.645 s | 2.535 s | −4.15% |
| 前七层 BFS 墙钟 | 2.752 s | 2.662 s | −3.30% |
| JVM 进程墙钟 | 4.225 s | 4.376 s | +3.58% |

三组配对的 BFS 墙钟分别缩短 94.364、73.915、101.609 ms。历史完整构建的指纹函数栈帧在 FP64 + digest 下由 1,456 B 降至 984 B，在 normalized64 下由 1,392 B 降至 920 B。两版身份验证内核与融合内核均使用 255 寄存器。六次常规模型计时的设备显存采样峰值均为 11,876.875 MiB。 [配对数据](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/cursor-results-final.json) · [PTXAS 资源日志](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/full-build-resumed/run.log)

历史相同配置下，两版扩到第 8 层均报 `status=5`，对应 CUDA 值堆溢出。130 层人工嵌套测试在 96 KiB 栈下两版均发生设备非法访问。CUDA-GDB 在 FP64 + digest 路径定位到递归指纹函数的局部栈写入。游标组件在隔离的 128 KiB 栈测试中到达深度保护，并拒绝该输入。历史收益适用于已验证的七层前缀。 [第八层日志](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-depth8/run.log) · [栈诊断](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/deep-diagnostic/cuda-gdb-instructions-candidate/run.log) · [加大栈的诊断日志](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/deep-diagnostic/candidate-131072-mode0/run.log)

当前默认遍历为 `cursor`，也可显式传入 `-Dtlc.gpu.checked.fingerprint.traversal=cursor`。身份配置独立选择 `fp64-digest` 或 `normalized64`。同构建对照的运行条件、显存与配对耗时见预排序分析。 [Java 配置入口](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedExecutionPlan.java:83) · [下标预排序分析](/root/tlaplus-gpu/research/GPU_Fingerprint_Presort_Analysis_20261124.md)
