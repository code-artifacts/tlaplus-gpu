# GPU 语义指纹游标续验

2026-11-19。完整 O3 候选库完成构建。MCno 前 7 层的逐层计数、完整状态值和性质检查均通过，完整候选库的四项 Sanitizer 检查也通过。FP64+digest 独立指纹内核的中位耗时下降 6.86%，前 7 层探索耗时下降 3.30%，整个 JVM 进程的墙钟耗时上升 3.58%。[首轮实现与组件验证](/root/tlaplus-gpu/research/GPU_Fingerprint_Cursor_20261119.md)

## 构建与输入

基线与候选均使用 CUDA 12.4、`-O3 -lineinfo`、`sm_60` 和 JDK 12 JNI 标头。续建用时 1523 秒，返回 0。候选源码和当前工作树的 `GPUCheckedTla.cu` SHA256 均为 `f87693195e6642cdf9fea4bd0d0abdcb75bc374a2630c72cf236ddac8e9f103f`。JAR 与模型配置在两组间相同。[候选构建命令](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/full-build-resumed/command.json) · [构建结果](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/full-build-resumed/result.json)

| 产物 | SHA256 |
|---|---|
| 基线 SO | `0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085` |
| 候选 SO | `162d22f25c82a42c28b1bb77df60e7aac96a8c25b2cb92ed2c9636a5f273ebce` |
| 共用 JAR | `231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e` |

使用 GPU 1 的 Tesla P100-PCIE-16GB，`MultiPaxos_MCno.cfg`，checked-auto unified、gpu-segmented、FP64 多项式编号 80，以及 96 KiB GPU 栈。四个批处理和分段参数分别为 `32768 / 32768 / 1048576 / 32768`。临时堆使用同一默认配置。模型计时使用 FP64+digest，GPU 两组先各预热一次，再按 AB、BA、AB 执行三对。 [模型运行命令](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/baseline-A/command.json)

## 正确性与检查覆盖

CPU 和 FP64+digest、normalized64 两种模式的 GPU 基线与候选，在深度 0 到 7 的完整 accepted 值文件均逐字节一致。两种模式的逐层生成、接受及累计不同状态计数也一致。两个不变量及死锁检查通过这段前缀。[逐层对照和散列](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/cursor-results-final.json)

| 深度 | 本层生成 | 本层接受 | 累计不同状态 |
|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 |
| 1 | 6 | 6 | 7 |
| 2 | 24 | 18 | 25 |
| 3 | 60 | 42 | 67 |
| 4 | 150 | 78 | 145 |
| 5 | 312 | 150 | 295 |
| 6 | 684 | 324 | 619 |
| 7 | 1650 | 780 | 1399 |

前 7 次后继扩展共生成 2886 个候选，另有 1 个初始状态。独立 FP64+digest 验证 JNI 使用 CPU 前 8 层选出的 118 个完整状态。三对运行的输入、CPU FP64、GPU FP64 和 digest 文件逐字节一致，每个 GPU FP64 也与 CPU 核对通过。normalized64 的逐键对照已由组件夹具覆盖，完整库的 normalized64 验收覆盖逐层计数与状态值。[指纹对照结果](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/identity/candidate-A/run.log)

Compute Sanitizer 的 memcheck、initcheck、racecheck、synccheck 均用完整 O3 候选库完成 MCno 的 FP64+digest 前 4 层，报告 0 错误，racecheck 报告 0 hazard。组件夹具包含 FP64+digest、normalized64 和独立单 FP 的差分用例，其四项检查也通过。[memcheck](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-sanitizer-memcheck/run.log) · [initcheck](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-sanitizer-initcheck/run.log) · [racecheck](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-sanitizer-racecheck/run.log) · [synccheck](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-sanitizer-synccheck/run.log)

## 设备耗时与模型墙钟

下表使用各组三次中位数。独立指纹设备时长取 `nvprof` 对身份验证内核的记录，每个进程舍弃一次预热后取三次中位数。JNI 墙钟包含该调用的分配和传输。探索墙钟为 7 次 `WORKLOAD_LAYER` 相加，融合事件覆盖后继生成内核范围，整个 JVM 墙钟包含模型解析、初始化、探索和清理。[原始样本和中位数](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/cursor-results-final.json)

| 指标 | 基线 | 候选 | 耗时变化 |
|---|---:|---:|---:|
| 118 个状态的指纹设备内核 | 13.958 ms | 13.000 ms | −6.86% |
| 独立指纹 JNI 墙钟 | 14.374 ms | 13.251 ms | −7.81% |
| 融合设备事件合计 | 2.645 s | 2.535 s | −4.15% |
| 前 7 层探索墙钟 | 2.752 s | 2.662 s | −3.30% |
| 整个 JVM 进程墙钟 | 4.225 s | 4.376 s | +3.58% |

三对样本均缩短了探索墙钟，整个 JVM 进程墙钟在每对中均上升。基线进程范围为 4.186–4.276 s，候选为 4.275–4.380 s。单独的 32 项容器夹具实测约 11.2–12.9 倍指纹设备加速，槽位访问为 16896→1024，显式域函数的 `semanticCompare` 调用为 26784→1488，记录字段 token 查询为 16896→1024。槽位访问的理论阶数由 O(n³) 降到 O(n²)。[夹具计数](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/revised-fixture/fixture-count-run/run.log) · [夹具设备时间](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/revised-fixture/fixture-timing-run/run.log)

## 栈与显存

完整 O3 的融合内核和身份验证内核两边均为 255 registers/thread。以下字节数来自 PTXAS 的静态函数资源报告，动态递归总栈取决于输入。六次常规计时的 NVML 采样设备峰值均为 11876.875 MiB，采样间隔 100 ms。[基线 PTXAS](/data/tmp/nano-medium-next-20261116/candidate128/native-build.log) · [候选 PTXAS](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/full-build-resumed/run.log)

| 函数或内核 | 栈帧 B 基线→候选 | Spill store B 基线→候选 | Spill load B 基线→候选 |
|---|---:|---:|---:|
| `semanticValueFingerprintPair` | 1456→984 | 556→452 | 588→452 |
| `normalizedValue64` | 1392→920 | 556→452 | 576→452 |
| `gpuSemanticValidationIdentityKernel<false>` | 2688→2976 | 12→24 | 12→12 |
| `genericResidentStepKernel<false, false>` | 62960→63264 | 452→416 | 372→392 |

130 层人工嵌套夹具在 96 KiB 栈设置下，两版、两种指纹模式都发生设备非法访问。对 FP64+digest 的 CUDA-GDB 诊断在两版中均捕获 `CUDA_EXCEPTION_5`，故障位于递归 `semanticValueFingerprintPair` 的 `STL [R1+offset]` 局部栈写入，回溯显示多层递归。将隔离夹具的栈调到 128 KiB 后，候选的两种模式均到达深度保护并拒绝输入，基线在该栈设置下仍失败。更大的两种栈设置在该 P100 上分配失败。MCno 对照全程使用 96 KiB。[基线栈诊断](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/deep-diagnostic/cuda-gdb-instructions-baseline/run.log) · [候选栈诊断](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/deep-diagnostic/cuda-gdb-instructions-candidate/run.log) · [128 KiB 候选 FP64+digest](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/deep-diagnostic/candidate-131072-mode0/run.log) · [128 KiB 候选 normalized64](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/deep-diagnostic/candidate-131072-mode3/run.log)

第 8 层使用相同配置时，基线和候选均返回 `GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW` (`status=5`)。本轮模型验证覆盖前 7 层完整探索和前 4 层的完整库 Sanitizer，130 层输入的 96 KiB 栈限制仍存在。候选库保存在隔离目录。 [基线第 8 层](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/baseline-values/run.log) · [候选第 8 层](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/model/candidate-depth8/run.log) · [候选库](/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl/candidate/libtlc_gpu_checked_semantic.so)
