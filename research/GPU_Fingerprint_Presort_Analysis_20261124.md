# GPU 语义指纹下标预排序分析

2026-11-24，依据 11 月 20 日最终 CUDA 夹具及 MCno 配对数据整理。

`presort` 通过已测的指纹差分和 MCno 前七层状态对照。在同一个限定 O3 构建的六组共享 P100 配对中，预排序均增加了前七层 BFS 墙钟。FP64 + digest 的配对中位增幅为 10.02%，normalized64 为 7.95%。固定 32 项显式函数在 normalized64 下的独立夹具耗时下降约 11%。当前 MCno 前缀的数据支持保留 `cursor` 作为默认模式。 [模型配对](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/paired-results.json) · [固定夹具原始样本](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/directional-fixture/device-timing-run/run.log)

## 排序机制与资源

`FingerprintOrder::prepare` 在原值堆外建立物理下标。记录按 TLC token 堆排序，每字段为排序查询一次 token。显式域函数按带对称置换信息的语义键排序，并用同一物理下标读取键和值。可确认具有共同全序的集合键按语义值排序，再做相邻去重。相等时按物理下标排序，保留最早出现的代表项。区间集合、区间域函数和元组按位置读取。FP64 + digest 保持一次遍历更新两个累加器，normalized64 保持既有字流顺序。 [下标准备](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedFingerprintPresort.cuh:145) · [指纹编码](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedFingerprintPresort.cuh:238)

记录与通过全序检查的键在单容器内需要 `O(n log n)` 次排序比较，初始化、相邻检查和有序读取各为线性。全序检查和语义比较的实际成本随键结构变化。对无法确认共同全序的键，`prepareDirectional` 按游标原有的比较方向生成下标，最坏为 `O(n²)` 次比较。扩展夹具中的 720 个有序三元组合，曾在只做相邻双向验证的版本出现 17 个接受或拒绝差异，加入该兼容路径后全部一致。 [全序检查](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedFingerprintPresort.cuh:25) · [方向兼容路径](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedFingerprintPresort.cuh:109) · [原始反例](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/compare-domain-audit-run/run.log)

每个线程槽位拥有 W 个 32 位字，专用显存为 `max(nativeBatchStates, sourceCapacity) × W × 4` 字节。父子递归共享同一槽位的不同区段。活跃集合与显式函数各占 n 字，记录占 2n 字，返回后由下一次遍历复用。实验的 32,768 槽、256 字每槽对应 32 MiB，游标为零。容量不足有显式错误，GPU 值堆与 visited 匹配规则沿用既有路径。 [容量和预检](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:7973) · [工作区生命周期](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:4804)

| 最终 32 项 CUDA 计数 | Cursor | Presort |
|---|---:|---:|
| 记录字段的排序 token 查询 | 1,024 | 32 |
| 记录缓存 token 比较 | 未单列 | 244 |
| 显式域函数的 `semanticCompare` 调用 | 1,488 | 248 |
| 每个容器的选取或输出 | 1,024 次选取槽位访问 | 32 个初始化下标及 32 个输出下标 |

最后一行是各算法独有的计数。预排序仍有形状检查、排序比较及其访存。O3 夹具的 FP64 + digest 遍历栈帧为 984 → 1,440 B，normalized64 为 920 → 1,440 B。比较次数下降与排序访存和线程局部资源开销同时存在。夹具的计时内核使用 255 寄存器。 [计数日志](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/directional-fixture/device-count-run/run.log) · [编译资源](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/directional-fixture/build-fixture-timing/run.log)

## 正确性与会话验证

通过 679 组主机差分和主机 ASan/UBSan，P100 计数及计时夹具各通过 672 组差分，CUDA 夹具 memcheck 报告零错误。覆盖集合代表项、函数键值配对、记录 token、独立 FP 和 digest、normalized64 键、适用置换及嵌套空间边界。Java 配置测试通过 9 项。 [主机验证](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/directional-fixture/host-asan-run/run.log) · [CUDA memcheck](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/directional-fixture/device-memcheck-run/run.log) · [Java 测试](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/junit-run/run.log)

四种身份与遍历组合的 MCno 第 0 至 7 层完整 accepted 状态与 CPU oracle 逐字节一致。逐层生成与新增计数一致，七次展开共生成 2,886 个后继，累计 1,399 个不同状态。配置中的两个不变量及死锁检查通过。两种身份下，已选模式的根值遍历命中从深度 0 的 5 次增到深度 7 的 14,435 次，另一模式全程为零。每槽 1 字的预排序会话对两种身份都明确报告工作区耗尽。 [游标轨迹](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-cursor-oracle/run.log) · [预排序轨迹](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-presort-oracle/run.log) · [超限日志](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-presort-overflow/run.log) · [CPU 逐层计数](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/cpu-counts/run.log)

独立身份内核对 118 个 MCno CPU 前缀状态逐值比较。FP64 和 digest 输出在两种遍历间一致，FP64 也通过 CPU 对照。normalized64 键在两种遍历间一致。模型完整值对照覆盖接受后的状态，性质验收限于已探索前缀。 [独立身份探针](/root/tlaplus-gpu/tools/gpu_profile/GpuCursorIdentityProbe.java:41) · [FP64 + digest 日志](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/fp64-digest-identity-0-presort/run.log) · [normalized64 日志](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-identity-0-presort/run.log)

## 同构建性能对照

在 P100 GPU 1 上，每种身份用同一隔离 JAR 和同一限定入口 `sm_60` O3 库运行。固定四个批次与分段容量为 `32768 / 32768 / 1048576 / 32768`，双方 CUDA 栈均为 80 KiB。模型双方先各跑一次预热进程，再按 AB、BA、AB 配对。独立身份内核在每个进程内舍弃首次调用。设备同时有另一个计算进程驻留。 [模型命令](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-model-0-presort/command.json) · [设备占用](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-model-0-cursor/gpu-compute-apps.json) · [构建产物清单](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/experiment-artifacts.json)

表中左右两侧为各自三次中位数。末列逐对求差，再取三对相对变化的中位数。两种统计口径在高波动的独立指纹样本中可能方向不同。CUDA event 覆盖融合展开内核区间。BFS 墙钟合计七次层展开。进程墙钟还包含 JVM 启动、解析、初始化和清理。 [计时窗口](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10358) · [所有样本](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/paired-results.json)

| 身份 | 指标 | Cursor | Presort | 逐对差值（Presort − Cursor） | 配对耗时变化中位数 |
|---|---|---:|---:|---|---:|
| FP64 + digest | 独立指纹内核 | 13.712 ms | 28.006 ms | +3.735 / +14.293 / +11.561 ms | +70.03% |
| FP64 + digest | 融合设备时间 | 3.768 s | 4.136 s | +365.136 / +380.172 / +328.734 ms | +9.69% |
| FP64 + digest | 前七层 BFS | 3.938 s | 4.310 s | +363.656 / +410.651 / +392.412 ms | +10.02% |
| FP64 + digest | JVM 进程 | 6.048 s | 6.379 s | +434.452 / −53.367 / +507.924 ms | +7.18% |
| normalized64 | 独立指纹内核 | 22.529 ms | 18.291 ms | −7.697 / +7.785 / +4.279 ms | +30.54% |
| normalized64 | 融合设备时间 | 4.068 s | 4.398 s | +357.424 / +376.533 / +319.973 ms | +8.76% |
| normalized64 | 前七层 BFS | 4.227 s | 4.533 s | +338.265 / +364.007 / +305.859 ms | +7.95% |
| normalized64 | JVM 进程 | 5.742 s | 5.979 s | +506.487 / +318.535 / +236.649 ms | +5.71% |

两种身份下的所有配对，预排序设备显存采样峰值均增加 32 MiB，与排序区预算一致。模型峰值分别为 13,032.875 → 13,064.875 MiB（FP64 + digest）和 13,016.875 → 13,048.875 MiB（normalized64）。该数据按设备采样，包含驻留进程。限定构建的初态、身份验证和融合内核均使用 255 寄存器，静态栈帧分别为 3,632、4,160 和 63,360 B。 [显存采样](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/normalized64-model-0-presort/gpu-memory.json) · [限定构建 PTXAS](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/build-native-mcno-entries-retry/run.log)

8、16、32 项的记录和函数共测了 12 个身份与容器组合，只有 32 项显式函数的 normalized64 夹具显示加速，完整指纹设备区间由 21.786 降至 19.386 ms。MCno 的 normalized64 独立身份内核则出现一对加速、两对变慢，配对波动较大。共享卡条件和浅层输入限定了这些观测的适用范围。深层 BFS 与独占 GPU 性能仍待测量。 [全部夹具样本](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/directional-fixture/device-timing-run/run.log) · [完整配对](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/paired-results.json)

## 配置与验证范围

`-Dtlc.gpu.checked.fingerprint.traversal=presort` 选择预排序，`-Dtlc.gpu.checked.fingerprint.presort.words=256` 设置每槽字数，`-Dtlc.gpu.checked.fingerprint.trace=true` 可记录命中。适用 checked-auto GPU 语义后端的 `gpu-segmented` 路径，配合 `fp64-digest` 或 `normalized64`。身份与遍历独立选择。完整 VIEW、SYMMETRY 模型的 presort 端到端计时及整库 CUDA Sanitizer 未验证。该轮全入口构建未取得可用库，模型数据使用包含 MCno 所需入口的限定构建。 [配置与调用点](/root/tlaplus-gpu/research/GPU_Fingerprint_Presort_20261120.md) · [构建与链接原始记录](/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk/relink-mcno-link/run.log) · [游标续扫分析](/root/tlaplus-gpu/research/GPU_Fingerprint_Cursor_Analysis_20261124.md)
