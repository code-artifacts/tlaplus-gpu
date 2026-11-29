# GPU 语义指纹下标预排序

## 配置与调用范围

原始证据位于 `/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk`。工作区基点为 `clean-master` 的 `db20d2720bd9376c3024454b01f7d8b3749b713d`。隔离 JAR 基于上一轮当前源码构建的 JAR，只替换本轮改动的 Java 类。JAR 和 SO 要配套使用。

```text
-Dtlc.gpu.generic.execution.profile=checked-auto
-Dtlc.gpu.checked.semantic.backend=unified
-Dtlc.gpu.generic.frontier=gpu-segmented
-Dtlc.gpu.checked.identity=fp64-digest
-Dtlc.gpu.checked.fingerprint.traversal=presort
-Dtlc.gpu.checked.fingerprint.presort.words=256
-Dtlc.gpu.checked.fingerprint.trace=true
```

`identity` 可独立设为 `normalized64`。`traversal` 缺省为 `cursor`。`presort` 支持 GPU 语义后端的 `gpu-segmented`，保留 FP64 + digest 的既有 SYMMETRY 和 VIEW 范围，沿用 normalized64 的无 SYMMETRY、无 VIEW 要求。host 和 legacy64 拒绝预排序。trace 输出初始化工作区及各层累计根遍历调用数，计数单位为值根，单个状态可有多次调用，独立 FP 和 digest 各计一次。配对计时关闭 trace。

| 入口 | FP64 + digest | normalized64 |
|---|---|---|
| 初始状态 `genericGpuAppendInitialKernel`，后继 `genericCheckedStageExplicitEdge` | `checkedStateFingerprint{,32}` → `semanticCanonicalFingerprint` → `fingerprintPair` | `checkedStateFingerprint{,32}` → `normalizedState64` → `fingerprintNormalized` |
| 源状态，stuttering，边标签 | 经过相同的 `checkedStateFingerprint{,32}` | 经过相同的 `checkedStateFingerprint{,32}` |
| VIEW | `semanticViewFingerprint` 选择字段或求值，再调用 `fingerprintPair` | 配置拒绝 |
| 单独 canonical FP，snapshot cache 的 FP 和 digest | `fingerprintSingle` | 独立辅助入口沿用原 FP 或 digest 编码 |
| Identity 验证 JNI 的窄根与宽根路径 | 相同 pair 分派。独立 FP 验证 JNI 走 `fingerprintSingle` | 相同 normalized 分派 |

关键代码位于 `GPUCheckedTla.cu:2366–2404, 5429–5463, 5568–5659, 5689–5795, 6198–6211, 6323–6359, 6416–6515`。Java 会话选择位于 `GpuCheckedExecutionPlan.configuredTraversal`，`GpuTlaCheckedFrontier.init` 装载配置，`GpuCheckedAutoFrontier` 传播初始化失败。`GPUCheckedKernel` 声明遍历 JNI。验证代码位于 `GpuCheckedExecutionPlanTest.java`、`tools/gpu_profile/FingerprintPresortFixture.cu`、`fingerprint_presort_experiment.py` 与 `GpuCursorIdentityProbe.java`。`fingerprint_cursor_experiment.py` 的显存采样器支持按设备 UUID 采样。

## 排序与工作区

`GPUCheckedFingerprintPresort.cuh` 的 `FingerprintOrder::prepare` 使用原地堆排序，按语义键排序物理下标，语义相等时用物理下标打破排序平局。枚举集合相邻去重，保留最早物理代表项，取唯一元素数编码集合长度。显式函数从同一物理下标获取带置换的键与值。记录缓存每字段一个 TLC token。区间集合、元组和区间域函数按位置读取。pair 在同次遍历中更新 FP64 和 digest。

记录和可确认具有共同全序的键执行 `O(n log n)` 次堆排序比较和 `O(n)` 次顶层初始化、去重及有序读取。全序检查可以递归检查键形状，其成本随键大小变化。对于比较方向可能影响结果的键，`FingerprintOrder::prepareDirectional` 按原比较顺序生成物理下标，最坏需要 `O(n²)` 次选择和去重比较。两类输入均从预先产生的下标读取原值堆。比较器内部仍可能递归。

扩展主机夹具枚举了 720 种不同键的三元组合。只做相邻双向验证的中间版本出现 17 个接受或拒绝差异，既有漏报也有新增拒绝。采用方向兼容处理后，720 个组合的接受与拒绝全部一致。固定回归涵盖两个比较方向产生不同结果的输入。原始反例在 `compare-domain-audit-run/run.log`。

每线程槽位预算 `W` 以 32 位字计。活跃祖先的空间需求为集合和显式函数各 `n`，记录 `2n`，其他容器为零。堆排序辅助变量为常量空间。子层取得父层未用的后缀，返回后由兄弟复用。GPU 侧只读值堆，索引与 token 存于专用 device buffer。预分配容量为 `max(nativeBatchStates, sourceCapacity) × W × 4` 字节。固定实验的 32,768 个槽位和 256 字/槽位对应 32 MiB，cursor 分配为零。

`GPUCheckedTla.cu:4782–4834, 7946–7989, 8088–8139, 8427–8453` 包含大小溢出和显存预检、初始化、清理与错误读取。容量不足、错误 lane、比较失败、重复键或字段、缺失 token 和不支持值均有显式失败。初始和后继沿原有的溢出或错误状态上报。visited 的身份匹配和层提交条件保持原样。

## 计数与资源

最终主机夹具通过 679 组，覆盖 FP64 + digest 的两个输出、独立 FP、独立 digest、normalized64、适用置换、物理代表项、嵌套和边界容量。空容器、单项、乱序、重复集合元素、重复域键和记录 token、缺失 token、比较错误也在夹具中。GPU 夹具的深度范围排除了历史上触发 CUDA 栈风险的 130 层人工输入。

最终主机夹具通过 ASan 和 UBSan。最终 O3 CUDA 计数夹具和普通计时夹具在 P100 上各通过 672 组差分。CUDA memcheck 报告 0 个错误。Java 配置测试通过 9 项。证据见 `directional-fixture/host-asan-run`、`directional-fixture/device-count-run`、`directional-fixture/device-timing-run`、`directional-fixture/device-memcheck-run` 和 `junit-run`。

从生产源文件抽取初始化、清理和设备计数函数进行独立生命周期测试。12 个活跃线程下，开启 trace 的 cursor 会话分配 0 字节，命中 12/0。presort 会话按 4 字/槽分配 192 字节，命中 0/12。两种模式切换后的计数重置、线程槽位隔离及清理检查均通过。证据见 `traversal-lifecycle-run`。

| 32 项指标 | Cursor | Presort |
|---|---:|---:|
| 记录的选取槽位访问 | 1,024 | 以 32 个初始化下标和 32 个发射下标代替 |
| 记录字段排序 token 查询 | 1,024 | 32 |
| 记录缓存 token 比较 | 不单列 | 244 |
| 显式函数的选取槽位访问 | 1,024 | 以 32 个初始化下标和 32 个发射下标代替 |
| 显式函数的 `semanticCompare` 调用 | 1,488 | 248 |

计数夹具也记录 0、1、2、4、6、8、12、16 项。presort 比较数包括堆排序及相邻校验。记录 token 计数针对排序字段名。字段名实际哈希仍需查询字符串内容。操作次数见 `directional-fixture/fixture-host-run/run.log`。

### 最终夹具设备耗时

共享 P100 上用 24 KiB 设备栈运行普通计时夹具。每个样本由 CUDA event 覆盖连续 8 次、每次 128 线程的内核调用。预热后取 3 个交错样本的中位数。排序列在单独内核只执行工作区初始化、堆排序和相邻校验。设备当时有其他计算进程，以下是固定夹具上的诊断数据。

| 夹具 | 身份 | Cursor ms | Presort ms | 仅排序 ms | 配对速度比 |
|---|---|---:|---:|---:|---:|
| 记录 8 项 | FP64 + digest | 1.681 | 2.941 | 0.791 | 0.571× |
| 记录 16 项 | FP64 + digest | 4.448 | 6.582 | 1.963 | 0.676× |
| 记录 32 项 | FP64 + digest | 13.686 | 14.726 | 4.752 | 0.929× |
| 记录 8 项 | normalized64 | 1.630 | 2.998 | 0.794 | 0.543× |
| 记录 16 项 | normalized64 | 4.417 | 6.706 | 1.963 | 0.659× |
| 记录 32 项 | normalized64 | 13.837 | 14.952 | 4.757 | 0.925× |
| 函数 8 项 | FP64 + digest | 1.823 | 3.112 | 0.982 | 0.586× |
| 函数 16 项 | FP64 + digest | 5.072 | 7.671 | 2.711 | 0.661× |
| 函数 32 项 | FP64 + digest | 16.131 | 18.016 | 6.748 | 0.895× |
| 函数 8 项 | normalized64 | 2.068 | 3.330 | 1.093 | 0.621× |
| 函数 16 项 | normalized64 | 6.354 | 8.257 | 3.058 | 0.770× |
| 函数 32 项 | normalized64 | 21.786 | 19.386 | 7.647 | 1.124× |

速度比取每对的 cursor/presort 中位数。32 项 normalized64 函数的完整指纹耗时下降约 11%。全部样本见 `directional-fixture/device-timing-run/run.log`。

### 编译资源

O3 `sm_60` 夹具的完整指纹和仅排序入口均使用 255 个寄存器。PTXAS 报告如下，栈帧是单次函数调用的占用。

| 遍历函数 | 栈帧 B | Spill store B | Spill load B |
|---|---:|---:|---:|
| FP64 + digest cursor | 984 | 452 | 452 |
| FP64 + digest presort | 1,440 | 580 | 624 |
| normalized64 cursor | 920 | 452 | 452 |
| normalized64 presort | 1,440 | 580 | 628 |
| 单 FP 或 digest cursor | 992 | 452 | 452 |
| 单 FP 或 digest presort | 1,448 | 588 | 640 |

完整指纹入口的静态栈帧为 1,160 B，仅排序入口为 2,024 B。递归调用的总栈取决于输入深度。`cuobjdump` 对两个入口均报告 `LOCAL:0`、`STACK:UNKNOWN`，spill 和栈帧仍会使用线程局部内存。共享 P100 上运行两种遍历的同一计时夹具，按 PID 查询到的显存峰值为 2,988 MiB，包含上下文及 24 KiB 线程栈的保留量。该峰值为进程整体采样。资源日志见 `directional-fixture/build-fixture-timing/run.log`。

首轮限定 O3 构建的 PTXAS 日志已输出 MCno 使用的无 VIEW、无递归 IR 调用入口资源。融合内核、初始状态内核及身份验证内核均为 255 寄存器，静态栈帧分别为 63,360、3,632 和 4,160 B。该轮的链接产物未生成。证据见 `build-native-mcno-entries/run.log`。

## 模型验收与复现

CPU MCno 深度 0–7 的完整状态 oracle 已保存。第 7 层之后累计 1,399 个不同状态，七次层展开生成 2,886 个后继。CPU 和 GPU oracle 检查配置中的性质，MCno 本配置没有时序性质。固定批次参数为 `batch.states=32768`、`frontier.segment.max.states=32768`、`gpu.segment.accepted.max.states=1048576`、`gpu.segment.output.max.states=32768`。

```bash
cd /root/tlaplus-gpu
presort_evidence=/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk
/root/anaconda3/bin/python -B tools/gpu_profile/fingerprint_presort_experiment.py native-build \
  "$presort_evidence" --build-budget 2400
/root/anaconda3/bin/python -B tools/gpu_profile/fingerprint_presort_experiment.py suite \
  "$presort_evidence" --device auto --wait-gpu 120
```

同一构建的 suite 首先比对完整状态、配置身份、工作区、遍历命中及超限错误，再对每种 identity 独立执行 3 组交错的 cursor/presort 计时。identity-only 内核通过 nvprof 读取，融合区域通过 compute stream 的 CUDA event 读取，BFS 层和进程通过墙钟读取。显存峰值由 NVML 每 100 ms 对目标设备采样。短时 `suite --device 1 --shared --check-only` 在共享卡上执行正确性验证，默认使用 80 KiB 设备栈。独占模型计时默认使用 96 KiB。
