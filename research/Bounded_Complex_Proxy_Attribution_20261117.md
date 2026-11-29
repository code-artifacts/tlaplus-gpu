# 复杂值代理的 O3 硬件采样归因

日期：2026-11-17。本阶段新增报告；既有报告、日志及生产产物只读。

## 结论与适用范围

**实验确认：**本轮得到可重复的具体热点：复杂值代理中，Identity 的共享 FP64/digest 遍历触发大量嵌套集合比较、记录字段排序及 stable-string-ID → TLC token 查找。三次正式 PC 采样有 83.216%～83.237% 的样本带有明确的 Identity 内联调用来源；69.310%～69.412% 的样本落在 `semanticStringIndex` 二分查找本体。两者是重叠集合，不能相加，也不是耗时百分比。

**尚未确认：**原 MCno 第16～18层的 Identity / Next–IR / Visited wall-time 排名仍未完成。代理只有15个 source、109个后继，缺少原层的完整 frontier 和 visited 历史；每次 fused launch 只有1个 block。不能把本报告改写为“已证明历史深层83%的时间用于 Identity”，也不能据此排除深层 Visited 竞争。

**合理假设：**这些实际执行的 Identity 热点值得开展单一机制的隔离候选实验；目前没有已经实现并证明加速的候选版本。优化方案见 `/root/tlaplus-gpu/research/Measured_Hotspot_Optimization_Plan_20261117.md`。

## 证据与产物

**日志确认：**本轮证据根目录为 `/data/tmp/tlc-bounded-attribution-20261117.zjspzh7m`，下文记作 `E`。运行前保存 `E/before/{head,branch,diff,index,status}.txt`、`manifest.json` 及 `E/plan.json`。HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`，分支 `clean-master`。最终保护检查见 `E/final-protection.json`。

**实验确认：**691个源码文件与上一阶段冻结 O3 基线逐文件匹配。本轮复用已存在的 O3 JAR/SO，不重试失败的密集埋点完整构建，也不使用 PTXAS O0。SO 与 `/data/tmp/nano-medium-next-20261116/candidate128/native/libtlc_gpu_checked_semantic.so` 完全相同；该构建的 `native-command.json` 是 nvcc `-O3 -lineinfo -std=c++17 -Xptxas=-v -gencode=arch=compute_60,code=sm_60`，没有 PTXAS O0。机器码来源的 CU、EvalBody 与当前源码哈希一致。

| 产物 | SHA256 |
|---|---|
| `E/current.jar` | `231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e` |
| `E/native/libtlc_gpu_checked_semantic.so` | `0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085` |
| `E/libpc.so` | `30fdf765c5a5cae415a18bc415ea0ec95fdc10f901086a480b92670fe0807101` |
| `GPUCheckedTla.cu` | `92d279f8b3920d10e0f778e0a0a1fb6a10607970c933e9174ed8f8d52e1b19c7` |
| `GPUCheckedTlaEvalBody.cuh` | `8978f08c830f9efdd862a7431f5ae5cade36c062d1a42357c1b67626fbe41538` |

**日志确认：**所有8次进程的 `/proc/self/maps` 均打印 `E/native/libtlc_gpu_checked_semantic.so`。完整命令、环境、预算、退出码及日志散列保存在 `E/runs/<name>/{command,result}.json`。模型、配置和 gson 哈希见 `E/bounded-analysis-v2.json:model_files`；当前 MCno cfg SHA256 为 `5795ae1c7e3902c23fc7318d879fb206eb6d6c47f7834463298c2868485293fc`。

## 输入与正确性

**日志确认：**旧输入来自 `/data/tmp/tlc-bounded-oracle17-20261106.1GMd0x/level-17/diagnostic-results/layer-comparisons/depth-000017` 的五份 trace，每份取首、中、末行。旧运行采用带对称性的配置及不同批参数，不能直接冒充当前 MCno 的第17层。本轮只提取可达值，不沿用旧 identity、插入结果或 ID 作为当前 oracle。原trace没有全量 visited 页。

**源码确认：**新提取器 `/root/tlaplus-gpu/tools/gpu_profile/bounded_proxy_attribution.py` 的 `extract:54–106` 按 tag 区分 offset 与 scalar，重映射可达引用；record 的字段 ID 不当作 offset；保留 model registry。包含长度、arity、offset、cycle、depth、读取预算和输入 header 检查。每个紧凑输入的 SHA256、原文件/行号和读取量见 `E/inputs.json`。

**源码确认：**新 driver `/root/tlaplus-gpu/tools/gpu_profile/ComplexProxyAttribution.java`，类 `ComplexProxyAttribution`：`read:18–25` 做完整值 encode/decode 往返；`main:28–64` 核实当前 MCno、model registry、source/target 完整性及 invariants，并逐 action 检查旧 target 属于当前 CPU `Next(source)`；`main:65–95` 生成完整 CPU 后继、执行一次真实 checked-auto step，再逐个完整 accepted 值核对。完整值 oracle 来自 `/root/tlaplus-gpu/tools/GpuCurrentFrontierOracle.java` 的 `value/plain:27–62`，不是 FP/digest 相同判断。

**实验确认：**15份 source/target 输入全部通过，得到15个不同 source；当前 CPU 生成109个候选、109个不同 target，GPU generated 增量109、accepted109，完整 accepted 集合与 CPU 一致。8次运行均退出0，且以下四份完整值文件跨8次 SHA256 相同：

| 文件 | SHA256 |
|---|---|
| `sources.states` | `e39c2a1780bb7b3e2fb579053b92ea3ea6522881416c37f7d326131e0a7d4b0e` |
| `cpu-candidates.states` | `c4664136927005e4092a4bdb1b4d177fabf1229544352c1204e57e75b0ce4f27` |
| `expected.states`、`accepted-01.states` | `f6a43d68cf89ca5823a477b6538da76f3d60111cebbd6bc32682a197f329d511` |

**尚未确认：**没有证明这些 source 在当前 MCno 中从 Init 可达；它们是经当前值/性质/Next 验证的复杂值代理，被作为人工初始集合。没有重放原 BFS visited。数值 FP/digest 对照、stable-ID 映射对照、existing-hit/性质拒绝压力测试、Sanitizer 在本轮均为 `NOT_RUN`；旧阶段通过不能冒充本轮覆盖。没有新 CUDA 算法修改，本轮的正确性证据用于确认输入和实际接受结果，不能宣称穷尽证明当前身份算法正确。

## 固定条件与有界执行

**日志确认：**先保存 `E/plan.json`，预算为 driver 编译120秒、单运行180秒、最多8次GPU进程、最多15个source、一次step。实际顺序为 plain-warmup、pc-smoke、plain-A、pc-A、pc-B、plain-B、plain-C、pc-C。每次运行前查询 GPU1 UUID 是否有计算进程，未终止其他任务；所有运行按预算完成。

```text
-Dtlc.gpu.generic.batch.states=32768
-Dtlc.gpu.generic.frontier.segment.max.states=32768
-Dtlc.gpu.generic.gpu.segment.accepted.max.states=1048576
-Dtlc.gpu.generic.gpu.segment.output.max.states=32768
```

**源码确认：**本轮 wrapper `/root/tlaplus-gpu/tools/gpu_profile/bounded_proxy_attribution.py:116–133` 不设置 heap/hash/launch override，不搜索参数。driver 的 `init(131072, ...)` 是 host maxStates hint；`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java`，`init:145–179` 在 gpu-segmented 下由固定 segment/accepted 参数决定 native staging 为1048576，hash 使用当前默认2097152、extraHeapWords 使用默认1048576。它不是历史高显存运行的资源快照或相同表状态。`stack.bytes=98304` 与此前有界工具一致。

**源码确认：**两组运行使用同一 SO 和既有 `FusedTimer`，只在采样组启用 CUPTI injection。既有 event 包围 generation loop，读取发生在既有 compute-stream fence 后：`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`，`gpuSegmentProcessInput:10105–10190,10210–10230`。本轮没有新增 device 计数、device barrier 或统计回收复制。既有 event 创建开销同时存在于两组，未测量其相对“完全无event”模式的开销。

## 实测时间与扰动

**实验确认：**原始日志归并如下，单位 ms；process 单位 s。fused 是既有 CUDA event 区间，Native 是 Java 包住 JNI segment 调用的 wall。它们互相包含，不得相加。首 descriptor 是首个source的后继生成，不是初始状态载入 kernel；Native/layer计时也不是完整进程初始化时间。

| 运行 | Native | CPU accepted checks | fused event合计 | 首descriptor | 后续14-source descriptor | step wall | process s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain-warmup | 3386.952 | 15.827 | 3382.717 | 551.485 | 2831.232 | 3425.785 | 7.438 |
| pc-smoke | 3438.294 | 25.850 | 3360.640 | 544.310 | 2816.330 | 3481.300 | 9.639 |
| plain-A | 3379.390 | 12.493 | 3377.313 | 546.446 | 2830.867 | 3399.384 | 9.039 |
| pc-A | 3441.231 | 11.569 | 3365.807 | 552.556 | 2813.251 | 3462.197 | 8.839 |
| pc-B | 3438.998 | 12.243 | 3365.350 | 547.410 | 2817.940 | 3461.452 | 9.842 |
| plain-B | 3378.171 | 8.042 | 3376.448 | 543.552 | 2832.896 | 3391.642 | 7.588 |
| plain-C | 3374.639 | 8.344 | 3372.781 | 543.361 | 2829.420 | 3388.687 | 8.140 |
| pc-C | 3425.078 | 14.262 | 3358.260 | 543.060 | 2815.200 | 3451.690 | 9.439 |

**实验确认：**按预先定义的5%中位数/10%单对数值门槛，A/B/C的PC相对plain Native分别为 +1.830%/+1.801%/+1.495%，中位 +1.801%；fused event 中位 -0.341%；step wall 中位 +1.859%。负值属于观测差异，不是采样加速算法。process wall 中位 +15.957%，单对最高 +29.700%，不满足门槛；完整进程包括CPU oracle、解析、初始化及采样活动回收。

**尚未确认：**完整低扰动资格仍不成立：没有成熟 BFS 稳定窗口，每个新 JVM 只运行一个人工初始层；预热进程也不等于后续 JVM/深层缓存已预热。CUPTI legacy PC sampling 会串行化 kernels，不能仅凭 Native 的小偏差宣称对调度零影响。未分离“仅统计回收”wall；Native差值含采样与回调等多项，不应全部归给D2H或回收。既有密集计数/clock64工具的 O3 资格仍未补齐。

## PC 到具体调用链

**日志确认：**采样 period 为4096 cycles；每组2个 fused kernels，每个 grid=1、block=128、registers/thread=255。CUPTI 的 `local_per_thread=0` 与 `local_total=3467116544` 一并保留在 JSON，不能据前者宣称没有递归栈或 spill，也不能把后者直接称作 heap。四组 `NANO_CUPTI_END errors=0`，硬件/活动 drops=0。

**源码确认：**CUPTI injection 是只读复用 `/data/tmp/nano-medium-hotspots-20261116/pc_injection.cpp` 的 `callback/complete/InitializeInjection:24–91`。P记录为 correlation/function/sourceLocator/pcOffset/stall/samples/latency；I记录为总样本/丢失/period。所有 fused P样本的 functionId 是内联后的 kernel，不能仅按函数名称归类。

**实验确认：**用同一SO的 cubin 执行 `nvdisasm -c -gi -ndf -fun <symbol>`，保留内联来源。完整命令和结果在 `E/binary-extract`、`E/binary-symbols-0.json`、`E/disassembly-0`。反汇编有 indirect branch relocation warning，本轮只使用精确PC到debug行的映射，不推断那些分支的控制流。四次所有保留PC均精确映射，且CUPTI source locator均出现在该PC的内联链中；未知source、未映射PC、行不匹配均为0。

**源码确认：**新分析器 `/root/tlaplus-gpu/tools/gpu_profile/analyze_bounded_attribution.py`：`pc_read:20–43` 只选 generation kernel；`disassembly_map:46–69` 提取PC及内联行；`context:72–84` 只有存在明确 FP/pair/canonical 来源才归 Identity，其余递归语义 helper 不强行猜caller；`pc_summary:87–131` 输出互斥来源及重叠helper集合；`main:134–192` 生成配对结果和完整值文件散列。初版 `bounded-analysis.json` 漏识别 EvalBody 文件全名；修正后 `bounded-analysis-v2.json` 才是本报告依据。该修正把“other”细分为IR，未改变Identity或token查找结果。4项离线归因测试通过，原始结果在 `E/analysis-tests`。

| 正式采样 | 保留样本数 | 明确Identity来源 | token二分查找本体 | 含recordPair的内联链 | 共同helper但caller未保留 | 明确IR来源* | 明确Visited来源 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pc-A | 1080629 | 83.216% | 69.412% | 78.025% | 14.377% | 1.382% | 56样本 |
| pc-B | 1082142 | 83.237% | 69.356% | 78.069% | 14.355% | 1.386% | 55样本 |
| pc-C | 1080442 | 83.217% | 69.310% | 78.018% | 14.373% | 1.384% | 59样本 |

**尚未确认：**上述比例均为PC/stall样本比例。Identity/共享helper/IR/Visited/other来源互斥；token/recordPair列是重叠的热点子集，不能与来源列相加。IR列没有分开Next与GPU性质求值，绝不能解读为“Next只花1.38%时间”。Visited样本少仅限新建表、低并发代理，不测得深层probe/RESERVED次数或真实竞争。

**实验确认：**例如 pc-A 顶部内联链由外到内为：`semanticValueFingerprintPair:2230 → semanticSetNext:1718 → semanticCompare:1942 → semanticSetNext:1728 → semanticCompare:1942 → semanticSetNext:1718 → semanticCompare:2030 → semanticRecordPair:1856 → semanticStringToken:1647 → semanticStringIndex:1639`。该链60775样本，原始PC和其他链在 `E/bounded-analysis-v2.json`。这是实际进入 Identity 的证据，超出了单凭共享函数名猜测归属。

## 代码机制核对

以下均为**源码确认**；CUDA自由函数位于 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`，不属于C++类：

| 方法与行范围 | 核实结果 |
|---|---|
| `semanticStringIndex:1633–1643`、`semanticStringToken:1646–1651` | 在按unsigned stableID排序的全局ID数组中做二分查找，再读取TLC token；不是线性搜索 |
| `semanticSetCardinality:1735–1764` | 对枚举集逐个与prior元素作完整语义比较去重；nested值使每次compare继续深入 |
| `semanticSetNext:1695–1733` | 每取一个语义序下的next元素，都重新扫描集内候选并比较previous/best |
| `semanticRecordPair:1840–1874` | 为第ordinal字段从rank0重新选到该rank；每rank扫描所有字段并重复查token |
| `semanticCompare:1876–2049`，重点`2025–2045` | 记录比较反复取左右字段pair，遇到nested字段递归比较 |
| `semanticValueFingerprintPair:2198–2265` | FP64与digest共享一次walker，但set cardinality、按序枚举、record pair仍触发重复扫描 |
| `semanticCanonicalFingerprint:2267–2303` | 先选择对称性代表再遍历；本轮permutations=1，不包含多置换canonicalization负担 |
| `checkedStateFingerprint:5424–5446` | 默认语义身份进入canonical pair路径；本轮identityMode=`fp64-digest`，没有切换normalized64或关闭digest |
| `genericCheckedStageExplicitEdge:6098–6204`，重点`6126–6134,6195–6196` | GPU性质求值之后计算target身份，再按既有FP/digest协议访问visited |
| `semanticFindFingerprintLayout:5177–5197`、`semanticFindOrInsertFingerprintLayout:5200–5230` | 线性probe、原子读/CAS、RESERVED重试、stableID分配、threadfence后publish；本轮不改协议 |
| `gpuTlaChooseOffset:3185–3202` | IR CHOOSE也可进入semanticSetNext，所以caller未保留的helper样本不能自动归Identity |

**源码确认（循环推导）：**成功完整枚举n字段record时，仅 `semanticRecordPair` 内的token查找次数为 `n * sum(ordinal+1) = n²(n+1)/2`，即每个ordinal重复从头做rank选择；n=6为126次，不含字段名本身的字符串fingerprinting查找。该公式说明源码中的重复工作，不是本轮新增的实际执行计数或实测加速倍数。

**源码确认：**TLC token 来源见 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java`，类 `CheckedValueEncoder` 的 `semanticStringTable:522–545`：按unsigned stableID排表，但tokens来自 `UniqueString.getTok()`；`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedSemanticDescriptor.java`，类同名、descriptor构造`160–180` 导出该表。不能用stableID大小或任意字典序替代既有token顺序。

## 最终判断

**实验确认：**代理的明确观测热点是 Identity 内的“嵌套集合语义排序/去重 → 记录字段排名 → 字符串token查找”；可以停止在这份代理上盲猜三个模块，并以该共享路径作为下一项隔离机制实验对象。

**尚未确认：**“历史深层三部分谁占主要wall”仍缺原MCno深层完整输入/visited与并发条件、合格分区观测和独立候选加速验收。不能宣布原模型检测的全局瓶颈已最终排除Next/Visited。正式优化部署不在本轮范围，本轮未commit、未push、未替换生产产物。
