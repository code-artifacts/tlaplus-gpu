# 当前融合内核调用链与动态观测缺口

日期：2026-11-16。以下代码路径统一相对于 `/root/tlaplus-gpu/`；CU 表示 `tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`。标注源码行范围用于定位冻结版本，不是动态调用次数。

## 公共入口

**源码确认：**`ModelChecker.runTLCGPUCheckedAuto`，`tlatools/org.lamport.tlatools/src/tlc2/tool/ModelChecker.java:1142–1191` → `GpuCheckedAutoFrontier.step`，同包 `gpu/GpuCheckedAutoFrontier.java:195–211` → `GpuTlaCheckedFrontier.stepGpuSegmented`，`gpu/GpuTlaCheckedFrontier.java:549–651` → `GpuCheckedNativeBackend.genericFrontierRunGpuSegment`，`gpu/GpuCheckedNativeBackend.java:179–191` → `GPUCheckedKernel` JNI → CU `genericFrontierRunGpuSegment:10432–10594` → `gpuSegmentProcessInput:9907–10429` → **`genericResidentStepKernel:6434–6683`**。不要误用另一条路径的 `gpuTlaExpandSuccessorsKernel:4004`。

**源码确认：**一层分多个 Java frontier segment，每次 JNI 还可包含多个输入 descriptor，每个 descriptor 再按 launchCapacity 发 kernel。当前 recursive call 路径单 launch 上限 16384 是已有策略（CU:10125），不是本实验要改变的参数。层日志 segments、descriptor 数、kernel launches 不可混称。

## Identity

**源码确认：**CU `genericCheckedStageExplicitEdge:6097–6202` 在 GPU 属性/不变量检查后，以 `checkedStateFingerprint:5424–5446` 求 target 身份；需要 full-state edge 时还可为 source 求身份。随后 `semanticCanonicalFingerprint:2267–2303` 选择 permutation，再遍历变量。

**源码确认：**`semanticValueFingerprintPair:2198–2265` 对每个节点一次语义遍历，同时更新两个不同字节流；它消除了 FP/digest 各自重复的集合顺序搜索和递归 walk，未删除两个累加器。MODEL 与 STRING 字节流有不同处理，不能统一为同一个 hash。无 digest 的调用仍走原单 FP walker。

| 类型/函数 | 已确认工作 | 仍不能由静态源码得知 |
|---|---|---|
| Set / `semanticSetCardinality:1735–1764` | element/prior 两层循环，以结构比较排除重复；早停决定实际扫描次数 | 运行时重复密度与递归比较成本 |
| Set / `semanticSetNext:1695–1733` | 每个输出元素重新扫描原始 arity，寻找严格大于 previous 的最小值 | 深层集合的实际扫描/比较量 |
| explicit Function / `semanticFunctionPair:1769–1838` | 每个 ordinal 从 rank=0 重新选择到 ordinal；每个 rank 扫 arity；递归比较 domain | 实际域大小与子结构共享程度 |
| Record / `semanticRecordPair:1840–1874` | 每个 ordinal 重扫 rank 和字段，重复 string token 查找 | string index 查询在该模型的真实占比 |
| Tuple/interval Function | `semanticFunctionPair` 对其走直接定位，不应套 explicit-domain 排序复杂度 | 类型出现频率 |
| `semanticCompare:1876–2050` | 可递归触发 set/function/record 顺序扫描；Identity、IR、检查均可调用 | 不同调用上下文的动态成本 |

以上表内工作为**源码确认**；运行时列为**尚未确认**。即使树结构某一节点只进入 pair 一次，排序比较也可能反复遍历其子节点；因此“一次候选遍历几次”没有固定整数答案。不同候选/变量之间没有持久保存这些排序结果（源码确认）；复用是否值得做，需要动态数据（尚未确认）。

## Next/IR 与临时构造

**源码确认：**`genericResidentStepKernel:6480–6655` 枚举 branch；nested 路径调用 `gpuTlaNextNestedCandidate:6493`，flat 路径分别执行 enum IR:6547、assignment IR:6625。relation 路径调用 `gpuTlaNextBranchCandidate` / relation helper:6379–6431。表达式入口 `gpuTlaEvalExprRef:3529–3537` → `gpuTlaEvalIrDevice:3418–3440` → 同目录 `GPUCheckedTlaEvalBody.cuh:1–30` 指令循环。

**源码确认：**IR 循环的每轮取 op；程序有条件跳转、递归调用、量词循环和提前失败，静态 programLen 不能当作动态指令数。表达式也用于不变量、VIEW 与动作属性，计数必须携带调用上下文，否则不能把所有 IR 都归于 Next。

**源码确认：**CU `gpuTlaAllocWords:2473–2478` 用 heapTop atomicAdd 申请 words，随后检查界限；构造器 `gpuTlaMakeInt:2496`、interval:2505、set:2516、tuple:2528、record:2640 等写入临时堆。进入身份或检查前可能分配，失败分支也可能已分配；但数量、word 数及失败分支占比均为**尚未确认**。申请字数包括最终越界的 reservation，不等于成功写入/传输字数。

**合理假设：**分支数、早停位置、集合 arity 与递归深度不同会造成 source 线程长尾。不能仅凭分支结构宣布 divergence 主导；需采样 source 指令数、候选数、allocation words 和 cycles 的分布。

## Visited

**源码确认：**CU `checkedFindFingerprint:5468–5474` / `checkedFindOrInsertFingerprint:5476–5485` → `semanticFindFingerprint:5233–5239` / `semanticFindOrInsertFingerprint:5241–5251` → 模板 `semanticFindFingerprintLayout:5177–5196` / `semanticFindOrInsertFingerprintLayout:5200–5230`。默认 semantic 比较 FP 和 digest；normalized64 是不同身份模式，本阶段不切换。

**源码确认：**初槽为 mix(fp)&mask，线性 probe。ID=0 空，ID=-1 RESERVED，正 ID 发布；lookup 用 atomicAdd(id,0)，insert 用 atomicCAS(id,0,-1)。正 ID 后比较 key，digest 比较短路；冲突 probe++；RESERVED 不推进 probe，在外层循环重试同一槽。

**源码确认：**claim 后执行 stable ID atomicAdd、key/digest atomicExch、threadfence、正 ID atomicExch。不得在 claim→publish 之间增加计时、日志、分配或访问额外全局统计。RESERVED 分支是为 pre-Volta warp 发布进展而设计，不能改为阻塞内循环。

**尚未确认：**每候选平均 probe、分位数、RESERVED 重试率与长尾没有现成深层计数。8.84% 负载不排除热点、非均匀 hash、调度竞争。看到 RESERVED 也不能证明它耗时占主导。

**源码确认：**FP/digest 命中是当前实现的身份判定条件，不构成数学上的语义相等证明；stable ID 是发布的编号，不是第三份相等性证据。埋点只能观察，不能改变判定。

## 已有计时与本阶段分界

- **源码确认：**`GpuTlaCheckedFrontier.stepGpuSegmented:549–651` 已有 JNI/native wall、acceptedCheck wall、层 wall；包含 native 主机处理、同步及传输，绝非 kernel 时间。
- **源码确认：**CU `FusedTimer:10104–10179` 可由 `TLC_GPU_NORMALIZED64_EVENTS=1` 记录融合 generation launches 范围，在已有 compute fence:10224 后读 event。它不是 Identity/Next/Visited 分项。
- **源码确认：**`tools/gpu_profile/SegmentTimeline.h` 与 `build_segment_experiments.observe_cuda:68–136` 可在隔离副本记录 generation、成功/失败 compaction 六子阶段及 payload D2H；不应调用该脚本的 launch 参数实验转换。
- **日志确认：**历史 MCno 前缀 fused/native≈99.49% 来自 `/data/tmp/tlc-mcno-performance-20261110/profile-summary.json` 的有限浅层窗口，不能外推16–18层。Nano PC 样本为另一模型，lexical 源码分组也不是独占函数时间。
- **尚未确认：**深层三个区域的真实主导关系。下一步先补观测，不授权算法优化。
