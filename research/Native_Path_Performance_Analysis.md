# GPU-TLC 深层 BFS：A．Native 路径内部耗时审计

日期：2026-11-16。范围：只读代码分析与观测设计；本报告没有实施计时或运行实验。

## 1．结论与证据等级

- **[已由日志确认]** 前 18 层 native inclusive 为 9685.369 秒，占累计层 wall 的 94.66%。它不是 GPU kernel 时间。
- **[已由日志确认]** 既有 MCno 有界 1–13 层剖析中，融合 generation kernel 为 119.488549 秒，native 为 120.097876 秒，约 99.49%。只能支持优先调查该融合内核；不代表第 16–18 层占比，更不能分解该内核内部六阶段。
- **[已由代码确认]** 默认语义路径将 Next、IR 求值、GPU 性质检查、canonical fingerprint/digest、visited 和 accepted roots 暂存融合。接受后的值图压缩另有 kernel 序列。
- **[合理推测，尚未验证]** 语义有序遍历/指纹与 Next/IR 是优先调查的两个模块，尚无它们各自深层耗时占比。visited 不能因低装载率排除。
- **[当前无法确定]** 历史运行库的启动时摘要未保留。当前源码已经变化，不能作为历史长跑 native 的精确源码。来源、摘要和不变参数见 [总计划](/root/tlaplus-gpu/research/Focused_Optimization_Plan.md:1)。

历史来源：[原始层日志](/data/multipaxos-gpu-highmem.v0EtZo/run.log:32)，32–67 行；[既有设备归因报告](/root/tlaplus-gpu/docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:97)，97–143、145–173 行；对应 [已存在的 profile-summary.json](/data/tmp/tlc-mcno-performance-20261110/profile-summary.json:1)。本轮仅阅读这些证据，没有重新剖析。

## 2．可核查源码索引

**[已由代码确认]** 下列源码索引及第 4、5 节表格中的代码结论均依据本次工作区；表内 A 编号指向此处的绝对路径、类／函数及行范围。CUDA 的“类”记为 native TU（无 Java 类）。

| 编号 | 绝对路径及行范围 | 类／方法／职责 |
|---|---|---|
| A1 | [ModelChecker.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/ModelChecker.java:1170)，1170–1189 | ModelChecker 的 checked-auto BFS step 循环 |
| A2 | [GpuCheckedAutoFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedAutoFrontier.java:195)，195–211 | GpuCheckedAutoFrontier.step；状态检查和失败处理 |
| A3 | [GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:549)，549–650 | GpuTlaCheckedFrontier.stepGpuSegmented；JNI wall、CPU check、层提交 |
| A4 | [GpuCheckedNativeBackend.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedNativeBackend.java:179)，179–191；[GPUCheckedKernel.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedKernel.java:73)，73–84 | genericFrontierRunGpuSegment 分派／native 声明 |
| A5 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10432)，10432–10594 | JNI Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierRunGpuSegment；数组、descriptor、prefetch、返回 |
| A6 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:9907)，9907–9950、10104–10269 | native gpuSegmentProcessInput；输入消耗、融合 launch、控制回传/fence |
| A7 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6379)，6379–6431、6434–6683 | genericResidentStepRelation / genericResidentStepKernel；relation、nested、普通分支，accepted 暂存 |
| A8 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:3418)，3418–3440、3529–3537、3698–3700、3738–3740、6547–6548、6625–6626；[GPUCheckedTlaEvalBody.cuh](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTlaEvalBody.cuh:1)，1–55 | gpuTlaEvalExprRef → gpuTlaEvalIrDevice/CallsDevice 模板求值体；gpuTlaNextBranchCandidate 共享候选求值；当前 fused genericResidentStepKernel flat 调用点 |
| A9 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6097)，6097–6202；6041–6094、5612–5645 | genericCheckedStageExplicitEdge → GPU action properties / semantic invariants → identity → visited |
| A10 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5424)，5424–5482 | checkedStateFingerprint[32]、checkedFind[OrInsert]Fingerprint 分派 |
| A11 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2267)，2267–2303、2198–2264、1695–1837、1876–2050 | semanticCanonicalFingerprint、semanticValueFingerprintPair、semanticSetNext/Cardinality、semanticFunctionPair、semanticCompare |
| A12 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5173)，5173–5251 | semanticFindFingerprintLayout / semanticFindOrInsertFingerprintLayout |
| A13 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10321)，10321–10426；8649–8984 | accepted 输出 Mark/Measure/Scan/Assign/Copy/Map/Pack、重试和 payload |
| A14 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:11241)，11241–11301；4260–4293 | genericFrontierStats / genericFrontierTransferStats 和统计累加器 |
| A15 | [SegmentTimeline.h](/root/tlaplus-gpu/tools/gpu_profile/SegmentTimeline.h:1)，1–166；[build_segment_experiments.py](/root/tlaplus-gpu/tools/gpu_profile/build_segment_experiments.py:40)，40–136、173–225 | 隔离 observer 的事件、压缩阶段、payload 和 Java 层账本设计 |

## 3．Java → JNI → CUDA 的共同前缀

**[已由代码确认 A1–A7]** 六个阶段共同沿下列链进入 GPU，不存在每阶段一次 Java/JNI 调用：

```mermaid
flowchart TD
    M[ModelChecker checked-auto loop] --> A[GpuCheckedAutoFrontier.step]
    A --> J[GpuTlaCheckedFrontier.stepGpuSegmented]
    J --> B[GpuCheckedNativeBackend.genericFrontierRunGpuSegment]
    B --> K[GPUCheckedKernel native declaration]
    K --> N[JNI genericFrontierRunGpuSegment]
    N --> P[gpuSegmentProcessInput: logical descriptor]
    P --> F[genericResidentStepKernel: fused generation]
    F --> S[Next enumeration and semantic evaluation]
    S --> I[GPU properties and invariants]
    I --> C[Canonical identity / FP64 and digest]
    C --> V[Visited query-insert and stable ID]
    V --> R[Accepted roots staging]
    R --> O[Mark / Measure / Scan / Assign / Copy / Map / Pack]
    O --> D[D2H and JNI arrays]
    D --> H[CPU checks then commit and next frontier]
```

**[已由代码确认 A3,A5]** Java 的 segments 计数是外层 JNI 输入批次数。一批含多个 4-int descriptor，每 descriptor 才进入 gpuSegmentProcessInput，再按 batch 上限 launch；不能把 segments 当成 kernel 或传输次数。

## 4．六阶段逐项定位和计时空白

| 目标阶段 | 接共同前缀后的 CUDA 调用链与实际边界 | 当前独立计时状态 |
|---|---|---|
| GPU Successor Generation | genericResidentStepKernel → genericResidentStepRelation/gpuTlaNextRelationCandidate 或 gpuTlaNextNestedCandidate；普通分支枚举/guard/assignment；成功候选才 generated++。[A7,A8] | 未独立拆出 Next 控制逻辑；只有整个融合区间可选事件 |
| Semantic Evaluation | 上述枚举和 guard/assignment → gpuTlaEvalExprRef → gpuTlaEvalIrDevice；随后 genericCheckedEvaluateActionProperties / genericCheckedEvaluateSemanticInvariants 再调用求值器。[A8,A9] | 未独立计时；它嵌套在 Next 或检查中，不能与 Next inclusive 相加 |
| Symmetry Canonicalization | checkedStateFingerprint → semanticCanonicalFingerprint 的 permutation=1..count-1 循环 → semanticCompare；选择 best。[A10,A11] | 未独立计时。历史 MCno permutations=1，这个比较循环零次，不是热点证据 |
| Fingerprint / Digest | 选择 best 后逐变量 semanticValueFingerprintPair，集合/显式函数语义排序及递归子值遍历。[A11] | 未独立计时；当前默认 pair 共享遍历，FP64 与 digest 不是两个可直接相加的墙钟阶段 |
| GPU Visited Query / Insert | genericCheckedStageExplicitEdge → checkedFindOrInsertFingerprint → semanticFindOrInsertFingerprint/Layout；边捕获分支还有 source lookup。[A9,A10,A12] | 无独立耗时、探测或竞争计数；详见 C 报告 |
| Accepted State Staging | inserted=true 后 atomicAdd(nextSize) → accepted roots/index 写入、stateCount++；然后另行 compact accepted roots、D2H。[A7,A13] | 内核内写入未计时；压缩/重试仅已有候选 observer 设计，普通日志无其分项 |

**[已由代码确认 A9]** 性质检查位于 visited 去重前。不能为了缩短“重复候选”路径而挪到 visited 后或跳过；本报告不提出此类改动。
**[已由代码确认]** MCno.cfg 的 INVARIANTS 是 TypeOK、Linearizability，CHECK_DEADLOCK TRUE；无 SYMMETRY、无 temporal property。见 [MCno.cfg](/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg:1) 1–13 行及历史原日志的 backend 描述。identity 内集合/函数排序不能与 symmetry 置换枚举混称“对称性成本”。

## 5．已有观测到底覆盖什么

| 现有字段/工具 | 边界及限制 |
|---|---|
| nativeWallMs | A3 568–573：Java 对整次 JNI 调用的 inclusive wall，含数组获取、编排、所有 GPU 工作及其等待、native vector/JNI 返回数组；不含后续 Java accepted check |
| acceptedCheckWallMs | A3 617–619：acceptedBatchChecker.check，包括 host 解码/检查，不是纯 invariant 函数时间 |
| layerWallMs / csrWaitWallMs | A3 629–648：整层 wall；CSR drain 是调用线程等待，不能代表后台 worker 全部 CPU 时间；MCno 无 CSR，不研究其算法 |
| NORMALIZED_FUSED_EVENT | A6 10104–10179、10224–10229：TLC_GPU_NORMALIZED64_EVENTS 可选事件包围 generation launch 循环，现有 fence 后读取；它不是只测 normalized64，也未分离六阶段 |
| h2d/d2hBytes、Calls、WaitNanos | A14：选定调用的字节/次数/主机等待；generation 控制 fence 未计入 D2HWaitNanos；详见 B，禁止将 wait 当 copy engine 全部时长 |
| heapWords/heapPeakWords、generated/distinct | A14：容量和工作量线索，不是 allocator 耗时或 visited 性能指标 |
| 隔离 SegmentTimeline observer | A15：generation、每次 accepted/edge compaction 的六段事件、payload、host scan 和 Java 子账本；不是默认 runtime 的现成输出 |

**[已由代码确认 A15]** observer 的 read 先 cudaEventQuery、再 ElapsedTime，设计为在原有 fence 后读取，不新增等待。同步用的 gGpuComputeDone/CopyDone/InputReady/Consumed 事件以 cudaEventDisableTiming 创建，不能直接拿来测 elapsed（GPUCheckedTla.cu 8066–8069）。
**[已由代码确认 A15]** build 脚本 prepare 绑定 Nano 验收 manifest，launch 实验匹配旧 1024 字样，而当前 generation cap 包含 16384（A6 10125）。不能直接执行历史脚本来声称覆盖当前 MCno；本轮未执行它，也不采用其中的 launch 参数实验。

**[当前无法确定]** 源码中存在 FusedTimer 不等于根目录现有库已经包含此开关。当前源码与根目录库的对应关系没有构建证明；不要直接对现有库宣称可启用该事件。历史 Nano 的 inclusive `clock64` observer 也不能充当 MCno 的独占分解：见 [HeapGenerationObserver.cuh](/data/tmp/nano-heap-performance-20261116/HeapGenerationObserver.cuh:9)，`lane/sampled/Scope/Generation/emit` 9–41 行；[analyze_inner.py](/data/tmp/nano-heap-performance-20261116/analyze_inner.py:3)，3–6 行明确禁止嵌套值相加。

**[已由代码确认]** VIEW 配置会走 `semanticViewFingerprint` 而非上述完整状态 canonical 路径；见 [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5258)，native TU `semanticViewFingerprint` 5258–5310、`checkedStateFingerprint` 5424–5465。当前 MCno 不启用 VIEW；不能将其他配置的开销套入 MCno。

## 6．最小新增观测设计：只设计，不实现

### 6.1 第一层：保持融合内核的流级账本

**[合理推测，尚未验证；设计方案，未实施]** 复用现有 Java native/layer wall；复用已存在 FusedTimer 的边界概念。最少补充以下区间类型：

| 观测点 | 起止与读取位置 | 要回答的问题 |
|---|---|---|
| T1 input upload | upload stream 的两次 H2D 前后；对应 descriptor 既有 generation fence 后读，或槽复用 fence 后读；JNI 返回前回收全部 pending 记录，不遗漏单段/末尾槽 | H2D DMA 与 pinned memcpy 分开，是否真的与计算重叠 |
| T2 input consume | compute stream 中 WaitEvent 之后，heap/roots D2D 前后 | 输入消费和重置的成本；与 generation 分开 |
| T3 fused generation | 原 FusedTimer 边界；generation 原有控制 fence 后读 | 下一步内部采样的父区间；保留每次 launch source 数和模板类型 |
| T4 accepted compact attempt | 每次从清 share table 至 Map；成功后的 Pack 另作成功 chunk 子段；按 attempt/status 记录，在既有 control/copy fence 后读 | 成功与失败尝试分别累计，避免 share 统计隐藏失败成本 |
| T5 payload D2H | copy stream 等待依赖完成之后、实际 memcpy 前后；FlushPending 既有完成 fence 后读 | DMA 服务区间；dependency 等待另标，不冒充传输 |
| H1/H2/H3 host | JNI array acquire+pinned memcpy；pinned→vector append；vector→Java result | CPU marshaling 是否值得深入；与设备区间保留时间线重叠 |

T4 若有显著占比，再复用 observer 的 Mark/Measure/Scan/Assign/Copy/Map 六细分；初始诊断不强制每个小 kernel 插事件。Thrust scan 的 host wall 与其 stream event 是嵌套关系，不能相加。

### 6.2 第二层：融合内核内少量 source 采样

**[合理推测，尚未验证；设计方案，未实施]** 采用预先确定、与状态哈希和执行结果无关的 source ordinal 分层抽样；保留 layer/descriptor/source/branch 关联。每采样 lane 写私有记录，原有 fence 后统一读取，不对所有候选增加共享原子。
在同一 lane 上用 clock64 做以下六类区间，报告为 sampled cycles/source、cycles/candidate、分位数；不转换为可相加的设备墙钟：

1. Next 控制 self：candidate 枚举 inclusive 减去其中顶层 IR 求值，包含没有产生候选的枚举/guard 失败和最后一次 cursor 耗尽调用。
2. Semantic evaluation：Next 中顶层 IR + GPU property/invariant 顶层求值；递归 IR 子调用只记 depth/count，不能再作为父区间的额外时间。
3. Symmetry selection：semanticCanonicalFingerprint 的 best 选择循环；permutations=1 记零次比较。
4. FP/digest value walk：best 确定后整次 pair 遍历；其中排序/比较计调用数、arity、最大深度，不与 pair inclusive 时间重复相加。累加器更新和排序暂不强行拆成两个“纯耗时”。
5. Visited：checkedFind/Insert 调用 inclusive，配合 C 报告的 probes/RESERVED/插入分支记录。
6. Accepted staging：新状态的 nextPos 分配及 roots/index/stateCount 写入；未插入分支也保留 outcome。

**[合理推测，尚未验证；设计方案，未实施]** 另外保留 source 总周期、未归类 remainder、候选数、失败原因。统一记录整数周期，不跨 SM 相减时钟。
**[合理推测，尚未验证；设计约束，未实施]** visited 只在整个 helper 边界计时，不在 RESERVED→publish 窗口插入写记录或时钟读取，详见 C 报告。没有必要为这六阶段拆 kernel、改变身份函数、创建新全局 barrier 或强制 stream synchronize。诊断版有额外寄存器/局部内存开销，必须与普通版区分，不能用采样版端到端时间宣称优化收益。

### 6.3 防止重复计时的验收口径

**[合理推测，尚未验证；设计约束，未实施]** 以下是将来诊断记录的核算规则：

- Java native wall 是父区间；device events、host marshaling、API wait 都是它的不同视角，不能加回 native wall。
- CUDA stream interval 可能包含设备空闲/host 提交空隙，不等于单 kernel active time。结合既有 CUPTI/nvprof activity 对齐 launch，P100 工具能力需另核实，不在本轮运行。
- H2D、D2H、compute 可重叠，分别给 service sums 和时间线区间并集；不将三者相加解释端到端 wall。
- cudaStreamSynchronize 耗时是未完成工作的剩余等待，不再与被它等待的 kernel/copy 活动加总。
- device cycle 只在同一抽样 lane 中按互斥归属解释；不能总和所有线程周期当秒，也不能用它们百分比分摊深层 wall。
- 只有 count、input identity、状态覆盖和失败状态完整时接受记录；丢记录、event error、采样缓冲溢出均标记诊断无效，不能修改模型执行 status 来掩盖错误。

## 7．本方向的决策

**[合理推测，尚未验证]** 第一模块是默认语义 identity 的结构有序遍历/FP64+digest；第二模块是 Next/IR 枚举求值及其临时对象分配。两者在历史融合热点内，有明确的机制线索，但深层分摊仍 UNKNOWN。
**[任务约束]** 固定 batch=32768、input=32768、accepted=1048576、output=32768；不设计 65536 对照，不改 CSR/CPU checker/visited 身份或容量，不执行构建或实验。
