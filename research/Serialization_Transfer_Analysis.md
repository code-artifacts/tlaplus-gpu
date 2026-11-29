# GPU-TLC 深层 BFS：B．状态序列化、共享与传输审计

日期：2026-11-16。仅阅读当前工作区和既有日志；观测方案未实施，未改源码、参数或历史材料。版本、固定参数与证据限制见 [总计划](/root/tlaplus-gpu/research/Focused_Optimization_Plan.md:1)。

## 1．结论

- **[已由代码确认 B1,B3,B5]** 正常 unified GPU-segmented 后继直接使用 primitive arrays 入下一层；没有逐状态重新调用 Java semantic encoder。初态编码、CPU 检查解码与 GPU 输出压缩是不同工作。
- **[已由代码确认 B7–B9]** shareHits/Misses 来自输出压缩对源 heap offset 的复用，不是 visited 命中、值相等或 FP/digest 共享遍历次数。
- **[已由代码确认 B5,B10–B12]** pinned memory、输入/输出双槽和异步传输已经存在；同时保留生成控制同步、压缩尝试同步和 JNI 返回前排空。不能把“使用 async API”当成已经证明重叠充分。
- **[当前无法确定]** 深层压缩、重试、主机复制、DMA 各自占比尚无独立计时。历史小前缀显示融合 generation 主导，不能反向证明深层传输或压缩始终可忽略。

## 2．源码证据索引

**[已由代码确认]** 下列编号包含绝对路径、类/函数和本次磁盘源码行范围；后文引用编号即引用这些位置。CUDA 函数属于 native TU，无 Java 类。

| 编号 | 文件、行范围 | 类／方法／用途 |
|---|---|---|
| B1 | [CheckedValueEncoder.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:54)，54–106、781–935 | CheckedValueEncoder.encode / encodeSemanticState / decodeSemanticState；SemanticEncoder 的 IdentityHashMap、append*、toHeap |
| B2 | [CheckedValueEncoder.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:324)，324–339、587–598、623–737；[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6687)，6687–6711 | header、字符串注册、SemanticDecoder；genericResidentObjectWords 的格式大小 |
| B3 | [GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:194)，194–207、272–287、324–341、549–651、910–1009、1050–1080；[GpuCheckedInvariantChecker.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedInvariantChecker.java:107)，107–138 | GpuTlaCheckedFrontier 初始化 captureEdges、loadInitial/configureSemanticChecks/stepGpuSegmented/checkGpuSemanticBatch/observeAndFilterBatch/checkInvariants/fixedPrefixHeap/cacheProgram；GpuCheckedInvariantChecker.checkEncoded 的 host 解码/检查 |
| B4 | [GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:1212)，1212–1304、1311–1368 | splitSourceDescriptors、GpuHostBatch、GpuHostBatchBuilder 的 descriptor 验证和数组拼接 |
| B5 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10432)，10432–10594；[GpuCheckedNativeBackend.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedNativeBackend.java:179)，179–191 | JNI genericFrontierRunGpuSegment；semantic/host 分派 |
| B6 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2473)，2473–2537、2640–2695、2878–2892、6379–6683；[GPUCheckedTlaEvalBody.cuh](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTlaEvalBody.cuh:160)，160–176、528–543 | gpuTlaAllocWords/AllocInt/Interval/Set/Tuple/Record、gpuTlaExceptUpdate；genericResidentStepKernel、IR LOAD/Tuple |
| B7 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:8649)，8649–8761 | gpuSegmentClaimShareSlot、gpuSegmentMarkValue、gpuSegmentInitOutputKernel |
| B8 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:8776)，8776–8984 | MeasureMarked/AssignOffsets/CopyMarked/MapAcceptedRoots/PackRoots/CommitShareStats kernels |
| B9 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10291)，10291–10426、9612–9616 | gpuSegmentProcessInput edge 计数/分支、accepted 压缩重试、成功统计、打包/D2H；gpuSegmentCompactEdgeChunk 也累加 share stats |
| B10 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:7923)，7923–7927、8050–8069、9799–9904 | 初始化三个 stream/双槽输出 pinned；gpuSegmentEnsureInputBuffers/ScheduleInput |
| B11 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:9907)，9907–9949、10124–10179、10211–10229 | gpuSegmentProcessInput 的输入 D2D、生成 launch、control/fence |
| B12 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:9485)，9485–9526、9720–9797 | gpuSegmentFlushPending、gpuSegmentBuildJavaResult：pinned→vector→Java |
| B13 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:11277)，11277–11302、8436–8486、9254–9334 | genericFrontierTransferStats、genericFrontierAppendInitialGpuSegment、WaitForCsrSlot/PublishCsr 的统计边界 |
| B14 | [GpuCheckedAutoFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedAutoFrontier.java:66)，66–71、145–168；[GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:1452)，1452–1476 | appendInitial 编码、initializeUnified(null FPSet)、InitialBatchBuilder.flush |
| B15 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5032)，5032–5073；[GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:157)，157–161 | genericResidentEnsureProgram 缓存；可选 generationMaxStates 默认 0 |

## 3．编码与内存布局

### 3.1 CPU encoder 的复用范围

**[已由代码确认 B1]** encodeSemanticState 每状态新建一个 SemanticEncoder，然后编码所有变量。seen 是 IdentityHashMap，以 Java 对象身份为键；Tuple/SetEnum/FcnRcd/Record 在递归前 memo，跨同一状态的变量可复用同一 composite。Bool/Int/Model/String/Interval 直接 append，不执行对应 seen.put；不构成跨状态值 intern。

**[已由代码确认 B1,B2]** heap 先存 ArrayList<Long>，toHeap 再分配 long[] 并拆箱复制；Set/Record 按现有顺序编码，没有在此排序。encode(IValue) 返回 hashCode 的旧 scalar 接口不是该语义编码路径。普通分派遇到不支持类型抛异常；appendOpaque 虽有实现，普通 encode 分派并未调用，不能宣称自动降级。

**[已由代码确认 B1,B2]** header 是 64-bit word：tag 高 8 位、arity 中间 24 位、aux 低 32 位。对象布局如下；batch 本身没有独立 magic/version 字节流封装。支持写入某种 tag 不等于所有 evaluator/identity 运算均支持该值。

| 值 | 总 word 数 | 内容 |
|---|---:|---|
| Null / Bool / Int | 1 | Bool/32-bit Int 使用 aux |
| Model / Interval | 3 | Model 的 aux 只存注册字符串 ID 低32位，两个 payload 为 index/type；Interval payload 为上下界 |
| String | 2 | aux 为注册 ID 低32位，payload 另存完整64位 ID，非内嵌 UTF-8 |
| Tuple / SetEnum | 1+n | n 个子值偏移 |
| 区间域 FcnRcd | 3+n | 域上下界、n 个值偏移 |
| 显式域 FcnRcd | 1+2n | 域偏移与值偏移 |
| Record | 1+2n | 字段字符串 ID 与值偏移 |

**[已由代码确认 B1,B2]** decodeSemanticState 每状态新建 decoder，按偏移 memo composite；不提供跨状态 composite 解码缓存。TLC scalar factory/singleton 与 UniqueString 注册复用不能据此推广为跨状态 Record/Tuple 共享。

### 3.2 GpuHostBatch 与 descriptor

**[已由代码确认 B3,B4,B11]** GpuHostBatch 保存三个传入数组引用并验证形状，不逐状态编码或自动深拷贝：

```text
dynamicHeap : long[]    多个逻辑 segment 的动态 heap 串接
absoluteRoots : int[]   每状态 varCount 个 root
segmentDescriptors : int[]  每段 4 个 int
    [heapOffset, heapLength, rootsOffset, rootsLength]
stateCount = rootsLength / varCount
H_segment = fixedPrefix || dynamicHeap[heapOffset : heapOffset+heapLength]
```

**[已由代码确认 B3,B4,B11]** 长度和偏移分别以 word/int 元素为单位。root 与对象内部引用是 H_segment 的 word 下标，“absolute” 不是设备指针或 Java 拼接数组下标。native 把各段动态 heap 放到工作 heap 的 fixedPrefixWords 后。拼接只改变 descriptor 的数组区间，不按外层 heapOffset 重写值引用。

**[已由代码确认 B3,B4]** 固定前缀包括第一个初始状态 heap 和 IR constant heap，不仅仅是模型常量。GpuHostBatchBuilder 的 arraycopy 是独立 segment 拼接，不是对象内容合并或语义 intern。

**[已由代码确认 B3–B5,B11]** 一次 Java batch/JNI 可含多个逻辑 descriptor；一个 descriptor 又可分多个 generation launch。layer 的 segments 是 JNI 批次数，不是 descriptor 数、launch 数或 D2H chunk 数。当前递归 evaluator generation 分支还有至多 16384 sources/launch 的源码限制；这是版本事实，本任务不调整它或最佳参数。

## 4．四种“共享”不能混为一谈

| 机制 | 已核实的键和生命周期 | 发生位置 |
|---|---|---|
| CPU 编码对象 memo | **[已由代码确认 B1]** 同一状态内 Java composite 对象身份 | 初态等调用 encoder 时 |
| GPU 值图引用复用 | **[已由代码确认 B6]** LOAD 获取引用，未改变量保留 root，新容器可沿用旧子引用，EXCEPT 分配新父对象并替换路径 | Next/IR 执行阶段 |
| 输出 compaction share table | **[已由代码确认 B7–B9]** sourceOffset；每个输出 chunk/重试重新清表 | GPU 输出打包 |
| FP64+digest shared walk | **[已由代码确认]** 同一次 identity 遍历更新两个 accumulator；不是 share table | native TU semanticValueFingerprintPair / semanticCanonicalFingerprint，[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2198)，2198–2303 |

**[已由代码确认 B7–B9]** shareHits / shareMisses 的准确口径：

1. MarkValue 先检查偏移/深度；引用固定前缀时直接返回，不计 hit 或 miss。
2. ClaimShareSlot 对 sourceOffset 混合哈希、线性探测/CAS。首次认领该 offset 的 owner 增加 miss，继续递归；已认领 offset 增加 hit 并立即返回，不再遍历子树。
3. 所以 miss 是本次成功 chunk 首次访问的动态对象偏移数（包含 scalar/composite）；hit 是真正到达 MarkValue 的重复偏移访问次数。
4. 相同内容但不同 offset 仍是两个 miss；hit 不是节省字节数，也不是所有逻辑重复子节点的数量。
5. InitOutput 清局部计数，只有成功 chunk 的 CommitShareStats 加到全局。失败重试的工作和 hit/miss 不在最终累计值中。
6. 没有跨 chunk、segment 或层的 share intern。完整 edge 压缩启用时也向相同全局计数提交，不能一般性地称为“accepted-only”。

**[已由日志确认]** MCno 第18层累计 shareHits=371,245,269、shareMisses=192,195,844；rawEdges=csrEdges=0，见 [原日志](/data/multipaxos-gpu-highmem.v0EtZo/run.log:67)，28–29、66–67 行。**[已由代码确认 B9]** rawEdges/csrEdges 仅在 compact-edge 分支累加，完整 edge 分支不更新，零值不能单独排除完整 edge 输出。无论是否含边输出，都不能将 share hit 比率解释为传输压缩率、语义值复用率或 visited 命中率。

## 5．分配、写入与传输位置清单

**[已由代码确认 B1,B4–B6,B8–B12]** 以下是主路径的存储生命周期，不代表已经测出各项成本：

| 阶段 | 分配／写入／移动 | 证据 |
|---|---|---|
| CPU encoder | ArrayList<Long> append、roots 创建、toHeap 拆箱 | B1 SemanticEncoder |
| GPU allocator | atomicAdd(heapTop,words) 预留，再检查范围；失败预留也可能推进 top；Int/Set/Tuple/Record 等填 header/children | B6 gpuTlaAllocWords / Alloc* |
| GPU source roots | generation 读取 source roots，候选 nextRoots 可引用旧值；新 identity 再写 accepted roots/index/count | B6 genericResidentStepRelation，6415–6426；genericResidentStepKernel，6508–6520、6664–6675 |
| GPU 输出 | Mark 可达偏移→Measure words→Scan→Assign offsets→Copy 对象并重写引用→Map roots→Pack 4-byte roots 到 heap 后 | B8,B9 |
| 输入主机 | JNI GetLong/IntArrayElements 可能复制或直接提供访问，不能据源码断言 JVM 零复制；随后 memcpy 到 pinned 确定发生 | B5 10481–10484；B10 ScheduleInput 9863–9889 |
| 输入设备 | pinned→device input staging H2D，再 staging→工作 heap/roots D2D | B10,B11 |
| 输出设备/主机 | output device→pinned D2H，再 vector.insert，最后 NewArray/SetArrayRegion 到 Java | B9,B12 |
| Java batch 汇聚 | primitive arrays 的 arraycopy 拼接，保留每段内部坐标 | B4 GpuHostBatchBuilder |

**[已由代码确认 B3,B5,B9,B12]** 正常 accepted 输出以 primitive arrays 进入下一层，CPU checker 可能为 host invariant 解码，但该路径继续返回/排队 batch，不将解码状态逐个重新 encode。当前模式确实逐层 D2H→Java 队列→下一层 H2D；这不同于“每层仅传一次”，每段和输出 chunk 都可产生拷贝。

**[已由代码确认 B3,B14]** unified 初始化传 null FPSet；不能描述为 CPU 对每个 GPU candidate 最终做 FPSet 精确复核。CPU accepted checks 与身份判重不同。symmetry fallback 的 observeAndFilterBatch 是另外的分支，不代表本次 unified 正常路径。

### 5.1 可定位的条件性冗余

| 情形 | 源码结论 | 是否适用于本次历史单初态 MCno |
|---|---|---|
| 可选 generation descriptor 分片 | **[已由代码确认 B4,B5,B15]** 只切 roots，每片保留完整 heap 区间，native 每片上传；k 片、H words 的 heap 部分为 8kH bytes，多于单次的 8(k−1)H | **[当前无法确定]** 不可用当前新增选项解释旧日志；当前默认 generationMaxStates=0 |
| 多初态初始化 | **[已由代码确认 B13,B14]** 额外初态先上传注册 visited，再保留 heap/筛选 roots，首次生成时再上传，未回收被筛初态的不可达 heap | **[已由日志确认]** 原运行初态为1，不是此轮热点证据 |
| CPU 过滤后保留 heap | **[已由代码确认 B3]** observeAndFilterBatch 筛 roots/descriptors，复用原 dynamicHeap，可携带已不可达值 | **[已由代码确认 B3,B14]** 属 fallback，不能自动套用 unified |
| 完整 edge 与 accepted 双输出 | **[已由代码确认 B9]** ProcessInput 10310–10324 先处理完整 edge，随后压缩 accepted，可重复值图输出 | **[已由日志确认]** 原运行计划仅 invariant/deadlock，未记录时序、host action 或 VIEW；**[合理推测，尚未验证]** 不应作为本次主要解释，不能只由 edge=0 排除 |
| 压缩失败减半重试 | **[已由代码确认 B9]** 重新 Mark/Measure/Scan/Copy 等；不重跑 Next、identity 或 visited | **[当前无法确定]** 原日志没有重试次数和耗时，share stats 又排除失败尝试 |
| 每层 frontier 回传再上传 | **[已由代码确认 B3,B9,B12]** gpu-segmented 模式中由主机队列保存 frontier 的真实移动，不是另一 host-segmented 模式 | **[已由日志确认]** 原日志累计 H2D/D2H 确实递增；不能仅据字节数判为主要瓶颈 |

**[已由代码确认 B3,B15]** cacheProgram / genericResidentEnsureProgram 会缓存 IR 和常量；不是每个 segment 重传整个 IR。跨层传输、GPU compaction 和 host arraycopy 都不能笼统称为“重复 Java 编码”。

**[已由代码确认 B3]** 当前 captureEdges 的条件为 LIVENESS、host action property 或 VIEW+host invariant（初始化194–207行）；普通 host invariant 本身不启用完整边。历史运行的计划证据见原日志28–29行及 [MCno.cfg](/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg:1)，1–13行。当前源码条件与旧日志须分开陈述，不能补造旧库的开关记录。

## 6．pinned、双缓冲及 async 的真实边界

**[已由代码确认 B10–B13,B5]** 已实现如下依赖：

```text
host 等 InputConsumed[slot] → memcpy pinned → upload stream H2D → InputReady
compute 等 InputReady → D2D 到工作 heap/roots → InputConsumed → generation
compute compact/Pack → ComputeDone → copy stream 等事件 → payload D2H → CopyDone
host 复用输出槽/返回 JNI 前等 CopyDone → vector/Java
```

**[已由代码确认 B5,B10]** 输入/输出双槽，以 sequence/descriptor 交替；JNI 在处理当前 descriptor 前调度下一 descriptor，具备预取机会。host 用 cudaHostAllocDefault，设备用独立分配和显式拷贝；没有因此实现 Java heap 与设备 heap 零复制。单 descriptor 的 JNI 调用没有本次调用内的下一输入可预取。

**[已由代码确认 B9–B13]** 约束重叠的同步包括：输入缓冲扩容前同步 compute/upload（9799–9832）；生成控制回读后 compute 同步（10211–10224）；每次压缩 control 回读后 compute 同步（10368–10392）；输出槽复用/调用返回前排空（9485–9490、10566–10594）。CSR publish 在 callback 前等待 D2H，并有 CPU release slot 协议（9254–9334）；本阶段不优化 CSR。

**[当前无法确定]** 实际 copy/compute overlap、空闲气泡、pinned 内存带宽及 JNI 隐式复制比例没有当前 MCno 时间线证据；三 stream 不等于三者一直并行。不能提出“增加 pinned/异步/双缓冲”作为尚不存在的基础功能。

## 7．现有字段口径与观测缺口

**[已由代码确认 B9–B13]** TransferStats 导出14个 long。字段不是所有 CUDA 活动的总账：

| 字段 | 实际口径／遗漏 |
|---|---|
| h2dBytes / h2dCalls | 主路径 heap+roots 上传等显式累计点；不含 D2D、host memcpy 或所有 setup/query 拷贝 |
| d2hPayloadBytes / d2hHeaderBytes | 主动累计的 payload/control；CSR header 还包含 host 填写字节，不能一般性当全是 PCIe DMA |
| h2dWaitNanos | 常规段只量等 InputConsumed 槽复用，不量 DMA；initial append 的区间又含 initial visited kernel 同步 |
| d2hWaitNanos | 输出完成等待、CSR 等待、compaction control 同步，后者也等待计算；不含 generation 10224 fence |
| segmentHeaders / acceptedStates | 成功输出 chunk / accepted 计数；不是 JNI segments 或所有 kernel 数 |
| dynamicHeapWords | 成功打包输出累计 words，不是 allocator 累计请求或当前活跃 heap |
| shareHits / shareMisses | 成功 chunk 的偏移复用统计，具体见第4节 |
| heapWords / heapPeakWords | genericFrontierStats 工作 heap 当前/历史水位；非总 CUDA allocation、非累计写入或 allocator 时间 |

**[已由代码确认]** 最后一行来自 native TU genericFrontierStats 与累计器，见 [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:11241)，11241–11274、4260–4293。TransferStats 自身读取 share counters 也发起 D2H（11281–11282），没有记入该返回值的传输计数。

**[已由日志确认]** 第18层输出累计 dynamicHeapWords=1,466,492,646、acceptedStates=11,865,924、varCount=5，满足：
`8×dynamicHeapWords + 4×5×acceptedStates = 11,969,259,648` bytes，与 d2hPayloadBytes 相符。总 H2D=6,540,309,060 bytes；此关系是该配置/日志的一致性检查，不证明一般带 edge 配置也只有这种 payload。来源：[原日志](/data/multipaxos-gpu-highmem.v0EtZo/run.log:67)，67 行；变量数的配置上下文见 [历史分析](/root/tlaplus-gpu/docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:25)，25–65 行。

## 8．最小新增观测方案

**[合理推测，尚未验证；设计方案，未实施]** 与 A 报告共用一套账本，不再独立重复插桩：

| 最少观测 | 边界／单位 | 用途 |
|---|---|---|
| H-input | JNI GetArrayElements wall 与 pinned memcpy wall 分开 | 区分 JVM/CPU 拷贝 |
| T-upload / T-consume | upload H2D、compute D2D events | 量实际移动，复用已有 fence 后读取 |
| T-generation | A 的融合父区间 | 压缩不混入 generation |
| T-compact | 每次尝试清表到 Map；Pack 单列成功 chunk 子段 | 成功/失败时间、重试原因；显著后才细分六 kernel |
| T-payload | copy stream 依赖之后 memcpy 前后 | D2H DMA 与依赖等待分开 |
| H-output | pinned→vector；NewArray/SetArrayRegion wall | 主机返回构造 |
| 数量／流量 | descriptor、launch、成功 chunk、retry；ΣheapLength 与不同输入 heap 区间的去重长度 | 识别粒度混淆和重复上传 |

**[合理推测，尚未验证；设计方案，未实施]** allocator 若需要定位，只在同一批抽样 lane 累积请求数、requested words、成功 words、失败预留和 tag/构造类别；每 lane 本地累计，原有 fence 后输出。成功输出 words 已有计数，不能用它替代生成时所有分配/写入。主机 memcpy、D2D、DMA、compaction 对象写入分别记 bytes，不合成一个含混“序列化吞吐”。

**[合理推测，尚未验证；设计约束，未实施]** 不新增每段同步；当前依赖 events 以 cudaEventDisableTiming 创建，需独立 timing events，不能直接复用 elapsed。用跨 stream 时间线并集判断重叠，不能把各 stream service sums 相加当端到端 wall。若需时钟对齐，用支持 P100 的活动跟踪另做受控诊断，不在本轮运行。

**[合理推测，尚未验证]** 该方向当前排在融合内核内部诊断之后。只有 T-compact/H-output/T-payload 证据显著，才考虑局部去冗余；不做大规模流水线重构，不调整 chunk/segment/heap 容量。任何值图复用都必须保留固定前缀坐标、引用有效期、异步槽所有权和 fail-stop，不能把 offset 相同/字节相同当成跨表示语义相等。
