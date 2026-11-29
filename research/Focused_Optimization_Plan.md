# GPU-TLC 深层 BFS：定向优化与观测计划

日期：2026-11-16。任务类型：只读源码分析、历史证据核对、最小性能观测设计。**本轮未实现任何优化或插桩，未编译、运行模型或进行 GPU 实验。**

交付导航：[A Native 路径](/root/tlaplus-gpu/research/Native_Path_Performance_Analysis.md:1)、[B 序列化与传输](/root/tlaplus-gpu/research/Serialization_Transfer_Analysis.md:1)、[C Visited](/root/tlaplus-gpu/research/GPU_Visited_Performance_Analysis.md:1)。

## 1．审计快照与证据规则

**[已由代码确认]** 读取工作区时，分支为 clean-master，HEAD 为 db20d2720bd9376c3024454b01f7d8b3749b713d（Save GPU VIEW, wide CSR labels, and validation progress）。工作区有既存未提交/未跟踪文件，因此本文引用的是当前磁盘源码，不是仅用 HEAD 能重建的快照。报告行号以本轮读取版本为准。

| 对象 | 本轮读取的 SHA256 |
|---|---|
| 当前 [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1) | 92d279f8b3920d10e0f778e0a0a1fb6a10607970c933e9174ed8f8d52e1b19c7 |
| 当前 [CheckedValueEncoder.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:1) | d729f69da1f775bdf7f054accfe86c046682de984041eac5c4a5b009c985adea |
| 当前 [GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:1) | 01b2b0186c5dc225099966973b847304adbeefa750cf790faabdafc7b8d4d1a8 |
| 根目录 [semantic .so](/root/tlaplus-gpu/libtlc_gpu_checked_semantic.so) | e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f |
| [生产 JAR](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/dist/tla2tools.jar) | bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383 |
| [历史18层原日志](/data/multipaxos-gpu-highmem.v0EtZo/run.log:1) | a7816043c1396c8bc719fb6303bc51621a03fd9c2afd4e03c9a986ed00c3451e |
| 既存 tracked git diff --binary 的摘要 | f2548c4efc42c9a4b2e57efdb16d992c86682fdc1e7464aca6e8b8c5156748ae |

**[当前无法确定]** 原18层长跑启动时没有保存实际加载库的哈希；不能证明它与当前源码对应。既有11月10日设备报告冻结了 JAR/.so，指出该 .so 仍分别遍历 FP64/digest，而当前源码已有 pair 共享遍历。证据：[MultiPaxos_MCno_Performance_Analysis_20261110.md](/root/tlaplus-gpu/docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:25)，25–65 行；源码为 native TU semanticValueFingerprintPair / semanticCanonicalFingerprint，[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2198)，2198–2303 行。因此“旧日志慢”与“当前源码仍有该旧缺陷”不能画等号。

本报告统一使用四类结论标签：

- **已由代码确认**：当前源码可直接核实的行为/边界；有路径、类/函数和行范围。
- **已由日志确认**：既有 raw log/设备汇总或验收报告记录的事实；给出来源。计算值来自这些输入，不是本轮测量。
- **合理推测，尚未验证**：候选瓶颈、优先级和未实施的观测/优化设计。
- **当前无法确定**：缺失的归因、源码/二进制对应或正确性证明。

已阅读并采用五个项目 skills：tla-repo-navigator、tla-call-chain-analysis、tla-gpu-architecture、tla-gpu-serialization、tla-performance-profiling，源文件位于 /root/.codex/skills/ 各同名目录下的 SKILL.md。其通用建议不能覆盖本任务的只读和禁止参数实验约束。

## 2．固定范围与参数

以下为**任务约束**，不是优化变量：

| 参数 | 固定值 |
|---|---:|
| tlc.gpu.generic.batch.states | 32768 |
| tlc.gpu.generic.frontier.segment.max.states | 32768 |
| tlc.gpu.generic.gpu.segment.accepted.max.states | 1048576 |
| tlc.gpu.generic.gpu.segment.output.max.states | 32768 |

不运行或计划 Batch65536 对照，不扩大 batch/segment，不扩临时 heap、visited 容量，不搜索参数；不做 CSR 优化、CPU accepted-check 重构、visited 重写、大规模流水线重构或 MultiPaxos 专用优化。其他既定参数、模型、性质和种子也不擅自更改。

**[已由代码确认]** 参数在 GpuTlaCheckedFrontier.init 静态初始化及 native 初始化中决定批/段/输出形状，见 [GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:146)，类 GpuTlaCheckedFrontier.init 配置读取 146–190 行；[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:7734)，native JNI genericFrontierInit 的分段缓冲容量/分配 7734–7927 行。原有历史报告中的扩 batch 建议不属于本阶段计划。

## 3．前18层证据重核

**[已由日志确认]** 原日志 [run.log](/data/multipaxos-gpu-highmem.v0EtZo/run.log:32)，32–67 行与既有 [CSV](/root/tlaplus-gpu/docs/performance/multipaxos-gpu-first18-20261110.csv:1)，1–19 行一致。本轮仅重新汇总已有行：

| 指标 | 值 | 限制 |
|---|---:|---|
| 累计 generated | 38,465,964 | 保留日志原字段口径 |
| 累计 distinct | 11,865,925 | 含1初态；按 GPU identity，不是完整语义相等证明 |
| 第18层下一 frontier | 5,328,198 | 尚待后续展开 |
| 累计层 wall | 10,232.001 s，2h50m32s | 不含初始化及部分层间工作，不是整个进程总 wall |
| native inclusive | 9,685.369 s，94.6576% | 不等于 kernel time |
| CPU accepted check | 546.608 s，5.3421% | 含解码/host checker，不是纯 invariant 时间 |
| 第16–18层 wall | 9,328.729 s，91.1721% | 第18层独占累计51.6804% |
| H2D / D2H payload | 6.0911 / 11.1472 GiB | 显式累计点，不覆盖全部复制，见 B |
| heap 历史峰值 | 68,813,473 words，525.005 MiB | 工作临时 heap 水位，不是全部 CUDA 显存 |
| visited 装载率 | 11,865,925 / 134,217,728 = 8.8408% | 分母取历史资源记录；不是探测/竞争指标 |
| 传输/输出计数 | H2D569、D2H1329、headers522 | 不等于 kernel 次数或 Java JNI 批数 |

**[已由日志确认]** 深层单位候选 native 成本确实上升。计算：nativeWallMs × 1000 / 本层 generated 增量。

| 层 | 输入源 | 本层候选 | 本层新增 identity | layer s | native µs/候选 |
|---:|---:|---:|---:|---:|---:|
| 12 | 28,038 | 157,644 | 67,614 | 23.830 | 133.96 |
| 13 | 67,614 | 399,066 | 164,196 | 86.993 | 189.68 |
| 14 | 164,196 | 1,002,918 | 389,946 | 220.104 | 200.87 |
| 15 | 389,946 | 2,405,646 | 868,674 | 542.198 | 209.80 |
| 16 | 868,674 | 5,309,004 | 1,765,578 | 1275.092 | 223.48 |
| 17 | 1,765,578 | 10,531,386 | 3,233,760 | 2765.699 | 248.82 |
| 18 | 3,233,760 | 18,554,490 | 5,328,198 | 5287.939 | 272.08 |

**[已由日志确认]** 原历史设备剖析不是空白：另一冻结产物的1–13层有界 MCno 实验 fused119.488549s/native120.097876s=99.49%，第13层99.55%。见 [历史设备报告](/root/tlaplus-gpu/docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:97)，97–143 行和 [profile-summary.json](/data/tmp/tlc-mcno-performance-20261110/profile-summary.json:1)。两者均用 FP polynomial 7；helper seed=0，长跑 seed=-5734004583031568852，前缀驱动/覆盖范围也不同。因此不是原长跑重放，也不能作为16–18层比例。255 registers/thread 是静态资源线索，不证明动态 occupancy、spill 或深层瓶颈。

**[当前无法确定]** 无独立计时的16–18层不能继续划分为 Next、identity、visited、packing 百分比。PCIe 字节数量、share 比率、低装载率和525MiB峰值也不能替代归因。原18层无完成页尾，不能表述为完整模型检测成功；CPU 不同参数运行不能用来给正式加速比。

## 4．当前最值得优化的两个模块

### 优先级1：语义 identity 的有序结构遍历／FP64+digest

**[已由代码确认]** native TU semanticValueFingerprintPair 对 Set/Interval 调 semanticSetCardinality/SetNext；显式函数按 ordinal 调 semanticFunctionPair，Record 调 semanticRecordPair。集合逐元素去重比较、逐次找下一最小元素，函数/Record 从rank0重新扫描到ordinal；结构比较可能递归进入嵌套值。当前 pair 已合并两个 accumulator 的遍历，不能将“再合并两次遍历”列为当前尚未实现的优化。

代码证据：[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1695)，semanticSetNext/Cardinality 1695–1764，semanticFunctionPair 1769–1838，semanticRecordPair 1840–1874，semanticCompare 1876–2050；pair/canonical 2198–2303。

**[已由日志确认]** 历史1–13层融合热点包含该阶段；原 MCno permutations=1，没有 symmetry 置换选择成本，仍有结构排序/遍历。另一配置共享遍历历史验收的39.07%收益来自12 permutations及不同容量，见 [Shared repair validation](/root/tlaplus-gpu/docs/performance/Unified_GPU_Shared_Fingerprint_Repair_Validation.md:7)，7–22、58–68 行；不能作为此 MCno/当前 pair 的预期收益。

**[合理推测，尚未验证]** 状态结构增长会放大重复语义比较与 rank selection，可能解释单位候选成本增长。它是第一调查/优化候选，不是已经量出独立占比的主因。

**[合理推测，尚未验证；后续局部优化候选]** 若观测证明此项主导，优先研究减少同一次 identity 内重复顺序扫描的通用方法。保持原语义顺序、FP64/digest 字节流、ModelValue token、表示等价及错误行为；不引入跨状态不受控缓存、不换身份算法。本阶段不设计落地 patch。

### 优先级2：通用 Next/IR 枚举求值及值构造

**[已由代码确认]** relation/nested/flat 后继路径在同一个源线程执行枚举、guard/assignment、IR 求值；递归 evaluator 有 call/frame/thunk/local 工作，值构造经 heapTop 原子预留并写对象，未改变变量可沿用旧 root。GPU 性质检查也在同一 generation kernel 中，不能全部算作 Next。

代码证据：[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6379)，genericResidentStepRelation/Kernel 6379–6683；gpuTlaEvalExprRef 3529–3537，gpuTlaEvalIrDevice/CallsDevice 3418–3440，gpuTlaAllocWords/Alloc* 2473–2537；[GPUCheckedTlaEvalBody.cuh](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTlaEvalBody.cuh:3)，共享 evaluator 模板/调用 3–145、LOAD 160–176、Tuple 528–543。

**[已由日志确认]** 历史MCno第13层同库三个 source 段32,768/32,768/2,078的融合时间约30.134/31.903/10.114秒，见 [设备报告](/root/tlaplus-gpu/docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:119)，119–143行。少源段仍有明显耗时，提示逐源工作差异/尾部值得调查；它没有把原因定位到IR，不能据此计算IR百分比。

**[合理推测，尚未验证]** 随层数增长的复杂值、求值路径和每源工作长尾可能增大单位成本。资源压力、allocator、比较或 call-local-copy 的实际占比未知。优先做通用 IR/构造归因，若确认热点再研究局部重复求值/复制；不做 MultiPaxos 特化、不跳过候选检查、不变更求值错误语义。

**[合理推测，尚未验证]** 选择上述两个模块是基于历史 fused 热点与当前源码机制的“优先调查次序”。Visited 为并行观测项，serialization/compaction 为下一归因层；它们都未被排除。新的独占观测若显示 visited 或 compaction 更大，应依证据重排，而不是坚持当前推测。

## 5．最少性能计时点：一套父子账本

**[合理推测，尚未验证；设计方案，未实施]** 不拆融合 kernel，不新增同步，不改 batch/segment。完整插点及位置见 A第6节、B第8节、C第6节。

| 最少新增/复用区间 | 目标 | 所属账本 |
|---|---|---|
| 复用 Java native/check/layer wall | 保留可比父边界 | host inclusive |
| T1 H2D；T2 输入D2D | 区分真实数据移动与等待 | 各自 stream events |
| T3 融合 generation | 复用源码 FusedTimer 边界；先证明加载库包含该实现 | compute events，父区间 |
| T4 每次 compaction attempt；成功chunk的Pack子段 | attempt止于Map，Pack在attempt之外，二者为兄弟区间；分成功/失败重试，避免share只计成功的盲区 | compute events |
| T5 accepted payload D2H | 放在 copy stream 依赖后；复用排空点读数 | copy events |
| H1/H2/H3 | JNI acquire/pinned memcpy；pinned→vector；返回Java数组构造 | host wall，互斥子区间 |
| 同一批 sampled source 六桶+remainder | Next self、IR/检查求值、symmetry、identity pair、visited、accepted staging | lane-local cycles，非整kernel秒 |

**[合理推测，尚未验证；设计方案，未实施]** 第一模块最低需要 identity pair 周期、set/function/record比较/扫描次数、arity/depth 分布；第二模块最低需要 Next-self 与顶层IR周期、候选/失败guard/cursor终止次数、分配请求/words。GPU property/invariant IR 归入求值桶并带上下文，不再与 Next inclusive 重复相加。已有 Nano inclusive observer 不能直接相加当独占结果。

**[合理推测，尚未验证；设计方案，未实施]** visited 不加逐probe时钟：复用现有原子返回值统计不同槽探测、RESERVED重试、CAS三类结果与hit/new；只在整个helper外计抽样周期，认领到publish窗口不插观测。序列化最低只补 descriptor/launch/chunk/retry 数与 host/DMA/compaction 区间，不先增加全对象跟踪。

**[已由代码确认]** 历史 tools/gpu_profile observer 是隔离源码变换工具，不是当前 runtime 的现成开关；其prepare/launch绑定旧manifest和1024字样，不能直接运行来宣称覆盖本树。见 [build_segment_experiments.py](/root/tlaplus-gpu/tools/gpu_profile/build_segment_experiments.py:40)，函数 compaction/observe_cuda/observe_java/prepare 40–136、139–225；[SegmentTimeline.h](/root/tlaplus-gpu/tools/gpu_profile/SegmentTimeline.h:46)，EventSpan/Record/Payload 46–153。仅参考其在既有 fence 后读取 timing event 的方式，本轮未执行。

**[合理推测，尚未验证；核算规则]** host 父账、device活动账、抽样周期账分别闭合：
- layer = native + CPU edge + accepted check + drain + commit + other；保留残差，不把GPU时间再加进去。
- 各 stream service sums 及重叠区间并集分别报告；sync是剩余等待，不是额外工作。
- 六桶周期之和只与同一个抽样源线程总周期核对；递归同owner只记一次，提前返回也恢复归属。
- device cycles不能求和换算成kernel秒，不能按其占比直接分摊历史深层wall。
- 失败层、丢记录、event错误、缓冲溢出要显式标无效，不许默默丢掉后只报告成功样本。

## 6．推荐后续顺序与决策门槛

**[合理推测，尚未验证；后续计划，未实施]**

1. **先建立可复核产物来源。** 固定本任务四参数和其余实验条件，记录所有源码/产物/加载库摘要及命令、GPU、日志范围，明确旧库和当前源码区别。本次不构建或重放。
2. **补父区间和最少计数。** 使用上述events/host边界，按layer/descriptor/launch/chunk关联；验证新增观测没有增加fence，并记录观测开销。只有后续明确授权后才实施有界测量，不自行启动深层长跑。
3. **用同一采样设计拆融合内核。** 先identity与Next/IR，再配visited probe/RESERVED分类；包含失败guard、无候选源、长尾和输出重试，不以浅层代深层。
4. **按证据做单模块局部修改。** 首选identity有序遍历，随后Next/IR；若观测推翻优先级则重排。只改变通用实现成本，不改身份、性质、容量、算法边界。
5. **先语义/失败路径验收再谈加速。** 同源普通版验证后，使用同一固定参数的可比统计；不能把诊断版时间、不同模型/性质/identity或不同深度作正式加速比。完整MultiPaxos与全GPU结论保持历史限制。

**[当前无法确定]** 未取得16–18层独立活动与抽样证据前，不承诺收益幅度、不会给出某模块“占xx%”或预计提速倍数。

## 7．TLC 语义与正确性风险

**[已由代码确认]** 性质先于visited、ID发布与accepted staging、层成功后提交/失败拒绝前进的实现边界位于 native TU genericCheckedStageExplicitEdge，[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6097)，6097–6202；semanticFindOrInsertFingerprintLayout 5200–5230；Java GpuTlaCheckedFrontier.stepGpuSegmented 615–648，以及 GpuCheckedAutoFrontier.step/failActive 195–211。以下是必须保持的约束。

| 模块／变动 | 风险与后续验收要求 |
|---|---|
| 有序结构遍历 | **[合理推测，尚未验证]** 错误排序/去重会让等值表示拆分或不同状态合并。需覆盖集合排列、重复项、函数/tuple/record表示等价、嵌套值、ModelValue token、字符串；核对TLC语义与原FP64/digest输出，不能只比状态数 |
| Next/IR局部提速 | **[合理推测，尚未验证]** 漏/多候选、guard/UNCHANGED/EXCEPT/递归绑定错误、错误状态被吞。需要候选多重集/动作、成功和失败路径oracle；保留deadlock和性质检查先后 |
| visited观测 | **[合理推测，尚未验证]** 插桩拖长RESERVED、改变调度/寄存器；不能据诊断版判生产竞争。不得改pair比较/发布fence/ID分配，ID只要求单次运行内一致，不要求跨运行编号相同 |
| 值图压缩／传输 | **[合理推测，尚未验证]** prefix重定位错误、失效offset、复用槽过早、CPU返回前释放、retry统计漏报。需值图可达性/引用、异步所有权、容量失败、JNI异常传播；不把共享表offset当语义identity |
| layer事务/失败处理 | **[已由日志确认]** 既有报告记载其冻结产物修复了FAILED后仍前进、空终层重复提交、digest/CSR未初始化；本轮未重验原始验收日志。参见 [Shared repair validation](/root/tlaplus-gpu/docs/performance/Unified_GPU_Shared_Fingerprint_Repair_Validation.md:76)，76–103、118–143行及ownership说明。不得为了性能取消fail-stop、初始化或commit检查 |
| 身份证明边界 | **[已由代码确认]** visited命中不做结构复核（C4）；**[已由日志确认]** pair collision仍是已知合并边界，full MultiPaxos GPU保持NO-GO（C第5节）。统计和有限回归都不能升格为语义相等证明 |

## 8．本轮完成边界

**[已由代码确认]** 已交付四份新的research报告，代码证据分别包含文件/类或native函数/行范围。仅创建这些报告；未覆盖既有研究报告、日志、源码、配置或脚本，未暂存/提交Git，未上传，未运行模型或修改任何实验参数。最终工作区保护复核以原有tracked差异摘要、既有modified/untracked文件摘要和HEAD/branch一致为准。

**[已由代码确认]** 交付复核：原有127个modified/untracked文件的逐文件SHA256全部一致；tracked diff --binary摘要、HEAD、分支和历史18层原日志摘要与第1节一致。新增未跟踪文件仅上述四份research报告。报告内101个本地链接的目标及起始行检查通过，代码块闭合且无行尾空白；本轮没有运行构建、单元测试或模型性能测试。
