# GPU-TLC 深层 BFS：C．GPU Visited 性能诊断

日期：2026-11-16。只读审计；本报告仅设计观测，不修改 visited 身份规则、表结构、容量、原子操作或发布协议。默认 fp64-digest 不切换为实验 identity。

## 1．结论与正确性边界

- **[已由代码确认 C3,C4]** unified semantic visited 是按 FP64 混合哈希起始、线性探测的分页数组；默认槽保存 FP64、digest 和 stable ID。命中处只比较 identity，没有完整状态结构比较。
- **[已由代码确认 C4]** slot ID=0 表示空、-1 表示 RESERVED、正值表示已发布。RESERVED 会重复检查同一槽，probe 不前进；低负载率不能据此排除等待或竞争。
- **[已由代码确认 C8]** 当前普通 stats 没有 probe、CAS outcome、RESERVED retry 或 visited 时间。现有 concurrent/full 检查不是运行时性能计数。
- **[当前无法确定]** 第16–18层 visited 的实际耗时、探测分布、热点和原子竞争占比未知；也不能凭结构复杂就认定它已经是主瓶颈。
- **[已由日志确认]** 既有正确性审计将 pair collision 列为已知合并边界，有限门槛通过不等于结构精确性或完整 MultiPaxos 正确性证明，见第5节。本次不改变该结论。

## 2．代码证据索引

**[已由代码确认]** 后文 C 编号对应当前源码的绝对路径、类/函数及行范围。native TU 表示 CUDA 文件中自由函数。

| 编号 | 文件、行范围 | 类／函数 |
|---|---|---|
| C1 | [ModelChecker.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/ModelChecker.java:1142)，1142–1191；[GpuCheckedAutoFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedAutoFrontier.java:164)，164–168、195–211 | runTLCGPUCheckedAuto；initializeUnified(null FPSet)、step |
| C2 | [GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:549)，549–651；[GpuCheckedNativeBackend.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedNativeBackend.java:179)，179–191；[GPUCheckedKernel.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedKernel.java:73)，73–84；[GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:10432)，10432–10594 | Java stepGpuSegmented→backend 分派→native 声明→JNI genericFrontierRunGpuSegment |
| C3 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5157)，5157–5171、4793–4798、4826–4878 | semanticVisitedKey/Digest/IdSlot；initializeSemanticRuntime 分页存储与初始化 |
| C4 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5173)，5173–5251 | semanticFindFingerprintLayout、semanticFindOrInsertFingerprintLayout、semanticFind[OrInsert]Fingerprint |
| C5 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5424)，5424–5482 | checkedStateFingerprint[32]、checkedFind[OrInsert]Fingerprint 分派 |
| C6 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6097)，6097–6202、6379–6683、9907–10429 | genericCheckedStageExplicitEdge；genericResidentStepRelation/Kernel；gpuSegmentProcessInput |
| C7 | [GpuCheckedIdentity.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedIdentity.java:6)，6–37 | enum GpuCheckedIdentity.configured / validate，默认与实验模式约束 |
| C8 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:11241)，11241–11302、4260–4293；[GpuVisitedLayoutChecks.java](/root/tlaplus-gpu/tools/GpuVisitedLayoutChecks.java:51)，51–89 | native stats/counters；GpuVisitedLayoutChecks 的并发、满表检查 |
| C9 | [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2267)，2267–2303、2198–2264；[GpuTlaCheckedFrontier.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:636)，636–648 | canonical/pair identity；层提交和计时 |

## 3．真实调用链及 lookup/insert 算法

**[已由代码确认 C1,C2,C5,C6]** 本次关注的调用链为：

```text
ModelChecker.runTLCGPUCheckedAuto
 → GpuCheckedAutoFrontier.step
 → GpuTlaCheckedFrontier.stepGpuSegmented
 → GpuCheckedNativeBackend.genericFrontierRunGpuSegment
 → GPUCheckedKernel native / JNI genericFrontierRunGpuSegment
 → gpuSegmentProcessInput → genericResidentStepKernel
 → genericCheckedStageExplicitEdge
     GPU properties / invariants
     checkedStateFingerprint(nextRoots)
     optional edge capture: source identity / checkedFindFingerprint
     checkedFindOrInsertFingerprint(target FP64, digest)
 → semanticFind[OrInsert]Fingerprint → *Layout<HasDigest>
 → 新 identity 才写 accepted roots/count
```

**[已由代码确认 C1,C6]** unified 初始化没有 CPU FPSet 对每个候选做结构相等复核；accepted checker 是性质检查。完整 edge 路径可能产生 source lookup；不能把它和 target insertion 混计。MCno 历史没有捕获 edge，不凭该条件分支推断它支付了每候选 source lookup 成本。

### 3.1 查询

**[已由代码确认 C3,C4]** semanticFindFingerprintLayout 的顺序：

1. key=FP64，hash=gpuTlaMix64(key)，不把 digest 混入起始槽。
2. slot=(hash+probe)&(capacity−1)，通过页目录取得对应 key/digest/ID 地址。
3. atomicAdd(idSlot,0) 读取 ID：0 则 not-found；正值才原子读取 key，key 相同才按 HasDigest 需要读取/比较 digest。
4. 正值 identity 不匹配则 probe++；-1 不增加 probe，重复该槽。
5. 探完 capacity 个槽仍无匹配返回 -1。

**[已由代码确认 C4]** probe 上限约束的是换槽次数，不是 RESERVED 重试总次数。因此“capacity 有界”不能写成“查询循环总迭代严格不超过 capacity”。

### 3.2 插入、原子操作与 stable ID

**[已由代码确认 C4]** semanticFindOrInsertFingerprintLayout 在每槽执行 atomicCAS(idSlot,0,-1)：

| CAS 返回值 | 现有动作 | 性能统计应如何解释 |
|---|---|---|
| 0 | 获得槽；atomicAdd(nextStableId,1)+1 分配 ID；atomicExch 写 FP64/digest；threadfence；atomicExch 发布正 ID | 新 identity，不是完整语义相等判定；含全局 ID 分配原子 |
| >0 | 原子读 key，必要时读 digest；相等则返回已有 ID，否则 probe++ | 包含正常重复命中和占用槽不匹配，不能统称竞争失败 |
| -1 | 本轮不换槽，重复检查 | RESERVED 等待/重试，与哈希换槽探测分开计数 |

**[已由代码确认 C4,C6]** stable ID 是正整数发布/引用标识，不是第三个 fingerprint，也不证明语义相等。仅成功认领空槽才分配新 ID；已有 identity 返回旧 ID，inserted=false。插入路径满表或非法 normalized digest 输入设置 overflow；lookup 的空槽/全表未找到、非法 normalized digest 可只返回-1，不设置 overflow。上层必须区分 caller 与返回结果，不能将所有-1当成满表。后续 accepted staging 的 nextPos/stateCount 原子与 nextStableId 原子属于不同模块，诊断中应分开。

**[已由代码确认 C7,C5]** 当前默认模式是 fp64-digest；legacy64 和 normalized64 是显式实验分支。mode2 的 Layout<false> 不读取 digest，要求传入 digest=0；mode1 identity 计算 digest=0 但仍沿 HasDigest 表分派。本文不以某个实验分支替代默认实现，也不建议关闭 digest 或改变身份模式以获得速度。

**[已由代码确认 C3,C4]** 当前 mode2 初始化不分配 digest 页，默认模式仍分配并初始化；这只是区分当前源码分支与历史版本，不是本任务的容量/布局优化建议。**[已由代码确认 C4]** probe 上界约束不同槽遍历，不能约束 RESERVED 同槽重试次数；本次不加超时或改重试。

**[合理推测，尚未验证]** 全局 nextStableId、同一热门 identity、起始槽聚集、分页间接寻址、原子读和 RESERVED 发布等待均可能影响性能；这些是源码提示的候选机制，不是已经观测的瓶颈。

## 4．现有日志能与不能说明什么

**[已由日志确认]** [第18层原日志](/data/multipaxos-gpu-highmem.v0EtZo/run.log:66)，66–67 行：distinct=11,865,925、acceptedStates=11,865,924、generated=38,465,964；既有资源记录 visited capacity=134,217,728，见 [历史分析](/root/tlaplus-gpu/docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:33)，33–38 行。按该记录计算装载率约8.84%；该值不是 probe 或竞争测量。

**[已由代码确认 C8]** 普通 stats 只有 generated/distinct/overflow/status、heap/GC、传输/share/edge 等，没有 visited hit/miss、FP 匹配后 digest 不同、探测长度、RESERVED、CAS 分类或 ID 分配等待。GpuVisitedLayoutChecks 的并发/满表 finite fixture 检查返回与终止行为，不是 MCno 动态竞争分布。

**[当前无法确定]** generated−新增 distinct 不能直接当 visited 查询次数、精确重复率或哈希碰撞次数：候选先经检查，另有 source/initial/stutter 条件调用，历史身份边界也未证明结构精确；需按实际 helper 入口/返回计数。其他 GPU backend 文档里的“sampled probe”不能当作此 semantic visited 已有生产统计。

**[合理推测，尚未验证]** 深层非新增候选增多可能改变 hit/new 比例和原子访存形态；低装载率不约束同 key 并发、极端聚集、长尾或发布等待。也不能反过来根据 duplicate 多就认定原子争用占主导。

## 5．必须继承的正确性结论

**[当前无法确定]** 本节继承既有验收报告结论，仅限报告冻结产物；本轮未逐一重验其原始验收日志或在当前工作树重跑测试。下表“已由日志确认”指既有报告记录的验收结果，不是本轮新验收。

| 证据 | 已存在的结论与本任务边界 |
|---|---|
| [Shared repair validation](/root/tlaplus-gpu/docs/performance/Unified_GPU_Shared_Fingerprint_Repair_Validation.md:7)，7–22、76–103、118–143 | **[已由日志确认]** 既有报告记载：有限 gates 通过；pair collision 是已知合并边界，full MultiPaxos GPU 仍 NO-GO。ModelValue FP64 token 修复、digest 初始化、失败/终态提交不能回退 |
| [Legacy64 experiment](/root/tlaplus-gpu/docs/performance/Unified_GPU_Legacy64_Identity_Experiment.md:6)，6–10 | **[已由日志确认]** 9对 TLC 等值表示中6对被 legacy64 拆分，未推广，未取得要求的 MCno 性能验收 |
| [Normalized64 experiment](/root/tlaplus-gpu/docs/performance/Unified_GPU_Normalized64_Experiment.md:218)，218–220 | **[已由日志确认]** 强制同 key 的语义不同状态合并，展示单64位碰撞失效边界，不是语义正确性 |
| [NoDigest experiment](/root/tlaplus-gpu/docs/performance/Unified_GPU_Normalized64_NoDigest_Experiment.md:315)，315–333 | **[已由日志确认]** 实验/NOT_VALIDATED 边界保留，不提供默认模式提速的授权或证明 |

**[已由代码确认 C4,C9]** identity 命中没有结构比较，即便 FP64 和 digest 都相同，也只能称“按当前 identity 匹配”；不能称“已经证明语义相等”。统计中的 primary-match/digest-mismatch 也不证明语义不同，可能涉及表示/identity 缺陷。对碰撞或相等性有疑问应沿独立 oracle 审查，不以观测计数改身份算法。

## 6．最少新增指标：复用既有原子结果

**[合理推测，尚未验证；设计方案，未实施]** 在 A 的 sampled VISITED 区间中，按与哈希值/结果无关的 source ordinal 抽样。抽样线程私有累计，helper 返回后统一写记录，原有 fence 后读取。最低指标如下：

| 组 | 指标／分母 | 识别的问题 |
|---|---|---|
| 调用及结果 | lookup/insert 分开；initial/source/target/stutter caller 分类；hit/new/empty-not-found/probe-exhausted/invalid/error | 工作量与阶段归属 |
| 换槽探测 | slots examined、nonmatching-positive 跳槽数；均值/p50/p95/p99/max | 常规长链；0基 probe 与检查槽数不可混用 |
| 同槽重试 | reservedRetries、含 RESERVED 的调用数、max retries，结果分类 | 发布等待；不能计成新的槽 |
| 插入 CAS | 返回0/-1/>0 各次数；>0再分 identity-hit/nonmatch | 正常已占槽 vs RESERVED；CAS 操作次数不是竞争失败次数 |
| key/digest | 已有 key read 的 match/nonmatch；key match 后已执行的 digest match/mismatch 数 | 各种 identity 情况；不新增探测性读取或结构比较 |
| ID 分配 | 新增 ID 次数、成功 inserted 数及层内一致性；只按整个 helper 的 new 分支结果归类计时，不单计 allocator | 确认新 identity 工作量，不能单独量出 nextStableId 竞争 |
| 时间 | helper inclusive cycles/lookup、cycles/insert，按 hit/new/retry 分类 | 分摊线索，属于 A 的 VISITED 子项 |

**[合理推测，尚未验证；设计约束，未实施]** 明确定义：每次循环增加 loopIterations；读取/CAS返回-1增加 reservedRetries；返回正ID且identity不匹配增加 advanceCount；其他非RESERVED终止（hit/new/空槽）增加 terminalCount。于是 loopIterations=advanceCount+terminalCount+reservedRetries，slotsExamined=advanceCount+terminalCount；满表耗尽时 terminalCount=0、slotsExamined=capacity。RESERVED只增加重试，不新增槽；拒绝进入helper的非法输入这些计数为0。直方图采用每lane本地小桶或保存样本后主机汇总，不在每probe做全局atomicAdd。最小版不为每probe或每次ID原子读clock64，也不在认领槽后、正ID发布前插入任何观测写入或时钟；已有原子返回值在helper返回后统一记录，不刻意拉长发布临界窗口。

**[合理推测，尚未验证；设计约束，未实施]** 不改 atomicCAS/atomicAdd/atomicExch、threadfence、重试进度、ID分配顺序、表页布局、digest比较或 overflow 行为；不加超时/退避/自旋改写。采样仍会改变调度与寄存器压力，结果只能说明诊断版；应记录样本量、覆盖层段、错误/溢出和观测开销，不能由样本计数直接给生产端到端提速。

## 7．如何判读并决定下一步

**[合理推测，尚未验证；诊断规则]**

- 探测短而 RESERVED 尾部长：优先审查发布等待与同 key 并发机制；不据此修改协议，本阶段只保存证据。
- 换槽长而 RESERVED 少：审查 key 起始槽分布和内存行为；不扩大容量、不重写 hash。
- 新增分支周期偏高：需区分 ID 分配、首次槽访问和发布成本，不能只据 CAS 数判 allocator 竞争。
- helper 周期占比小：将后续优化资源放到 A 的 identity walk 或 Next/IR；仍保留 visited 正确性边界。
- helper 周期大但计数解释不足：先补支持 P100 的 cache/atomic/stall 活动证据；不修改身份模式来“验证”假设。

**[当前无法确定]** 当前无法对这些分支给出命中概率、提速预测或深层百分比。所有后续局部优化需要另行取得实现授权和正确性验证，本阶段只交付观测设计。
