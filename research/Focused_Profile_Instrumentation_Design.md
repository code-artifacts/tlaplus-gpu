# 隔离埋点设计与实施前风险检查

日期：2026-11-16。此设计在编写/编译埋点之前建立；A、B 审计见同目录对应报告。设计项均标为**合理假设（拟实施）**，执行情况由最终报告区分，不能把设计字段当成已有结果。

## 文件与修改边界

| 新文件/隔离副本 | 目的与位置 | 风险控制 |
|---|---|---|
| `tools/gpu_profile/FocusedFusedProfile.cuh` | 默认关闭的采样计数/owner cycles，host 统一输出 | 一块只采一个 lane；不使用共享全局热原子；选中 lane 独占块内上下文 |
| `tools/gpu_profile/prepare_focused_profile.py` | 冻结源码/产物/工作区；锚点唯一性检查；只改证据目录的 CU/include 副本并编译 | 不写生产文件；不调用已有 launch 实验；不调整四个参数及容量 |
| `tools/gpu_profile/run_focused_profile.py` | 有时限的隔离加载、off/on/off 验证与 sanitizer | 不启动完整 MultiPaxos；单独 java.library.path 和临时目录 |
| 证据目录内 CU/evaluator | 独立宏 `TLC_FOCUSED_PROFILE`；采样 RAII 与纯计数 hook | 原逻辑、分支、原子结果及返回值不变；宏0时 hook 消失 |

生产 Java/CUDA/C++、模型/配置/实验脚本、旧报告、Git index/HEAD 均不修改。新工具脚本不是旧实验脚本的覆盖。保存初始 status、dirty patch、文件哈希及源码快照后才生成隔离副本。

## 两个开关与样本定义

- 编译开关默认0；编译0产物消除全部 hook。编译1仍由 `TLC_FOCUSED_PROFILE=1` 显式开启，环境变量缺省为关。
- 每块采一个 lane，phase 由独立观测变量选择；记录 descriptor、source ordinal、block/lane、样本数量。不能把这些线程说成随机全体样本；相同 phase 会有系统性偏差。
- selected lane 自己初始化并独占 shared context，不需要 `__syncthreads`。其他 lane 不读写该 context。
- 每 source 完成写一次独立输出 record；descriptor 统一回收，禁止每候选 printf。新统计缓冲区是观测开销，必须报告大小。

## 最少可实施计数

| 区域 | 字段与口径 |
|---|---|
| Identity | checkedStateFingerprint calls；pair node visits，按 tag/depth 分桶；semanticCompare 次数；SetNext/Cardinality/FunctionPair/RecordPair 的实际循环扫描次数。共享 pair 同时产生 FP/digest，不能把两者记成两次语义遍历 |
| Next/IR | IR 动态 opcode 次数按当前 owner 区分；source candidate 数；branch 次数；allocator calls/requested words 按 owner。失败 reservation 含在 requested，不伪称 successful writes |
| Visited | find/insert calls；loop iterations；RESERVED observed/retries；正槽或空槽 observations；advance/conflict；new/existing/miss；stable-ID allocations；per-call probe 与 retry 直方图及最大值 |

Visited 仅使用已有 atomic 返回值累加线程局部变量；分类 hook 放在原 if/else 全部执行完之后，尤其在成功 publish 之后。无新增 table read、CAS、fence 或身份比较。直方图若对数桶，只报告分位数区间，不能当作精确P99。

## 内部周期与外部时间账本

owner 分为 Identity、Visited、GPU checks、remainder。source 启动时 owner=remainder；RAII 在区域切换时记 `clock64` 差值并保存原 owner，返回恢复。周期桶互斥，但仍包括 warp 调度、访存等待和采样本身；不同 lane 的周期不能相加换算 kernel seconds。remainder 包括 Next、候选枚举/构造与 staging 等未单列工作，绝不直接命名为纯 Next 时间。

IR 可能在 VIEW/检查/Identity 中运行，按 owner 分离。结构比较的 helper 同样按上下文分类，避免把 IR 比较误计 Identity。排序准备/排序执行/FP字节/digest字节的细计时暂列第二级；过密 clock 会严重扰动，先计次数再决定是否增加。

外部账本：

1. generation CUDA event 包住原 launches；仅在已有 fence 后取值。
2. 可复用已有隔离 SegmentTimeline 的 compaction 六子阶段、失败attempt及payload事件；成功/失败不重复累加母子项。
3. H2D input-ready 与 D2D 区间需各自独立 event，并在原依赖完成后查询；未实现则明确缺失。D2H payload 不包括全部控制copy/JNI数组构造。
4. 主机 Native/JNI、accepted checks、层 wall 为包含关系；不从 layer 里机械减去并发 stream event 总和声称 residual=CPU。
5. 内部采样回收会扩大 native wall；off/on 同负载交错重复，仅估计扰动，不能据单次 off/on 宣称零开销。

## 实施门槛与风险

- **源码确认（设计审查）：**生产与当前源码不一致，必须先验证冻结基线源码与 JAR/SO 对应关系；新产物单独 load 记录实际路径。
- **合理假设：**shared context、新增寄存器和静态记录会改变资源/调度；即使无额外全局同步也会影响 RESERVED 遇见次数和稳定 ID 的具体编号顺序。故不能要求并发运行数字ID逐位相同来替代 state↔ID 一一对应检查。
- **合理假设：**用稀疏 lane 降开销可能漏热点/长尾；phase重采和全量小模型校验后才扩大窗口。
- **源码确认（验收规则）：**完整候选多重集、FP/digest、accepted、ID映射与分类、失败/性质/sanitizer 分别检查。未执行项写未执行，不以最终 distinct 数替代。
- **实验确认（执行后更新）：**PTXAS O0诊断库已编译并通过下述报告列出的有界测试；正常O3与编译0构建未在预算内完成。**尚未确认：**低扰动资格和真正深层归因，不能由小模型正确性测试代替。

## 单独的正确性 trace（实施前补充）

**合理假设（拟实施）：**新增 `tools/gpu_profile/prepare_focused_trace.py` 与 `FocusedTraceOracle.java`，只在证据目录生成独立trace产物。trace在原publish之后记录完整候选roots、FP/digest、ID/inserted，descriptor记录完整输入roots/heap；增加观测原子和复制，明确只用于正确性。Java用CPU独立枚举每source所有action的候选多重集，逐记录核FP、值↔ID双射与new/existing，跨off/on比较相同target的digest。trace不能用于周期/竞争/低开销结论，也不保存足以重放原深层的完整visited历史。

## 编译限制与诊断构建补充

**实验确认：**首版inline统计600秒超时，noinline统计O3构建900秒超时；日志和隔离源保留。不可据此声称runtime开销高低。**合理假设（实施选择）：**在同一源码副本另构建 `-Xptxas=-v,-O0` 的diagnostic / trace-diagnostic，用于字段与语义验收；保留nvcc O3及sm_60，明确PTXAS优化等级不同。不用该版本的周期/event与生产O3比较，不将它作为深层性能结论。四个模型运行参数和算法不变。

**源码确认（原型限制）：**runtime关闭仍可能有设备函数call及enabled判断，编译开启版也占shared资源；只有编译0会删除全部hook。sample为块内固定一个lane，详细计数可能拖慢同warp/block，影响调度和RESERVED遇见次数。因此当前产物首先是可验证原型，低开销资格需另行门槛，不在报告中默认授予。

**源码确认（未通过的测量实现门槛）：**当前原型首次reset还有统计buffer `cudaMalloc`，emit在已有compute fence之后用同步D2H复制采样记录。虽然没有新增`cudaDeviceSynchronize`或block barrier，但分配/默认stream复制可能隐式串行化其他stream。因此它尚不满足“无额外全局同步影响”的严格要求，不能作为正式低扰动测量方案使用。后续正式实现应在初始化窗口分配统计设备/pinnedhost区，在已有control-fence之前同compute stream排入采样D2H，并在该原有fence后仅做host汇总；所有enqueue/error也纳入账本。当前只做有界字段/正确性诊断，不从该原型获得深层成本排名。
