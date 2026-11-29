# 实测热点对应的单机制优化方案

日期：2026-11-17。依据 `/root/tlaplus-gpu/research/Bounded_Complex_Proxy_Attribution_20261117.md` 与 `/data/tmp/tlc-bounded-attribution-20261117.zjspzh7m/bounded-analysis-v2.json`。本报告只设计后续候选，不修改生产算法、配置或容量。

## 优先判断

**实验确认：**在已通过完整accepted值核对的15-source复杂值代理中，Identity有83.216%～83.237%的明确来源PC样本，token查找有69.310%～69.412%的PC样本；这些不是wall比例，也不保证当前MCno第16～18层具有相同比重。

**合理假设：**最有证据支持的下一项候选是减少Identity的record字段token重复查找；第二项是复用同一语义遍历中的有序集合/字段枚举结果。分别独立实验，先验证单项，不同时改Next解释器或Visited。不能用“采样占69%”计算Amdahl倍数或承诺总加速。

## 优先级一：字段token查找复用

**源码确认：**`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`（CUDA自由函数）：`semanticRecordPair:1840–1874` 为每个rank对每个字段调用 `semanticStringToken:1646–1651`，后者调用 `semanticStringIndex:1633–1643` 做二分查找；`semanticCompare:2025–2045` 与 `semanticValueFingerprintPair:2250–2260` 再反复索取record pair。本轮实际热点调用链包含这些精确位置，recordPair inclusive样本约78%。

**合理假设（最小候选）：**在一次record遍历有效期内，先为每个字段解析一次原TLC token，在后续rank选择中复用token。优先保持原rank选择、比较器、FP/digest walker、heap布局和fallback逻辑；先不变更排序算法，不新增候选状态，也不改变Visited身份判定。scratch必须有显式界限，超出界限走原路径，不能截断字段或返回错误结果。

**源码确认（工作量推导）：**成功完整枚举n字段时，现有pair内token查找为 `n²(n+1)/2`；n=6为126次。一次解析每字段的设计目标是将这部分查找降为6次，而不是把全系统变快21倍；名字fingerprinting等其他查找仍在。不能称该候选已经实现或测得该次数。

**合理假设（生命周期要求）：**首版限制在一次只读调用/遍历范围，避免跨segment缓存offset。若以后扩大到record schema缓存，键必须校验完整字段ID序列、arity及字符串注册表epoch，命中不能仅凭hash；unknown ID保留原失败路径。禁止未验证便改共享heap ABI或把ID大小当token大小。

**源码确认（顺序风险）：**`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java`，类 `CheckedValueEncoder`，`semanticStringTable:522–545` 按stableID排序查找表，但token取 `UniqueString.getTok()`。两个顺序不可混用。`GPUCheckedTla.cu:4728–4755,4813–4820,4919–4948` 分配/释放/发布注册表；跨初始化缓存必须失效。

**合理假设（资源风险）：**当前O3 fused kernel为255 registers/thread；新增每lane数组可能增加local memory、递归栈和spill。先以小而有界的scratch验证资源，不能通过扩大launch/stack/heap来隐藏退化。若减少查找却增加Native/fused wall，候选回退。

## 优先级二：语义有序枚举复用

**源码确认：**同一CU的 `semanticSetCardinality:1735–1764` 用完整compare去重；`semanticSetNext:1695–1733` 每取下一个元素扫描整个集合；`semanticValueFingerprintPair:2220–2236` 先取基数再逐元素取next。`semanticCompare:1918–1952,2025–2045` 遇到nested集合/记录继续重复上述工作。实际PC调用链外层明确包含pair的2230/2223行，所以不只是静态复杂度猜测。

**合理假设（第二个独立候选）：**在一次Identity只读遍历中构造或复用与既有比较器完全一致的有序、去重引用视图；先复用rank/iterator状态，再考虑局部排序。保留原heap、原元素值、原共享FP/digest遍历、原比较结果及所有error/fallback。不能通过跳过语义比较、取消digest或使用offset顺序消除成本。

**合理假设（边界）：**第一版仅改Identity调用点，避免把新的迭代顺序传播到IR CHOOSE/SetToSeq。`GPUCheckedTla.cu` 的 `gpuTlaChooseOffset:3185–3202` 也使用semanticSetNext；若改变公共helper实现，必须额外证明CHOOSE的确定性和TLC对应行为。集合中的数学重复、不同表示的等值函数、empty record/tuple/function、interval与枚举集均要保留现有语义。

**尚未确认：**没有实测候选收益，也未测得深层每候选compare、token查找或IR指令计数。不能凭低visited负载率将Visited从后续诊断删除，也不能把所有shared helper样本都归Identity。

## 最少观测点

以下是**合理假设（后续观测设计）**；本轮没有新增这些CUDA埋点。

| 位置 | 最小指标 | 口径与避免重复计算 |
|---|---|---|
| 保留现有fused event及Java JNI segment wall | generation interval、Native wall、CPU accepted checks | CUDA event包含于Native，不能相加；继续单列初始化及首descriptor |
| `checkedStateFingerprint` 外围，身份函数入口/返回 | 稀疏样本的最外层Identity inclusive cycles与source/candidate标签 | 不在每层递归累计inclusive时间；不把lane cycles当kernel wall百分比 |
| Identity-owned token/record/set helper | string lookup次数、二分迭代数、record ranks/fields、set扫描/compare次数与深度 | 先count-only；caller归属明确，helper工作计数不再次加到Identity时间上 |
| IR evaluator入口/返回 | 按Next、性质检查、VIEW上下文分开的指令/分配次数及words | remainder包括staging等，不能直接命名为Next |
| Visited外围与安全观察点 | probe直方图、RESERVED观察/外层重试、new/existing、stableID分配计数 | 不在claim→publish内加统计，不改变fence/原子次序；没有采到不能填零 |

**源码确认：**既有Java计时在 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java`，类 `GpuTlaCheckedFrontier`，`stepGpuSegmented:549–650`；JNI segment调用在568–573行。既有fused事件见CU `gpuSegmentProcessInput:10105–10190,10210–10230`，覆盖范围与Native不同。额外区域计时若无法低扰动编译/回收则记 `NOT_RUN`，不能用PC样本代替分区秒数。

## 验收与停止条件

**合理假设（下一轮事先冻结）：**一个候选只实现一项机制，在证据目录保存源码diff、ABI、源码/JAR/SO哈希、相同nvcc/PTXAS O3参数、运行关闭模式和完整命令。固定四参数32768/32768/1048576/32768，不修改heap/hash/launch。正式编译必须成功，不用O0替代；构建预算在开始前明确，超时就停止，不从编译困难推导运行瓶颈。

**合理假设（正确性门槛）：**先跑record字段乱序/同token注册表、nested集合与重复元素、函数/记录/tuple/interval、空值边界、Unicode字符串、symmetry/VIEW及CHOOSE受影响的回归。必须比较完整候选及accepted值、FP/digest开关一致性、state↔ID映射、new/existing与性质拒绝行为；并发数字ID可不同，映射关系必须自洽。不得用摘要命中证明语义相等。相关memcheck/racecheck/initcheck/synccheck均通过后才讨论候选收益。

**合理假设（性能门槛）：**硬件采样仅用于定位。收益比较必须关闭CUPTI，原版/候选各预热，至少三组交错配对；分别报告fused、Native、checks、process和资源。预先要求稳定窗口、baseline离散范围/中位数≤10%；目标Native与fused中位改善均≥5%、无>10%单对退化、完整值正确且资源无不可解释退化。样本不足标无法判定，不为凑窗口扩大参数或启动完整MultiPaxos。

**尚未确认：**当前代理无法代表历史Visited竞争，而且只发射单block。其优化正结果只允许写“复杂值代理获益”，不能写“原18层整体加速”。如果正结果成立，下一步是在已合法获得的真实深层完整frontier/heap/visited快照上做代表性验收；没有快照则保留结论边界，不擅自进行数小时采集。

## 本阶段决策

**实验确认：**本轮从“三个泛化候选”推进到了“在实际执行的复杂值代理中，Identity的集合比较/record token查找形成稳定PC热点”，并获得8次完整accepted值一致和O3机器码来源证据。

**合理假设：**可优先进入字段token复用的隔离候选实验，其次有序枚举复用；这不是生产部署或最终机制选择。先做一个候选、完整正确性、无采样配对，再决定是否继续。

**尚未确认：**原第16～18层全局主导者、wall分项比例、优化总收益、正式深层低扰动资格仍缺证据。Next/Visited的深层诊断不能取消；无候选实现、本轮无commit/push，无生产JAR/SO替换。
