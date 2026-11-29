# GPU 融合内核定向测量报告

日期：2026-11-16。此报告记录执行进度与最终判定；证据根目录为 `/data/tmp/tlc-focused-profile-20261116.WClXSj`。所有新增文件均为本阶段新建，未覆盖此前报告。固定的四个 batch/segment 参数始终不变。

## 决策

**尚未确认：**当前没有第16～18层可重放快照，也没有该窗口的三个区域分项测量，不能选择 Identity、Next/IR 或 Visited 为下一阶段优化对象。结论是**继续测量**，本阶段不授权算法优化。

| 区域 | 已确认问题 | 尚缺证据 | 优先测量指标 | 是否允许进入优化 |
|---|---|---|---|---|
| Identity | 源码确认：集合去重/逐次选择、explicit函数与record重扫；当前源码共享FP/digest，生产旧库没有 | 深层类型/arity分布、实际扫描与比较量、低扰动owner周期 | pair节点/tag/depth、actual scans、compare按owner、身份入口周期 | 否；继续测量 |
| Next/IR | 源码确认：动态分支/递归/早停、多处临时分配；尚无证据量化其主导程度 | 深层动态opcode、失败分支构造、source长尾、资源扰动 | opcode按owner、分配calls/requested words、每source候选/指令分位数 | 否；继续测量 |
| Visited | 源码确认：线性探测、RESERVED同槽重试、共享ID原子；不是已证实瓶颈 | probe/retry分布、热点、调度等待及原始历史 | find/insert、published-slot probes、RESERVED retries、new/existing、helper周期 | 否；继续测量，禁止改发布协议 |

## 实际库与共享 Identity

**实验确认：**根目录生产SO SHA256 `e17a8d3e…7077d0f`没有共享pair遍历，生产JAR也落后于当前JNI ABI，不能单独替换任一端。审计开始时在跑的是CPU ABA任务；没有“当前GPU进程已加载生产库”的证据。

**实验确认：**隔离冻结基线的691个源文件逐文件等于当前源码；manifest见 `frozen/manifest.json`。`runs/baseline-records/run.log` 的 `/proc/self/maps` 明确加载 `frozen/native/libtlc_gpu_checked_semantic.so`，启动为CHECKED_AUTO_UNIFIED、fp64-digest、permutations=1。该库符号含 `semanticValueFingerprintPair`，与当前共享源码链对应。原长跑产物身份仍未知，不能回填历史SHA。

**源码确认：**共享pair消除两个摘要各自执行的语义顺序遍历，不消除排序选择本身，也不合并两条字节流；`GPUCheckedTla.cu:2171–2303,5424–5446`。确证重复工作和调用条件详见 `Fused_Kernel_Call_Chain_Analysis.md`。

## 最小测量原型

**源码确认：**新增工具位于 `tools/gpu_profile/`，生产源未改：

- `prepare_focused_profile.py`：保存status/dirty/index、完整源快照、hash manifest；唯一锚点转换隔离CU/include；O3/C++17/sm_60独立构建。编译宏缺省0，运行环境 `TLC_FOCUSED_PROFILE` 缺省关。
- `FocusedFusedProfile.cuh`：每块一个lane的独占shared上下文；Identity/Visited/checks/remainder互斥owner周期，IR与分配按owner计数，排序扫描、pair类型/深度和Visited直方图；无新增block/global barrier，无候选printf，原claim→publish保持原文本。
- `run_focused_profile.py` / `FocusedProfileDriver.java`：固定参数、有180秒进程预算、实际加载映射、accepted全值dump与Sanitizer。
- `prepare_focused_trace.py` / `FocusedTraceOracle.java`：独立完整候选诊断，CPU逐source后继多重集、numeric FP、digest输出、ID及new/existing映射；trace含额外原子和D2H，只供正确性。
- `finalize_focused_profile.py`：输出工作量与分位数，不将sample cycles换算device wall。

**源码确认：**目前实现的remainder包含Next、枚举、构造与staging，不是纯Next时间。checks暂合并action/invariant/live，未细分每类。FP_UPDATES/DIGEST_UPDATES只覆盖pair byte helper及字符串额外高字节，MODEL等直接路径未全覆盖，因此是部分累加工作量，不能称完整摘要计算次数。pair节点tag/depth不含sorting comparator自己的递归节点。allocator requested words包含失败申请，未统计实际写入或所有物理对象构造。

**源码确认：**Visited中ITERATIONS含RESERVED重试，RESERVED是该返回值观察次数；`ITERATIONS-RESERVED`为本次调用内空/正ID探测观察次数；ADVANCES是原probe++次数；二者都不是等待时间。直方图为log2桶，bin0合并0/1，最后桶开放；只可给分位数区间和样本最大值，不能伪称精确P99。stable ID alloc由成功插入路径计数，未在发布区内单独读钟。

**实验确认：**首版inline统计600秒编译超时，noinline O3和编译宏0的O3各900秒超时；原始命令/日志保留在证据目录。因此不能把构建困难归因为埋点。成功的diagnostic与trace-diagnostic使用nvcc `-O3 -lineinfo -std=c++17 -gencode=arch=compute_60,code=sm_60 -shared -Xcompiler -fPIC`，但额外使用 **`-Xptxas=-v,-O0`**。这是诊断编译等级，不能与生产O3比较性能，也不替代编译宏0的设备验证。

**源码确认：**原型首次统计buffer分配及fence后同步采样D2H还可能隐式串行化其他stream，未满足无额外同步影响的严格门槛。不能仅以“没有cudaDeviceSynchronize”宣传无同步扰动。正式版本需初始化预分配、pinnedhost采样区、已有compute fence前排入观测copy；当前版本只供有界字段/语义诊断，未获低开销测量资格。

## 时间账本与现有证据

| 项目 | 当前观测来源 | 解释与缺口 |
|---|---|---|
| H2D / input D2D | 已有字节/调用/等待统计，新增独立event仍是设计 | 等待计数不是传输设备耗时；未实现则不填数据 |
| fused generation | 既有FusedTimer，CU:10104–10229 | event区间含整段launch，不能分解三个区域 |
| Identity/Visited/checks | 新少量lane的owner clock64 | 互斥采样周期，包含调度与观测扰动，不是kernel wall占比 |
| Next/IR | opcode工作量＋remainder代理 | 不能从remainder宣称精确Next时间 |
| 成功/失败compaction | 既有SegmentTimeline可在隔离版复用，六子阶段保留嵌套规则 | 本次新原型未合并全部event；已有Nano结果来自另一次运行 |
| D2H | 已有payload/control字节；SegmentTimeline的payload event | 不含所有control/JNI；不能按字节推算耗时 |
| JNI/Native/层 | Java原有wall计时 | 包含host、同步、传输；采样回收也会增加Native wall |

表内观测位置为**源码确认**；未实现项为**尚未确认**。该账本刻意不把并发stream event或母子区间简单相加。

**日志确认：**Nano现有诊断有54.141秒generation、104.010秒进程及333906 PC样本。来源 `docs/performance/nano-medium-hotspots-20261116.md:43–49`、其 `/data/tmp/nano-medium-hotspots-20261116/pc-summary.json`。该运行有VIEW投影，PC采样序列化kernel，且源位置共享调用上下文；字符串33.97%不能归为MCno Identity wall占比。当前已有inner observer的inclusive周期彼此嵌套，同样不能排名。

## 已执行验收

**实验确认：**五项host转换检查通过（`python3 -B tools/gpu_profile/test_focused_profile.py`）：唯一锚点失败即停、发布区原样、launch/allocator表达式保持、开关/IR插入位置、编译关闭投影与原CU非空白token一致。最后一项是host静态转换验证，不替代实际编译0和设备运行。

**实验确认：**`GGpuRecursiveBoundRecords` 三层CPU、冻结基线、diagnostic off/on/off、trace off/on的每层accepted完整值文件一致；`GGpuActionWrappersSmall` 三层CPU与trace off/on同样一致。源模型有复合值，但这不代表覆盖所有递归IR路径；`GGpuRecursiveValues` 正向仅有CPU参考，未完成对应GPU正向验收。

**实验确认：**新增埋点的memcheck、initcheck、racecheck、synccheck均在records三层运行退出0并输出零错误；memcheck另有0 bytes leaked，racecheck为0 hazards、0 errors、0 warnings。原始输出在 `runs/diagnostic-{memcheck,initcheck,racecheck,synccheck}/run.log`。冻结基线memcheck也通过。它们不证明所有输入和全局发布协议正确。

**实验确认：**首次driver缺gson运行依赖，随后补上现有gson jar；另一个DynamicCollections fixture在CPU reference本身失败，原日志保留，未计PASS。这些工具/fixture问题不归因为GPU算法回归。

**实验确认：**独立CPU trace oracle逐source枚举所有action的后继总多重集，并核对native完整target、数值FP80、new/existing及target-state↔ID双射。两个off/on配对均通过：

| fixture / 三层 | 完整候选 | new / existing | 观测target ID数 | off/on逐状态digest文件SHA256 |
|---|---:|---:|---:|---|
| records | 4 | 4 / 0 | 4 | `7c1f38bedb25a67f5d6e840fe657be8461d35283978e41a0e33bf70e593b6707` |
| wrappers | 7 | 2 / 5 | 3 | `58f5b68c4676a002b8a18a9f9f1dc3105f141bf7575e1122e10a5edc8563d170` |

**实验确认（范围）：**表中trace是PTXAS O0诊断库；逐action标签、初始状态source-ID全覆盖、全表发布快照不在该oracle验证范围。digest是同状态跨off/on的输出一致性，未建立独立CPU digest算法证明；语义比较基于完整状态，不是摘要命中。基线O3的完整trace、VIEW/SYMMETRY/时序性质、fail-stop/retry/commit/CSR故障矩阵均 **NOT_RUN**。

**实验确认：**原配置MCno前四层CPU、冻结基线和diagnostic-on的完整accepted值文件一致（`runs/{cpu,baseline,diagnostic}-mcno4`）；固定四参数、FP80。`GGpuRecursiveValuesViolation` 的CPU与diagnostic-on均按预期拒绝不变量：前者exit1 `AssertionError: invariant`，后者exit1 `invariant 0 is violated by a successor of source ordinal 0`。该测试不等于所有异常路径验收。

**实验确认（运行隔离限制）：**`diagnostic-memcheck` 与 `trace-wrappers-off` 曾短暂并行，均只作正确性检查，其时间不进入扰动校准。其他用户CPU与编译活动始终保留；本轮不是整机空载基准。

## 采样字段与扰动的实测范围

以下为**实验确认**，原始样本在各run日志，汇总见证据目录 `work-summary.json`。这是诊断编译版本的小样本，不是第16～18层成本。

| 字段 | records / diagnostic-on1 | MCno / diagnostic-mcno4 |
|---|---:|---:|
| 选中source数 | 3（该窗口共5个source，未全采） | 4 |
| 选中source的candidate数 | 3（完整trace为4） | 15 |
| pair节点访问 | 109 | 3,469 |
| Record实际扫描迭代 | 183 | 25,958 |
| Function实际扫描迭代 | 见原始样本 | 2,664 |
| allocator调用 / requested words | 9 / 20 | 528 / 2,519 |
| IR指令 remainder / checks | 232 / 18 | 7,036 / 135 |
| Visited insert / iterations / RESERVED / advances | 3 / 3 / 0 / 0 | 15 / 15 / 0 / 0 |
| new / existing | 3 / 0 | 10 / 5 |
| sampled source IR P50 / P90 / P95 / P99 / max | 91 / 157 / 157 / 157 / 157，N=3 | 1,562 / 2,273 / 2,273 / 2,273 / 2,273，N=4 |

**尚未确认：**N=3/4不足以判断长尾；未遇到RESERVED和冲突不能证明深层Visited没有性能问题。绝不按1/128外推全量计数，不把所有分配都归为Next，不从扫描次数直接推出时间比例。当前缺失败分支分类、relation branch全计数、按构造类型的完整分配量；这些是后续观测缺口。

**实验确认：**同一diagnostic库records off/on/off的fused event合计分别22.170016 / 23.811072 / 22.493471 ms；排除各进程首层后为4.289536 / 4.916512 / 4.291008 ms。对应进程wall为3.222780 / 3.275258 / 3.674734 s。只做了一组、无统一预热、PTXAS O0，且统计D2H在fused event之外；不能据此宣称低开销、给出稳定扰动百分比或优化加速比。

**实验确认：**`diagnostic/build.log:1430–1433` 中一个noVIEW/noCalls fused实例为255 registers、63,152 B stack、1,306 B spill stores、4,288 B spill loads、864 B shared。采样输出512×864=442,368 B/descriptor。它们是当前诊断版本资源，未取得相同编译等级的compile0资源对照；不可作为生产新增开销的差值。

**源码确认：**每source记录避免多个launch重复覆盖同一physical lane，但固定phase存在系统性偏差；phase轮转、较大代表性窗口和同等级编译资源对照 **NOT_RUN**。owner cycles原始值保留JSON供复核，本报告不把其换算kernel wall占比，不据其决定Identity或Next主导。

## 复核入口与工作区保护

**实验确认：**证据目录中的 `acceptance-summary.json` 分别汇总候选/摘要配对、Sanitizer、预期性质拒绝与NOT_RUN项；`protection.json` 复核691份源码、初始133份现有修改/未跟踪文件、生产产物、旧报告、dirty/index差异。HEAD保持 `db20d2720bd9376c3024454b01f7d8b3749b713d`、分支保持 `clean-master`，不commit/push。新增报告和工具是本次唯一工作区新增交付。

**源码确认（重现方法）：**从 `/root/tlaplus-gpu` 使用本阶段runner；不得直接运行携带其他参数的历史wrapper：

```bash
python3 -B tools/gpu_profile/test_focused_profile.py
python3 -B tools/gpu_profile/finalize_focused_profile.py /data/tmp/tlc-focused-profile-20261116.WClXSj
```

**源码确认：**每次新运行需唯一 `--name`，runner拒绝覆盖同名目录；`command.json`记录argv/env/JAR/SO/模型哈希、180秒时限、设备占用。最终复核仅汇总已有数据，不再启动GPU或完整模型。

## 下一步门槛

**合理假设（推荐顺序）：**先固定产物与完成小模型完整验收，再通过计数版/稀疏计时版分开校准开销和资源；对相同复杂值代理做轮转lane与交错重复，最后取得可重放深层边界再判断区域主导。当前最优先实现/完善的是owner区分、actual-loop counters、Visited probe/retry分离，而不是排序或发布优化。

**合理假设（最少测量点及顺序）：**第一步只修观测回收：初始化时预分配device+pinnedhost统计区，在已有compute stream、原control fence之前enqueue采样D2H，原fence之后仅host汇总，禁止候选级copy/同步。第二步先做count-only：候选身份入口/结构扫描、IR dispatch与allocator、Visited既有atomic返回值的probe/retry分类，沿用原fused event，核对覆盖/资源/语义。第三步在上述同等级编译通过后，仅稀疏source对Identity/Visited/checks边界采互斥周期，并保留remainder名义；必要时单列staging入口后才可能收窄Next。第四步对多个phase和同产物off/on交错重复，分别报告event/host/回收扰动；通过门槛后才用于真实深层边界窗口。不要先给所有递归helper加clock或对每候选写全局原子。

**尚未确认（允许优化的充分证据）：**需要真实代表性深层值和visited历史、可解释的采样覆盖、同编译等级的低扰动与资源对照、完整语义验收，以及单一区域稳定占主导的时间证据。仅有扫描/指令次数、少量周期或低表负载都不充分。下一阶段仍是测量设施资格修正，不指定任何算法为优化对象。

**源码确认（正确性边界）：**身份排序/FP/digest/VIEW/SYMMETRY、Next早停与错误、Visited RESERVED发布和stable-ID映射都可能被错误埋点破坏；不能凭hash相同证明语义相等。后续只有单一区域的实际成本、采样完整性、低扰动门槛及完整语义验收同时成立，才讨论一个机制的单点优化。

## 埋点实现定位

以下为**源码确认**，完整生产调用链见本阶段 `Fused_Kernel_Call_Chain_Analysis.md`（其中CU路径/冻结行范围已定义）。新增实现集中于：

| 文件绝对路径 | 方法/范围 | 口径与风险 |
|---|---|---|
| `/root/tlaplus-gpu/tools/gpu_profile/FocusedFusedProfile.cuh` | `add/instruction/allocation/node:28–50` | 按owner计工作，allocator统计申请而非写入 |
| 同上 | `Scope/Source:54–79` | exclusive lane cycles、每source记录；不等于wall，不是随机样本 |
| 同上 | `Visit:80–94` | probe/retry/分布，观察原atomic结果，不改发布协议 |
| 同上 | `reset/emit:100–138` | 统计分配与同步回收尚未达正式测量门槛 |
| `/root/tlaplus-gpu/tools/gpu_profile/prepare_focused_profile.py` | `instrument:49–115`、`prepare:118–143`、`refresh:146–162` | 唯一锚点隔离转换/源哈希校验，不修改生产 |
| `/root/tlaplus-gpu/tools/gpu_profile/FocusedTraceOracle.java` | `successors:26–36`、`main/verifyLayer:38–115` | 完整状态/数值FP及映射验证，限制FP80/无VIEW/无对称/无时序 |

**源码确认：**工具仅在本环境验证，冻结依赖已有 `/data/tmp/nano-medium-hotspots-20261116/baseline` 及固定JDK/CUDA/GPU1，不能称跨机器自包含发行包。完整命令、依赖和产物身份已记录供当前机器复核。
