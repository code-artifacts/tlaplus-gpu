# Nano Medium 定向因果定位与单项复制候选（2026-11-16）

证据根目录为 `/data/tmp/nano-medium-causal-20261116`。本轮只实验一个机制：准备阶段推导调用局部槽位的保守上界，使现有调用环境复制只搬运可访问前缀。接受决定以本文末尾的新完整交错结果为准。

## 基线与可复核产物

HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`。冻结时691个生产源码文件与上一轮已接受版本逐项匹配，保留既有 dirty/untracked。未包含已拒绝的只读加载候选及未验收的Java memo。复用依据包括源码清单、129个GPU类条目、依赖类路径及产物摘要；旧测试目录未覆盖生产类。详见 `baseline/manifest.json`、`class-provenance.json`、`reused-test-provenance.json`。

| 产物 | SHA256 |
|---|---|
| 普通基线 JAR，同时用于普通候选 | `231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e` |
| 普通基线 native | `0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085` |
| 单项复制候选 native | `13407f11e7eacff51f7df0d787c743abdf870ed3d2e16a2fb7f2372ae75f511b` |

普通候选使用与基线相同的O3、sm60编译参数，JAR逐字节相同。`counts-v2`是独立O0设备计数产物，`*-audit`是独立边审计JAR，二者均不进入普通性能样本。所有产物均隔离，默认dist JAR和根目录native未覆盖，不提交Git。

固定GPU1的P100 16GB、JDK12、CUDA12.4、driver550.54.15、`-Xms128m -Xmx4g -XX:+UseParallelGC`、worker1、FP80、seed1、128递归blocks、generation预分段0、fp64-digest。容量和完整命令按每次运行的 `command.json`/`command.sh` 为准。纯CPU语义工具不携带GPU执行属性。另有外部CPU TLC PID44480；不干预该进程，其资源干扰在各次 `samples.jsonl` 中记录。

普通完整运行每次360秒，完整CPU后继审计900秒，计数诊断600秒；自有主进程RSS16GiB、设备内存15,500MiB、每次输出2GiB、磁盘至少保留10GiB。资源是周期采样预算，并非硬件瞬时分配上界；超限终止不能算完整检测通过。

## 实际调用链与第一轮判定

`GpuCheckedAutoFrontier.step → GpuTlaCheckedFrontier.stepGpuSegmented → GpuCheckedNativeBackend/GPUCheckedKernel JNI → gpuSegmentProcessInput → genericResidentStepKernel<true,true> → gpuTlaEvalExprRef<true> → gpuTlaEvalIrCallsDevice → gpuTlaCopyCallLocals`。

冻结源码锚点：`GPUCheckedTla.cu:1633`字符串查找、`:3410`局部复制、`:3530`表达式入口、`:6435`generation；`GPUCheckedTlaEvalBody.cuh`的入口、EVAL_ARGUMENT、CALL、FORCE_LOCAL和最终RETURN共有五处复制。SUBRETURN恢复已有父帧；强制延迟实参在保存的祖先环境中求值。复制内容是64位绑定引用/延迟实参编码，不是深复制整个值堆。

静态独立编译得到33个字符串ID、1292个表达式，其中219个表达式含CALL/TAILCALL。完整驻留表达式包的最高局部槽位为24。原路径每次仍复制64槽，且一个模型含调用时，普通表达式进入和RETURN也使用该复制路径。第一轮因此确认存在可消除的高位槽位复制，尚不能从PC样本推算秒数。`static-work.json`、`static-expression-summary.json`、`call-chain-audit.json`保存实际IR和审计。

候选选择的事先判定是：必须由完整IR覆盖所有局部寻址指令，不能依据样本中的空槽推断可省略；动态计数必须自洽；完整CPU后继差分及普通AB/BA/AB决定能否接受。没有修改字符串算法、帧布局、launch规模、压缩、值池或Java主机路径，也没有启动第二个候选。

## 唯一补测与定向计数

初版计数器关闭时完整运行104.85秒，开启时在深度0退出255。原因是观测代码把设备符号的主机shadow直接交给cudaMemsetAsync，属于观测器缺陷。唯一补测修复为先cudaGetSymbolAddress，并用Source作用域排除非generation入口；该补测没有改变定位假设。首个O1编译因编译时间中止，保留日志后以O0完成同一补测。相关失败均留档，不计入性能样本或模型缺陷。

修复后使用每warp固定lane0、512个独占计数行，沿现有同compute stream复用，无热路径全局原子。计数器单测及memcheck/racecheck通过。44个descriptor覆盖全部530,587源状态；实际计数16,601源，位置覆盖率3.1288%，得到35,561候选。固定lane位置有工作量选择偏差，不能按32倍外推，也不能将这些操作数换算成整个kernel的精确wall份额。

计数产物off/on均完整通过，276.61/309.12秒，开启增加11.753%。这是O0诊断版本的一对观测开销，不是O3生产成本，也不并入普通中位数。源数公式、查询命中/失败、ID直方图、复制槽分类、入口/RETURN计数一致性全部通过；总计最大值606,568,186，远小于64位无符号计数上限。详见 `counts-summary.json`、`counter-check-results.json`、`count-v2-runs.json`。

| 定向样本中的操作 | 数量及解释 |
|---|---|
| 全部字符串查询 | 131,030,827次；每样本源约7892.95次，每样本候选约3684.68次 |
| Next/IR内token比较查询 | 1,331,664次 |
| 规范化/VIEW身份区间查询 | 129,699,163次，约98.9837%；包含值比较、FP及digest帮助函数 |
| GPU分配检查内查询 | 本样本0次；不能据此推断所有模型检查无该成本 |
| 局部环境复制 | 21,139,349次，每样本候选约594.45次 |
| 原逻辑复制量 | 1,352,918,336个64位槽位 |
| 候选逻辑复制量 | 528,483,725个槽位 |
| 可省逻辑复制量 | 824,434,611个槽位，60.9375%；按每槽一次读加写为13,190,953,776逻辑字节，非实测DRAM事务量 |

五处复制样本分别为：入口6,439,810次、严格实参0次、CALL 2,753,243次、强制捕获环境5,506,486次、RETURN 6,439,810次。样本最高调用深度5。槽25–63样本未出现非空绑定，但正确性依据是完整IR的静态寻址上界，不能依赖观测中的空值。

字符串表只有33项，每次二分5–6步，另有末尾ID相等检查；查询全部命中。type/previous/balance/destination等ID被反复查询。代码证实每一步地址依赖上一步比较，历史PC/SASS显示memory-dependency stalls，但没有独立确定随机访存、分歧和调用数量各自的秒数。已拒绝的只读加载仅改变两条读取指令，未减少查询和依赖步数；其端到端回退有实测，具体缓存或调度因果仍未知。本轮不再试另一种字符串机制。

历史54.14秒generation、18.65秒解码、11.26秒CPU检查、6.96秒失败压缩及6.36秒native残余来自另一观测运行；33.97%字符串和16.54%复制是另一PC样本。本文不把它们与本轮普通数据拼成精确账本，也不称generation为纯递归耗时。压缩失败仍仅重复扫描/压缩/搬运，不重复Next、递归、性质或visited。

## 单项候选及语义边界

隔离差异仅涉及 `prefix-candidate/source/tlc2/tool/gpu/GPUCheckedTla.cu` 与 `GPUCheckedTlaEvalBody.cuh`，完整patch为 `prefix-candidate/source.patch`。

准备阶段仅对含调用的驻留IR扫描一次，覆盖LOAD_LOCAL、SAVE_LOCAL、CHOOSE_CHECK、BIND_ARGUMENT、FORCE_LOCAL，以及循环BEGIN和EXCEPT_SAVE_AT的打包槽位。未知/异常局部寻址回退64，原解释器仍决定错误。元数据发布程序指针与prefix；只有匹配的驻留程序使用该界，其他入口保留原复制。实际localCount、调用帧和容量仍为64，不改变有效索引或错误边界。

五个复制点使用同一保守前缀，故延迟实参捕获、词法绑定、primed依赖、非尾递归的父帧恢复仍覆盖全部可访问绑定。完整帧、thunk结构、lane所有权、值池分配、状态身份、visited/ID及层提交协议均不改。CPU仍解析/Init并执行原分配检查；GPU仍执行Next/VIEW/身份/visited；共享canonical-ID CSR、SCC/tableau不变。

没有调用的模板实例不增加设备元数据读取或复制循环；有调用的表达式入口会增加常量元数据判断，这是实际新增成本，须以测量判断净收益。元数据约16字节，帧区不缩小、不增加。全部kernel资源表相同，选定generation仍255寄存器，静态local/shared为0；stack报告UNKNOWN，不能据此断言动态栈/spill流量不变。

## 正确性与工具修正

1372个host上界检查通过，覆盖实际IR及槽0/24/62/63、打包操作数、异常局部参数和未知opcode回退。新模型实际prefix2/25/64均与静态预期一致，纯CPU参考和GPU后继/VIEW/stable-ID精确对照通过，包含非尾递归、运行时嵌套绑定、高位槽63和真实自循环。prefix25与64分别执行memcheck/initcheck/racecheck/synccheck，共8次均零错误或hazard。

最初小模型边审计未收到边，未改动基线同样失败；原因是旧工具依赖CPU边旁路，而这些模型检查全部在GPU。在独立审计JAR中打开现有完整边导出后修复，未迁移检查位置、未改变GPU生成或去重。普通JAR不含此修改。首版失败和修复后的产物、命令均留档。

32个独立JVM回归通过，覆盖递归与非递归、相互/非尾递归、延迟和primed实参、词法绑定、独立IR调用、VIEW投影/结构/模块替换/对称次序、已visited目标的检查、失败层不提交及CSR、公平性小图。CPU/GPU SCC小图通过不等于Nano活性；原Nano cfg没有活性性质。合并JVM套件、全仓测试与历史测试源问题未整体复现，不能声称全部测试通过。


完整Medium独立审计exit0，11层、1,120,078条普通CPU/GPU后继逐个完整值多重集相等，530,587个VIEW身份、CPU FP80逐边一致，stable-ID双射覆盖全部visited且无ID空洞。该540.17秒是带CPU oracle的诊断过程，不是性能样本。普通TLC最终生成1,120,079含Init；普通边数不含Init。各版本普通运行均队列为空，原TypeInvariant/SafetyInvariant及死锁检查无错误；不作Nano活性声明。

17,000源/4093分段边界的宽度回归完整通过：68,000普通边、34,001身份、深度3，无边遗漏或重复。帧耗尽探针exit0表示预期失败语义断言通过；值池耗尽探针exit1为预期status5，保留最后完整提交第3层，runtime=FAILED且重试明确拒绝。不能将这两个容量失败运行算作模型完整通过，也不声称失败段visited可回滚。

## 本轮普通完整性能

A/B各预热一次，不进入正式统计；正式预定AB/BA/AB，六个样本均为独立进程、原Medium完整检测，全部exit0。普通产物关闭全部计数、timeline、PC和performance.report，保留原有执行计划/进度输出。`ordinary-contract.json`逐项验证了归一化命令、环境、容量、模型及关闭观测，并核对最终统计与深度。

| 版本 | 三个正式完整样本秒 | 中位秒 | 范围秒 | MAD秒 |
|---|---|---:|---|---:|
| 当前已接受基线 | 103.56, 96.07, 103.18 | 103.18 | 96.07–103.56 | 0.38 |
| 局部复制前缀候选 | 98.89, 103.65, 101.93 | 101.93 | 98.89–103.65 | 1.72 |

| 配对 | 顺序 | B−A秒 | B/A变化 |
|---|---|---:|---:|
| 1 | AB | -4.67 | -4.509% |
| 2 | BA | +7.58 | +7.890% |
| 3 | AB | -1.25 | -1.211% |

中位数差−1.25秒（−1.211%），配对差MAD3.42秒，范围−4.67至+7.58秒，差值方向翻转。三对配对差均值约+0.553秒，不能把中位数小幅下降写成稳定收益，也不从三个样本声称统计显著。**本轮没有建立超出测量波动的端到端节省，候选不接受。** 不追加样本挑选、第二个机制或另一轮泛化剖析来挽救结果。

基线/候选的generated吞吐中位约10,855.58/10,988.71每秒，只是同一进程时间的派生值。两版观测GPU峰值均13,618MiB；RSS中位3,144,720,384/3,097,649,152字节，完整范围与各样本见JSON。候选没有缩小帧区，RSS差不能解释为实现节约。1秒请求的资源采样实际受工具调用延迟影响，峰值不是严格瞬时上界，短样本0MiB不表示零设备内存。

上一轮101.23秒GPU和28.77秒CPU均标为历史参考；本轮同源码的新基线为103.18秒，环境含外部CPU TLC，不与历史时间拼接。未补跑普通CPU计时，因此不宣称新的GPU/CPU比值。新CPU独立求值仅用于精确语义对照，不作为普通计时样本。

## 公共模型定向检查

下列每个模型均A/B预热后AB/BA/AB三对，全部普通样本exit0。Dijkstra/KVStore/MultiPaxos有CPU独立逐层完整状态集合对照（按实际对称orbit规范化），CoffeeCan helper核对所选每层accepted完整值集合。只对Elevator Medium运行原配置完整安全/死锁/活性，trim/SCC在CPU。其余是固定工作量样本，不能算完整模型检测。

| 模型/范围 | 基线中位秒（范围；MAD） | 候选中位秒（范围；MAD） | 基线/候选探索中位ms | 进程中位变化 | 三对B−A秒 |
|---|---|---|---:|---:|---|
| CoffeeCan，32 Init/4层 | 3.74 (3.56–5.00; 0.18) | 3.80 (3.26–5.16; 0.54) | 42.660/39.210 | +1.604% | +0.24, -0.48, +0.16 |
| Dijkstra，12层 | 5.64 (5.16–5.66; 0.02) | 5.78 (5.77–6.00; 0.01) | 2020.823/2009.310 | +2.482% | +0.11, +0.62, +0.36 |
| KVStore，8层 | 11.67 (10.50–11.70; 0.03) | 11.55 (10.65–11.59; 0.04) | 6429.779/6227.705 | -1.028% | -0.11, -0.12, +0.15 |
| Elevator原Medium完整 | 14.04 (13.97–14.47; 0.07) | 14.05 (14.02–14.13; 0.03) | 7317.924/7428.228 | +0.071% | +0.09, +0.05, -0.42 |
| MultiPaxos，4层 | 5.50 (4.19–6.69; 1.19) | 5.16 (3.95–5.29; 0.13) | 503.913/493.240 | -6.182% | -1.55, +0.97, -1.40 |

公共模型存在进程时间回退或偏移信号；不能笼统宣称候选不影响其他模型，也不以部分探索时间下降掩盖完整进程时间。Dijkstra三对进程差均为正，而其探索区间基本持平，进程差的初始化/清理/主机竞争份额没有独立分解。本轮按停止条件保留不确定性，不重新展开CoffeeCan全套归因。

离线检查已有SASS文件：所选HasView=false/HasCalls=false generation实例两版均230,991条反汇编指令，指令文本SHA完全一致；含调用实例185,468→185,538条。无调用路径没有新增设备观测或局部复制工作，这是静态证据，不能用来否认进程测量信号或保证所有公共负载无开销。原始资源表、SASS和离线摘要均保留；不将二进制编译资源等同于动态耗时。

Elevator原Medium各次完整生成14,296、distinct4,122、深度36、队列0，安全、死锁和配置声明活性均无错误，CPU trim/SCC；本轮不称其为GPU SCC完整验收。小型公平性回归另有CPU/GPU SCC oracle，但不外推至所有宽标签和大型tableau组合。

## 环境干扰、保护与最终决定

普通运行期间没有与本轮编译、GPU profiling、sanitizer或完整CPU oracle并发。期间进行了轻量日志读取/汇总及一次约8秒的既有SASS离线文本解析；外部CPU TLC PID44480持续存在，所有样本均保留，详见`ordinary-environment-summary.json`和逐次原始资源采样。GPU时钟/温度/功耗、host CPU ticks和其他Java进程均有记录，不能声称实验环境完全无干扰。

**决定：保留当前128-block基线，局部复制候选仅保留实验；不新增公共路径修复。** 生产源未回写，默认JAR/native不覆盖，未提交Git。候选的全部新实现、测试模型、host验证、32个独立JVM回归、sanitizer、精确oracle及普通计时均保留在独立证据目录，正确性通过不构成性能接受。

最终保护检查：691/691生产源码、2/2冻结基线产物、39/39默认产物及受保护模型文件一致；Git HEAD一致。1194个既有工具/测试/文档文件中4个发生任务外并发修改：

- `/root/tlaplus-gpu/tools/gpu_profile/prepare_focused_profile.py`：`4afe0caf06e3b7b2e5ba8e686ed19facb74b72754151b3905d508ff637e5d2c4` → `73b51d91fcecc4e982ade59798c11661226a37c58b1a15c06937c955c8fc2176`，保留当前内容，不回退。
- `/root/tlaplus-gpu/tools/gpu_profile/run_focused_profile.py`：`7e9122ffae71dedc1a4ca1adeee7257d52845f960b0f25f9b999579fddba998c` → `8692d5899387327b564d42a810aa98c434bfb5f05907f1848e0834db83503012`，保留当前内容，不回退。
- `/root/tlaplus-gpu/tools/gpu_profile/prepare_focused_trace.py`：`e0c862e79d9fd21ee289b0079bcd4669d0370df69213cf5701fb26af14b662a9` → `f39f827cafb3d07d9bd5614f2923e8aa5e8fbe39e1daaad1d4ac19d261bd1510`，保留当前内容，不回退。
- `/root/tlaplus-gpu/tools/gpu_profile/test_focused_profile.py`：`bf31d37f3f96beed7d0ad9a5457aed02bd97e379067f843163921b04c6e23178` → `fdb8243a14151f340809bc36501678c8385b037cdaf078713aa56a2d7829cace`，保留当前内容，不回退。

这些是并发的focused-profile工具工作，本轮没有写它们。隔离构建已保存实际CUDA源码及摘要，可直接按native-command重建，不依赖当前工作区工具版本保持不变。

## 五项回答与限制

1. **已建立的因果链**：完整IR仅可访问槽0–24，原复制却遍历64槽；静态和定向动态计数确认了冗余复制。字符串重复查询主要来自规范化/VIEW身份区间，路径及次数已有证据。**未建立**的是这些工作各自的独占生产秒数，以及哪一个是generation首要wall瓶颈；字符串PC热点和memory-dependency仍不能换算为精确时间排名。
2. **唯一改动**：准备阶段的通用局部复制前缀上界，五个复制点64→25；样本逻辑槽位复制减少60.9375%，没有减少字符串查询、Next、性质或身份工作。完整帧和容量不改，非尾递归/延迟参数恢复及失败传播保持。
3. **完整节省**：中位−1.25秒，但配对−4.67/+7.58/−1.25秒，未证明稳定收益；复制冗余不能据此认定为首要端到端瓶颈。没有把新增计数器、构建成功或正确性通过写成优化成功。
4. **公共模型**：定向正确性通过，但实验候选出现未消除的进程偏移/回退信号，具体幅度见上表。候选不引入当前生产路径，不能宣称候选已证明性能等价。
5. **接受决定**：保留当前基线，实验留档。按一次定位/一次补测和单候选的停止规则结束，没有自动转入主机优化，也没有运行Large。

若继续字符串方向，尚缺的是生产O3路径中、区分规范化比较/字符串转换/FP和digest上下文的低扰动关键路径证据，以及能直接消除相应依赖查询的单项因果对照；现有O0位置计数不具备这样的wall精度。本轮没有将额外工具需求作为无限剖析的理由。未精确解释的native残余和主机解码/CPU检查仍保留为独立问题，没有以历史运行拼账本。

递归VIEW、高阶递归实参、生成后继中的递归动作仍保持原显式拒绝/NOT_VALIDATED。Large本轮未运行、没有新增完整结论。合并JVM套件及全仓测试NOT_RUN。双摘要沿用原碰撞政策，不声称数学无碰撞；本轮精确差分只覆盖实际枚举的代表状态和边。

## 命令和日志入口

- `delivery-index.json`：报告、源码/产物/模型/配置摘要、每次命令/退出码/日志与资源采样索引，包含失败尝试。
- `prefix-candidate/native-command.json`与`native-build.log`：唯一普通候选O3构建；`source.patch`仅两文件。
- `counts-v2/native-command.json`、`count-v2-runs.json`、`counts-summary.json`：唯一修正补测、观测开销与一致性。
- `validation-plan.json`、`prefix-small-results.json`、`prefix-regressions/results.json`、`pending-gpu/prefix-full-exact-audit`：完整正确性、四类sanitizer及逐项结果。
- `medium-performance-plan.json`、`medium-performance-results.json`、`medium-performance-summary.json`：预定顺序、全部普通样本、MAD/范围/配对差。
- `prefix-public-plan.json`、`prefix-public-results.json`、`prefix-public-summary.json`：五模型完整范围标注及每一原始样本。
- `ordinary-contract.json`、`ordinary-workload-counters.json`、`ordinary-environment-summary.json`：可比性、既有工作量计数及外部干扰。
- `final-protection.json`、`source-integration.json`、`decision.json`：保护检查与不回写决定。

每次run目录的`command.json`、`command.sh`是实际完整终端命令，`result.json`记录实际退出码、通用完成标记和资源结果。启动计划中的`full_model_verified=false`是继承占位；通用`full_complete`解析器也不识别Elevator helper的`RECURSIVE_PHASES_COMPLETE`标记。`completion-scope.json`单独保存已核对的完成范围：Elevator必须frontier为空、既有LiveCheck.finalCheck成功、最终统计齐全后才算完整，其余公共有界样本仍只算有界。原始字段不改写，不以启动或有界层数代替完成。初版观测失败和小模型工具边导出缺失均保留，不能当作有效普通性能样本。

交付生成UTC时间：2026-11-16T16:11:24.074518+00:00。证据及文件后缀沿用本轮启动日期，验收跨至当地2026-11-17。
