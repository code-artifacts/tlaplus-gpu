# Nano Medium 剩余热点定位（2026-11-16）

证据根目录 `/data/tmp/nano-medium-hotspots-20261116`。最终决定：不新增公共Java修复；只读字符串加载候选保留实验，不接受；当前生产源码及默认产物保持冻结基线。

## 冻结及比较契约

HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`，保留全部既有 dirty/untracked。当前 691 个生产源码文件与上一轮 integration 清单一致。复用的普通 JAR/native 已以源码清单、类差异及 SHA256 核对；候选仅单独重建 native，Java JAR 与基线逐字节相同。默认 dist JAR、根目录 native 和原 Nano 模型/cfg 不改写，不提交 Git。

两张 P100 16GB 可访问；普通比较固定 GPU1、JDK12+33、CUDA12.4、driver550.54.15、`-Xms128m -Xmx4g -XX:+UseParallelGC`、worker1/FP80/seed1。递归 generation 128 blocks，source 预分段开关为0，heap extra 134217728 words、hash capacity1048576、stack98304。完整命令为每个 run 的 command.json/sh，不以本段替代完整参数。未干预外部 CPU TLC PID44403；它在普通交错测量开始前已自行退出，所有普通样本的other_java采样均未见该PID（见ordinary-background-presence.json）。定位诊断和Coffee样本时存在该进程及共享主机竞争；本轮自有编译、oracle、profiling 不与普通性能运行并发。

## CoffeeCan 字段名复用回退缺口

严格 names-only 对比使用上一轮 baseline 与 names，源码只差 CheckedValueEncoder.java，native 相同。上一轮 integration 还包含 source 预分段代码，不能把旧 baseline/integration 比较视为严格 names-only。

A/B预热后12对平衡交错短样本，原配置32个Init样本、4层，逐层精确 accepted 状态相同。进程中位3.560→3.605秒，范围3.35–4.26和3.27–4.19秒，MAD .090/.200秒；配对差中位+.035秒，探索性bootstrap95区间[-.200,.265]。原5.64%幅度未稳定复现，但探索中位33.184→35.684毫秒的小偏移仍存在，不能宣称性能等价或无开销。

独立6对诊断中，GPU初始化插入约2.208→2.251秒，是进程波动的主要区域。generation约11.726→11.619毫秒；native层26.807→27.123毫秒；CSR drain5.800→7.222毫秒；cleanup39.37→38.72毫秒。288次字段查询合计约.188→.191毫秒，未找到能解释旧5.64%的字段查询成本。诊断本身有额外计时成本，阶段中位数不要求相加等于总中位数。

决策：没有足够证据因果确认该优化造成旧幅度的进程回退；本轮不新增 CoffeeCan 特判或公共 Java 修补，保留原字段名复用及残余测量不确定性。此为固定工作量定向检查，不重做或宣称 CoffeeCan 完整 CPU/GPU 加速结论。

## 当前完整时间账本

独立可关闭 observer 基于本轮冻结 Java 源；设备 observer 基于相同生产 CUDA 源。新增 Java 详细 observer 拆开 decodeSemanticState/decodeSemanticProjection 与 sidecar.checkEdge，记录嵌套解码，全部11层覆盖。off/on分别104.78/104.01秒，只是单对开销检查，不证明零开销。

| 区间 | 秒 | 口径 |
|---|---:|---|
| generation |54.141|CUDA event stream interval|
| 成功压缩|.475|包含设备阶段，嵌于native|
| 失败压缩|6.958|只重复扫描/压缩/搬运|
| native未细分|6.360|native wall减上述互斥区间|
| 主机状态解码|18.650|1,650,665次decode调用|
| CPU边检查|11.259|1,120,078次普通边检查，嵌套decode为0|
| 边处理残余|.606|记录解析/拷贝/计时等，未进一步独占分解|
| accepted检查|.000073|保留原机制|
| CSR drain|.000002|本Nano无temporal图工作|
| commit|.000872|保留提交协议|
| 层内残余|.001701|层总扣除外层互斥区间|
| 层外|5.558|解析、Init、准备、清理及TLC等|
| 完整进程|104.010|诊断进程，非普通计时中位数|

scan主机调用包含等待，不能与generation/压缩重复相加。传输event可能与其他stream重叠，不能硬塞进互斥账本；原始host和stream事件保留。native未细分部分不强行归为JNI或纯传输。压缩重试不重新执行Next、递归、检查、身份或visited。

## generation 内部证据可信度

硬件CUPTI PC sampling显式period2=22，实际4194304 cycles，覆盖全部60个generation launch；333906样本，硬件丢样0、activity丢样0、未知源码0，CUPTI errors0。PC采样序列化kernels，所以124.64秒诊断进程不进入普通比较。

按源码词法位置，semanticStringIndex占样本33.97%、gpuTlaCopyCallLocals16.54%、值比较/集合记录函数遍历9.62%、IR body9.59%、FP/digest/canonical helpers8.89%、string/model token6.38%、引用tag/arity/value加载4.58%、IR构造/分配/更新1.81%、visited槽/查找/插入.056%。整体memory-dependency stall占样本62.57%。这些是PC驻留/调度停顿观察，不是函数独占wall占比，也不能转成秒或精确可节省时间。IR同时服务普通/递归/检查；string helper同时被Next和值比较、检查和身份调用。

固定lane inclusive观测可交叉验证IR、copy和identity有成本，但覆盖受线程工作量和发散影响、区间嵌套，不能把这些cycle加总或外推全kernel耗时。延迟实参、帧保存、局部复制、值堆分配尚无各自精确独占wall份额；没有证据将generation称为纯递归耗时。visited的样本很低，不支持本轮优化visited竞争或增加grid。

## 单项候选

只将semanticStringIndex的两处不可变descriptor ID读取改为`__ldg`。二分查找及unsigned比较、未找到处理不变；prepare初始化、launch内只读、reset释放，沿用同stream和runtime生命周期。没有新增缓存对象、扫描、复制、同步、池或状态身份。准备期projection及VIEW FP64+digest、GPU visited/stable ID、CPU分配的检查、共享canonical CSR和提交协议均不改。

先验预计收益2–8秒仅作为待测假设。native资源表全部函数一致；P100主generation仍255寄存器、无静态shared/local增加，STACK仍UNKNOWN。SASS确认只读加载增加，但这不证明无动态栈/spill。本轮已完成全量正确性、普通AB/BA/AB与公共模型定向回归；端到端收益不稳定，最终不接受。

隔离的Java primitive memo实验通过过主机及部分/完整oracle，但未做普通性能验收，未与本候选叠加，保留实验。

## 正确性门禁（本轮新native）

Medium全量CPU独立后继多重集对照已经结束：11层、1,120,078条普通边、530,587个VIEW等价类，VIEW FP80逐边核对，stable ID双射成立；普通边流未含synthetic stutter（Nano无活性要求）。三次独立纯CPU TLC普通完整运行再次核对了相同统计和性质结论。

递归、primed lazy依赖、词法绑定、非递归、VIEW投影顺序/常量/结构/模块替换/对称顺序、已visited目标检查、主机性质失败不提交、自循环及CSR等共32个独立JVM执行均exit0。CPU/GPU标签与SCC路径的小型公平性图oracle均通过；该回归不等同于对Nano验证活性。

新增只读字符串身份检查覆盖5个descriptor生命周期、1024次身份调用、Unicode/unsigned高位ID/不同表大小/嵌套record/tuple/set/model值、跨launch和冻结后缺失ID明确失败。memcheck、initcheck、racecheck、synccheck均0错误或hazard。sanitizer局限于所列定向场景，不宣称所有模型及路径均已sanitizer。

17000源宽度/4093预分段的跨launch精确对照通过：68000普通边、34001身份、深度3，无边遗漏或重复。帧容量失败与值池status5的预期失败均保持FAILED和禁止重试；最后完整层不被错误提交。它们不证明失败段部分visited可回滚，仍沿用fail-stop协议。

历史合并JVM/JUnit及部分测试源问题本轮未整体复现或修复；本轮只陈述32个独立JVM门禁通过。CUPTI首版配置失败、wrapper孤儿清理、observer脚本tuple/list断言等工具问题完整保留，不算生产缺陷或有效性能样本。

## 命令及证据入口

- `baseline/manifest.json`、`status.txt`、`dirty.patch`、`head.txt`：冻结源码、既有工作及保护产物。
- `clean-product-comparison.json`、`coffee-plan.json`、`coffee-ordinary-*`、`coffee-phase-*`：Coffee严格单项比较及全部样本。
- `host-detail-summary.json`、`current-observer-on-summary.json`、`pending-gpu/host-detail-*`：两套完整账本、观测开销和计数覆盖。
- `pc-summary.json`、`pc-lexical-groups.json`、`pc-v2-plan.json`、`pending-gpu/pc-v2-current-full-clean`：PC周期、丢样、原始记录及局限。
- `call-chain-audit.json`、`baseline-hot-pc-sass.txt`、`readonly-resource-comparison.json`：实际调用链、内存依赖指令和编译资源。
- `readonly-candidate/source.patch`、`manifest.json`、`native-command.json`、`native-build.log`：唯一候选、完整构建命令和摘要。
- `readonly-correctness-summary.json`、`readonly-regressions`、`pending-gpu/readonly-*`：每项命令、退出码、日志、完整oracle及失败传播。
- `readonly-medium-performance-plan.json`、`readonly-medium-performance-results.json`、`readonly-public-plan.json`：预定顺序及普通样本。
- `activity-plan.json`、`activity-comparison.json`：普通计时完成后独立kernel activity对照，排除PC序列化影响。

每个运行保留`command.json`、`command.sh`、`run.log`、`result.json`、`samples.jsonl`。运行计划字段`full_model_verified=false`为继承的启动占位，不能作为结果；实际以frontier为空、完成标记、统计及检查结果判定。预算终止不算完成。资源采样峰值不是瞬时上界，短样本显示0MiB说明采样没捕获分配，不等于零显存成本。


## 本轮普通完整性能结果及接受决定

预热A/B各1次；正式顺序AB/BA/AB，每个样本独立进程、相同原始Medium配置和预算，关闭timeline/PC/inner/host及performance.report诊断。仅保留原执行计划与进度日志。新纯CPU TLC无GPU执行属性，worker/FP/seed/JVM相同，每对GPU后独立运行。

| 版本 | 三个完整样本（秒） | 中位 | 范围 | MAD |
|---|---|---:|---|---:|
| 当前基线 |101.23, 102.19, 93.64|101.23|93.64–102.19|.96|
| 两处只读加载候选 |107.19, 101.31, 104.01|104.01|101.31–107.19|2.70|
| 新纯CPU参考 |28.77, 29.93, 28.61|28.77|28.61–29.93|.16|

配对B−A为+5.96、−.88、+10.37秒；候选中位增加2.746%，没有稳定收益。基线/新CPU中位比3.519，候选/CPU3.615（GPU仍较慢）。这些是同轮完整计时，不能用历史99.15/29.68来替换。全部生成1,120,079（包含1个Init）、distinct530,587、队列0、深度11、TypeInvariant/SafetyInvariant/死锁无错误。原cfg无活性性质，不宣称Nano活性通过。

观测GPU峰值两版均13618MiB；进程RSS中位基线3168538624B（范围3057819648–3172171776）、候选3164549120B（3078328320–3212103680）。端到端generated吞吐中位基线11064.69/s，候选10768.95/s。RSS/显存是观测峰值；不将kernel参数或设备函数资源报告等同于严格瞬时上界。

**性能候选决定：保留实验，不接受、不回写生产源码。** 正确性通过不构成性能接受，SASS使用LDG也未形成可重复端到端收益。没有叠加Java memo或另一个机制来追求漂亮数字，当前128-block/names/source-limit0基线保持。独立activity诊断只解释kernel层面的效果，不会推翻普通完整结果。

公共路径修复决定仍为不新增：CoffeeCan旧5.64%幅度未稳定复现，残余短样本偏移和共享主机不确定性保留。候选公共native定向比较结果如下；本轮候选不合入。


## 实际调用链

```mermaid
flowchart TD
  A[GpuCheckedAutoFrontier.step] --> B[GpuTlaCheckedFrontier.stepGpuSegmented]
  B --> C[GpuCheckedNativeBackend / GPUCheckedKernel JNI]
  C --> D[genericResidentStepKernel HasView HasCalls]
  D --> E[gpuTlaEvalExprRef / Calls evaluator / lane frames]
  E --> F[genericCheckedStageExplicitEdge]
  F --> G[GPU-assigned checks]
  G --> H[VIEW canonical fingerprint + digest]
  H --> I[GPU visited / stable ID]
  I --> J[existing output compression and JNI payload]
  J --> K[decodeSemanticState / sidecar CPU checks]
  K --> L[existing CSR drain if configured]
  L --> M[genericFrontierCommitLayer / publish Java frontier]
```

源码锚点（冻结版本）：GpuCheckedAutoFrontier.java:195、GpuTlaCheckedFrontier.java:549、GpuCheckedNativeBackend.java:179、GPUCheckedKernel.java:73、GPUCheckedTla.cu:10432/6435/6098/6042/1633/3410/5180；详细路径见call-chain-audit.json。生成与检查先于最终Java层提交；候选不改变任何调用边界。CPU对照只读完整代表，独立枚举后继，不参与GPU visited。

## 公共状态集合工具修正

首版KVStore定向oracle因GPU导出使用对称orbit规范化、CPU导出使用原代表而报文本不同；逐层数量相同，错误在候选执行前的baseline CPU/GPU比较就出现。修正工具为双方都导出规范化完整状态orbit后，逐层集合完全一致。保留v1源及失败日志、v2构建命令与摘要，未修改模型或生产语义，也未把baseline问题算作候选回归。Dijkstra无此口径问题的有效输出直接复用。


FP64+digest及其碰撞处理政策保持；本轮对照只证明实测状态集合和ID契约一致，不将双摘要或一次完整遍历称为数学上的无碰撞。


## 五个公共模型定向结果

预热A/B后AB/BA/AB三对，诊断关闭，源/容量/JVM参数相同。下面所有进程均exit0；Dijkstra/KVStore/MultiPaxos另有CPU独立逐层状态集合（对称orbit规范化）对照，CoffeeCan helper每层精确accepted集合。Elevator沿用原Medium配置完整安全/死锁/活性检查。其余均为固定工作量样本，绝不据此作完整活性结论。

| 模型及工作量 | 基线进程中位秒（范围） | 候选进程中位秒（范围） | 基线/候选探索中位ms | 进程中位变化 |
|---|---:|---:|---:|---:|
| CoffeeCan 32 Init样本/4层 | 3.750 (3.57–3.76) | 4.310 (3.42–5.14) | 43.808/35.387 | +14.93% |
| Dijkstra 12层 | 5.890 (5.68–6.03) | 6.110 (6.02–6.22) | 2007.081/2035.241 | +3.74% |
| KVStore 8层 | 9.860 (9.31–11.19) | 11.120 (11.09–11.40) | 5766.788/6212.741 | +12.78% |
| Elevator Medium 完整 | 13.030 (13.02–14.01) | 12.910 (12.87–13.01) | 6795.089/6811.986 | -0.92% |
| MultiPaxos 4层 | 5.170 (3.39–6.58) | 4.650 (3.66–4.72) | 499.444/529.498 | -10.06% |

全部原始值、配对差、MAD、GPU/RSS观测峰值见readonly-public-summary.json/result.json。只读候选没有达到可接受的整体收益；短进程初始化/清理和共享主机波动仍显著，不因部分探索时间改善而宣布不影响其他模型。候选不合入，消除了其对已接受生产路径的引入风险；不把此决定解释为实验候选已证明性能等价。

Dijkstra12层distinct2181、KVStore8层distinct13462；MultiPaxos4层具体生成/accepted见逐层markers。Elevator完整生成14296、distinct4122、queue0、depth36，CPU trim/SCC，原始安全与活性结论无错误。GPU SCC仅在小型递归公平性回归中验证，不能把Elevator CPU SCC路径称为全GPU活性验收。

## 独立kernel activity交叉验证

普通测量全部完成后才启动CUPTI concurrent activity，无PC sampling、replay或kernel序列化，Java host-detail诊断独立加入，native分别为普通基线/候选产物。诊断时间不进入普通中位。

- baseline：进程99.560s，generation 54.157s，generation launch 58，CUPTI丢record 0；GPU峰值13630MiB。
- readonly-candidate：进程105.140s，generation 58.180s，generation launch 56，CUPTI丢record 0；GPU峰值13630MiB。

这些是单次诊断执行间隔，不能替代三对完整性能数据，不能将不同时刻/重叠kernel及主机等待重复相加。kernel对照能检查只读机制实际效果，但不足以将共享helper的每次读取单独归因于Next、性质或VIEW。当前证据仍只支持字符串ID查找与局部复制为重要PC热点，没有得到所有融合功能的独占wall份额。

## 最终范围与限制

本轮完成了定位、单项候选实现、全量正确性/定向sanitizer及完整交错验收，并明确拒绝没有稳定收益的候选。保留当前128-block基线，未修改生产源、原模型/cfg、默认dist/native或Git HEAD，未提交Git。新观测器、helper、构建脚本、候选patch、日志及哈希保存在证据目录供复现；不是生产执行引擎。

Large本轮未运行；原8,192-source预分段能力及默认关闭保持，Large尚未完整完成。递归VIEW、高阶递归实参、生成后继的递归动作未新增支持，继续显式拒绝/NOT_VALIDATED。合并套件和全仓测试未运行；不声称修复历史合并JVM及测试源问题。P100/本JVM的读缓存实验不能外推到其他GPU或负载；采样无丢样也不消除调度偏差。

下一步有依据的方向是调用局部值复制及主机解码/检查，但本轮没有再叠加第二机制。native残余约6.36秒、CPU检查中的具体算子和共享helper调用上下文仍未精确细分。没有稳定端到端收益，性能问题未宣布解决。


最终保护检查：691个生产源码与冻结时一致；38个受保护产物/模型文件中37个一致。无关的experiment/large/abaasynbyz/aba_asyn_byz.cfg在22:05:56发生任务外新编辑，SHA从7288b8e2bb9100e5209750b7df8ea9d8b296d76af54b2c25684b9ed943848d0e变为3756d31e3030728e225da98cc269c3c2d8bbbbe6eaedef3f57ac060dd2163536。任务脚本未写该文件，保留当前内容及哈希，不回退。Nano/Elevator和本轮公共工作量模型及默认产物全部未变；见unrelated-workspace-edit.json。
