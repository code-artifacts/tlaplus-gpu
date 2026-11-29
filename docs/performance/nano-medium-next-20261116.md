# Nano Medium 64→128 blocks 性能验收（2026-11-16）

状态：**接受 candidate128**。本轮只配对扩大递归 segmented generation 的 launch 上限和线程独占帧区。完整普通GPU运行中位数122.65→106.85s，减少12.88%；新纯CPU中位31.80s，候选GPU耗时为CPU的3.360倍。性能差距仍在，不能宣称问题全部解决。原115.26s是历史样本，本轮判断全部使用新64-block对照。

证据根目录：`/data/tmp/nano-medium-next-20261116`。HEAD `db20d2720bd9376c3024454b01f7d8b3749b713d`，保留既有dirty/untracked；无Git提交，默认dist/native没有覆盖。使用tla-performance-profiling、tla-call-chain-analysis、tla-model-validation skills。

## 基线、产物与环境

冻结时691个生产源码逐文件摘要全部等于既有已验收candidate64 manifest，复用产物前逐文件/产物核实。`baseline/source`、`baseline/dirty.patch`、status、manifest及原Nano模型/config摘要均保留；observer是独立且可关闭的Java/native产物，源码及摘要验证后复用，不将历史测量当本轮结果。

Linux3.10.0-1160.108.1.el7、JDK12+33、CUDA12.4.131、driver550.54.15、TeslaP100-PCIE-16GB/56SM；普通计时始终物理GPU1（UUID GPU-6f261a03-be26-9ada-9586-97a95176ce4d），16GiB。`-Xms128m -Xmx4g -XX:+UseParallelGC`，worker1、FP80、seed1、原Medium配置，容量和既有检查参数一致。用户两个CPU TLC进程41867/44403持续运行，没有停止、改调度或写其目录；每次采样externalJavaRSS/hostCPUticks，结论限定共享host。没有并发自有编译/其他GPU负载混入普通性能样本。

| 产物 | JAR SHA256 | native SHA256 |
|---|---|---|
|baseline|`435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a`|`60d6a61070e7d70f971c12fa4bb0f50ebe05da323bd3f000da4b525261c56bc5`|
|candidate128|`435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a`|`0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085`|

候选native独立重建exit0，1471.80s；命令、完整ptxas原文及691文件manifest保留。JAR字节与基线一致。81个device function的SASS指令字摘要和全部resource字段相等，仅忽略dump中的源路径identifier元数据；没有给既有kernel增加寄存器/local/静态资源。REG255、STACK UNKNOWN，无法静态证明动态栈/没有spill。helper/test类从当前源码重新编译并核对字节；classpath审计无helper生产类覆盖。依赖JAR/classes、源码、模型、cfg、JVM/CUDA可执行文件、环境日志均有摘要。

## 新64-block账本与瓶颈排序

以下两次完整observer均exit0，11层host partition闭合，descriptor/generation/attempt/halving/payload/commit记录完整，全部1120078条普通后继、530586新增状态覆盖。device stream区间与host墙钟分开，scan host调用嵌套于compaction，payload另一stream可以重叠，不重复累加。

| 项目 | 第一次秒 | 第二次秒 | 口径 |
|---|---:|---:|---|
|generation|70.665|71.387|compute stream事件区间|
|成功输出压缩|0.280|0.248|compute stream事件区间|
|失败输出压缩|5.949|5.961|compute stream事件区间|
|CPU边decode/sidecar|31.455664|34.674462|host墙钟；native包含GPU等区间|
|native总体|81.714090|82.195863|host墙钟；native包含GPU等区间|
|commit|0.000957|0.001015|host墙钟；native包含GPU等区间|
|CSR drain|0.000722|0.000717|host墙钟；native包含GPU等区间|
|native未覆盖host区间|3.826|3.597|host区间并集外；非新增设备时间|
|scan主机调用|6.152|6.139|嵌套于attempt，含前置Mark等待，不再相加|
|payload传输|0.070|0.070|独立copy stream|

第一份compute已覆盖区间中generation91.90%、失败压缩7.74%、成功压缩0.36%，不是全部程序墙钟份额。尝试164/166次，失败49/50次，重试只重做扫描/压缩/搬运，不重新执行Next、递归、检查、canonicalization或visited插入。Mark6.138s、Measure0.008s、scan设备0.009s、Assign0.014s、Copy0.052s、Map0.002s；scan主机6.152s含等待前置Mark，不能将二者相加。

独立完整nvprof trace得到实际generation kernel70.701s/86次，Mark kernel6.954s、CUDA memcpy0.098s；trace完整进程115.91s是诊断，不进入普通样本。46次grid64累计43.038s，34次小于56blocks累计21.163s，其余6次56–63blocks约6.500s。generation流区间与实际kernel接近，但定义仍有主机提交间隙；不能统称纯递归耗时。

第8/9/10层第一份账本generation16.554/19.282/22.463s，失败压缩1.496/1.117/0.672s，CPUedge6.138/7.285/7.256s，总层24.814/28.624/31.579s。第二份完整记录见key-layers64.json。首要单项是融合generation，其次CPU边处理，再次压缩；未覆盖native约3.6–3.8s仍包括控制、JNI、其他kernel及等待，未进一步细分。

观测开销预定plain/off/on/on/off/plain：119.70/119.97/118.66/122.27/119.24/119.14s。plain中位119.42、off119.605、on120.465s，on−off配对−1.31/+3.03s，未分辨稳定增量，也不能证明零开销。普通性能关闭观测；账本12个Python测试及5种C++mode全部通过（-ftrapv/assertions，未运行UBSan）。

前6层硬件metrics是有界replay诊断：generation achieved occupancy最大0.052998、SMactivity最大78.209%、eligible warps最大0.179743/cycle，warp execution efficiency最大49.424%；local load/store最大约11.30亿/9.08亿transactions，DRAM读/写最大15.13/18.05GB/s。低occupancy、local访存、线程差异均存在；这些min/max/avg不是按kernel时间加权，不能换算递归/FP的精确份额，也不能证明完整路径不受其他内存瓶颈影响。

两次PCsampling分别4096/4194304周期配置，报告丢样95.29%/95.90%，不能定量归因；nvvp保留。第二次稀疏配置仍严重丢样，不再反复采集。候选replay metrics因15646MiB>15500MiB预算fail-stop，未计通过；后续kernel限定+关闭replay的两版诊断exit0，但事件冲突导致没有generation指标，NOT_MEASURED。没有放宽预算或跳过mutable-buffer恢复来获取指标。

## 最小实现与实际调用链

```mermaid
sequenceDiagram
    participant J as GpuTlaCheckedFrontier.stepGpuSegmented
    participant N as GPUCheckedKernel JNI
    participant S as gpuSegmentProcessInput
    participant K as genericResidentStepKernel
    participant C as root compaction
    participant H as host sidecar / CSR
    J->>N: input descriptors/full roots
    N->>S: source descriptor
    loop ordered compute-stream launches
        S->>K: up to16384sources,128threads/block
        Note over K: GPU Next/recursiveIR/checks/VIEW/FP+digest/visited
    end
    K-->>S: existing generation fence
    S->>C: unchanged compaction and capacity retries
    C-->>J: accepted + full-edge payload
    J->>H: existing assigned checks/drain
    J->>N: existing layer commit
    J->>J: publish next frontier after success
```

`GPUCheckedTla.cu:5105`预分配gpu-segmented递归arena8192→16384lanes，其他resident路径保持1024；`:10125`generation cap8192→16384。只有这两个值及配对注释变化，没引入第二个机制。`GPUCheckedTlaEvalBody.cuh:15`以blockIdx×blockDim+threadIdx选独占slice，sourceBegin只偏移source不进入scratch lane索引；最后不满block向上取整仍≤已分配arena，同compute stream顺序launch复用。`:3389`检查INT_MAX/SIZE_MAX、cudaMalloc/publication错误，原帧64/thunk512上限和错误传播保留。其他metadata/stuttering路径原来按自身launch形状ensurearena，不将本轮852MiB当作所有组合的绝对上界。

单lane54536bytes，arena426.0625→852.125MiB，增加426.0625MiB。非递归模型没有callarena、IR求值/存储变化，设备指令/资源完全相同；递归模型确实付出更多显存，较紧预算下可能显式分配失败。没有无依据修改全局容量/批大小/GC/检查策略。

调用链源码锚点见call-chain-anchors.json：Java入口GpuTlaCheckedFrontier.java:542→GpuCheckedNativeBackend.genericFrontierRunGpuSegment→GPUCheckedKernel JNI→gpuSegmentProcessInput→genericResidentStepKernel→genericCheckedStageExplicitEdge（先检查后身份/visited）→compaction→JavaprocessEdgeBatches→drain→nativecommit→Javafrontierpublish。CPU仍解析/Init；实际NanoSafetyInvariant在GPU、TypeInvariant在CPUsidecar，沿用现有分配。完整状态供Next和检查，VIEWFP/digest/visited/stableID全部GPU，canonical-ID图和SCC/tableau未改。没有CPU去重驱动GPUvisited，没有改变碰撞处理政策，也没有把双摘要说成无碰撞证明。

## 正确性与边界验收

候选Medium全量edgeoracle exit0：depth11、distinct530587、CPU/GPU普通后继各1120078、stable_id_bijection=true，逐实际GPU完整代表的CPU后继**多重集**精确比对，包括已visited目标、被VIEW忽略完整字段，所有target的VIEW FP80对CPU，ID正值/连续/覆盖与规范化VIEW双射通过。诊断8GiBheap，488.934s、RSS7.27GiB；性能仍4GiB。各普通完整GPU/CPU原配置计数1120079generated（含1Init）/530587distinct/queue0/depth11，TypeInvariant、SafetyInvariant、死锁无错误。Nano配置没有声明活性，不宣称Nano活性通过。

32个独立JVM回归exit0：直接/相互/非尾递归、延迟实参/词法绑定/primed、framecapacity失败、VIEW身份、hostaction visitedtarget检查、mixedsymmetry、syntheticstuttering、CSR管道及CPU/GPU SCC/labels graph对照。6个完整fixture预期结果一致：Base/View/Live通过、真实性质违反exit255、活性反例exit13、递归VIEW显式拒绝exit255。拒绝不计功能支持。未跑合并JVM或全库测试，不宣称历史套件/源码编译问题已修好。

新增通用`GGpuRecursiveWideLaunch`/cfg以Width17000覆盖8192和16384边界、同stream第二launch、递归、显式self-loop、VIEW重复候选。纯CPU68001generated/34001distinct/depth3；GPU逐CPU多重集68000普通edges、34001identities完全一致，VIEW fingerprint/stableID通过。四种memcheck/initcheck/racecheck/synccheck均exit0且0errors/hazards；Nano前6层memcheck exit0/0errors，明确有界。未对完整Nano跑四种sanitizer。racecheck不构成global-memory所有权形式证明，仍依靠索引与stream审计。

容量cfg在最后source调用Keep(100,x)，CPU完整终止（68000generated，因替换该source的两条ignored候选为一条），GPU达到原64frame限制时运行时进入FAILED，Java/native深度均停在1、frontier17000，重试step被拒绝，无部分层提交；不承诺撤销已产生的visited插入，失败会话不可续跑。

初版宽测试在未启用分支也枚举17000区间，触发现有flat evaluator平方级无效choice分配、值堆status5；64-block基线也复现，同一失败日志保留。新fixture把phase0以外定义域显式设为空，与其原Next逻辑等价，不改Nano或生产求值器、不调大heap。初版CPU/失败GPU、修改后CPU和GPU均单独记录。初版统计脚本tuple/list比较错误、CPU容量cfg预期差1、classmanifest schema错误及nvprof包裹time无数据均保留并解释于harness-corrections.json，没有将工具错误计作功能通过。CPU GPU-stage原empty-sum0已保留原文件并改为null，未测得CPU逐层时间不会报0。

## 完整普通性能

预先固定CPU/A/B预热，再AB/BA/AB三对，每对后新CPU，独立进程、普通64/128产物、关闭timeline/nvprof/sanitizer。CPU命令没有GPU执行属性。所有预热/正式样本保留。GPU因还需CPUTypeInvariant、编解码/检查而仍慢于CPU，kernel时间不能代替端到端时间。

| 配对 | 64blocks秒 | 128blocks秒 | CPU秒 | B−A秒 |
|---|---:|---:|---:|---:|
|1|122.75|106.85|31.83|-15.90|
|2|121.92|107.97|31.80|-13.95|
|3|122.65|102.63|31.69|-20.02|

|指标|64blocks|128blocks|CPU|
|---|---:|---:|---:|
|中位秒|122.65|106.85|31.80|
|范围秒|121.92–122.75|102.63–107.97|31.69–31.83|
|MAD秒|0.10|1.12|0.03|
|generated/进程秒|9132.3|10482.7|35222.6|
|RSS峰值范围GiB|2.807–2.831|2.832–2.933|1.710–1.832|

GPU探索层中位117.625→101.911s，按全部generated/端到端wall吞吐9132→10483/s。GPU显存采样峰值13192→13618MiB，增加426MiB；候选普通样本最少2766MiB余量。采样峰值不是所有瞬时分配严格上界；arena是明确计算值。现有身份/层协议和检查范围一致。

候选独立完整trace107.90s（诊断）：generation54.671s/57次、Mark7.485s、CUDAmemcpy0.099s；generation相比基线70.701s下降22.67%，端到端中位下降12.88%。不能把同一次diagnostic同历史或普通CPU时间混算加速比。

候选独立hostobserver完整106.49s，11层partition闭合：native65.290s、CPUedge36.746s、acceptedcheck0.000111s、CSRdrain0.000509s、commit0.001218s、hostother0.002018s。该Javaobserver+普通候选native组合只提供hostpartition，native没有CUDAattempt记录；不将其当完整CUDA账本或普通性能。generation仍第一、CPUsidecar第二、压缩随后；本轮没有第二个优化机制。

## 非递归定向检查

Dijkstra原配置12层、KVStore8层、CoffeeCan32条Init切片+4层均是固定工作量，有界样本不得作完整性质结论。ElevatorMedium为完整14296generated/4122distinct/queue0/depth36，含原始完整活性检查。预热A/B+三对AB/BA/AB，原始markers/工作量全部保留；全部初轮和追加样本的逐层source/generated/accepted/distinct及完成范围标记一致，见nonrecursive-workload-equivalence.json。它是工作量核对，不冒充这些有界模型的完整状态oracle。

|模型|wall A/B中位秒|探索A/B中位ms|范围|
|---|---|---|---|
|CoffeeCan|4.220/4.500|42.957/34.015|固定工作量|
|Dijkstra|6.670/7.140|2010.238/2012.806|固定工作量|
|Elevator|15.600/15.170|7315.138/7070.333|完整安全/活性|
|KVStore|11.340/11.880|6276.274/7304.516|固定工作量|

Dijkstra探索+0.13%（绝对2.57ms），CoffeeCan探索减少8.94ms，wall分别+0.47/+0.28s且原范围重叠、配对方向混合；启动/共享host波动不可隐藏，也不把这些短样本作为等价性证明。Elevatorwall/探索中位下降2.76%/3.35%，不宣称为本候选对非递归模型加速。

首轮KVStore探索中位+16.38%，追加预先固定warmA/B+AB/BA/AB×2共6对，保留初轮。确认批次探索6568.525→6214.020ms（−5.40%），方向反转；wall9.600→10.215s。合并9对wall10.270→10.260s（−0.10%），探索6343.292→6393.037ms（+0.78%），配对探索差−994.76至+2492.39ms，配对wall−1.32至+1.83s。小样本固定seedbootstrap区间包含0，仅作不确定性说明，不是等价性检验。没有分辨出稳定超波动回退，不承诺所有模型零开销；更精细判断需要更稳定host/更长固定工作量。原数据/确认/合并分别在nonrecursive-performance及kvstore-confirmation-summary.json。

## Large扩展性与限制

原始Large已在Medium接受后执行有界8层预算，exit `1`，终止原因 `None`，进程wall约87.388s，GPU采样峰值13618MiB、RSS3.107GiB。最后完整层：

```text
RECURSION_PROBE_LAYER depth=6 sources=28236 source_bytes=16576568 generated=400904 accepted=291240 duplicate_fraction=0.273541796 wall_ms=31184.624225 heap_used_bytes=1051740600 stats=[445662, 322139, 291240, 6, 0, 0, 113139283, 113139283, 0, 0, 0, 0] transfers=[18042328, 507580288, 2624, 13, 239, 45901, 54427637, 24, 322138, 59237964, 6828249, 9199827, 0, 0]
```

失败/停止原文：

```text
Exception in thread "main" java.lang.RuntimeException: generic GPU segmented successor staging failed (status=5, accepted=152775, edgeCount=202572, stateCapacity=262144, edgeCapacity=262144)
```

Large的具体判断：失败status5在源码GPUCheckedTla.cu:3478定义为resident值堆溢出；递归frame/thunk容量映射status9。失败时accepted152775、edge202572低于各262144上限，GPU峰值13618MiB也未触发15500MiB监督限，不是本次walltimeout或CUDA全卡分配失败。第6层Large400904候选是Medium同层65984的6.08倍，accepted291240是45504的6.40倍，值堆峰值113139283words已接近额外134217728words预算；第7层未提交。当前预算已出现实际阻塞，不启动同参数完整运行，也不把失败分配的words全部归给递归。后续需要独立的分段/值构造容量审查。见large-growth-analysis.json。

预算固定240s、显存15500MiB、自身JavaRSS16GiB、heap4GiB、输出2GiB、磁盘余量10GiB；generationarena16384lanes/852.125MiB，visited1048576slots、valueheap额外134217728words、resident131072、accepted/edge262144、outputheap4194304words、share262144均沿用，不延长时限/调大默认容量来代替分析。资源超限终止自有进程组并保留最后完整层；模型结果只有frontier空且检查完整后才能成立。Large不能从本轮有界数据宣称完整通过。

递归VIEW、高阶递归实参、生成递归动作继续保持显式拒绝/NOT_VALIDATED；没有解除保护。未验证MultiPaxos、其他GPU、整库/合并JVM、全部递归内部成本分解。既有活性反例检查可检测canonical-ID接受环但decoded TLC反例重建不可用，本轮未改。共享host、短模型噪声、PCsampling丢样及replay显存成本均是实际限制。

## 重现与交付索引

完整精确argv/environment/cwd每次存于`command.json`，可执行文本为`command.sh`；`run.log`、exit/result、`samples.jsonl`保存资源和外部负载。重现时改用新输出/metadir，禁止覆盖既有证据。`delivery-index.json`保存所有命令/退出码/摘要，`baseline/manifest.json`及candidate128/manifest.json记录source/artifacts；`production-source-delta.json`只比较本轮冻结前后，避免把所有dirty归入本轮。

本轮普通性能执行器：`python3 /data/tmp/nano-medium-next-20261116/ordinary_perf.py`，读取固定performance_plan；已有目录不可重复覆盖。精确某次命令见`pending-gpu/ordinary-3-A/command.sh`、`ordinary-4-B/command.sh`、`ordinary-5-CPU/command.sh`。它们有相同原始配置/检查/JVM容量，CPU去掉所有GPU执行属性。默认产物仍旧，运行新功能必须选择本轮隔离JAR/native配对路径。

GPU完整样本图：`plots/medium-full-pairs.png`及PDF；图只使用普通完整三对/新CPU，不混入诊断或有界样本。
