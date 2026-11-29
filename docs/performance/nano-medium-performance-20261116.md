# Nano Medium GPU 并发与压缩性能实测（2026-11-16）

状态：**接受 candidate64**。已应用最小主机端补丁，生产源码全部691个文件的摘要与最终已测候选源码完全一致；默认dist/native保持原摘要，没有Git提交。Medium完整普通运行中位数319.79→115.26s（−63.96%，2.775倍），完整CPU后继/VIEW/stable-ID oracle及相关sanitizer通过。

本轮确认的首要瓶颈是递归generation的并行度上限，而非压缩重试重新执行递归。最终8-block观测generation区间272.00/272.86s、失败压缩5.43/5.65s；前者仍包含融合检查、身份计算和提交间隙，不等于纯递归周期。非递归模型短样本存在波动，报告保留中位差和全部异常值，不承诺零开销。

证据根目录：`/data/tmp/nano-medium-performance-20261116`。不覆盖默认 dist JAR/native，不提交 Git。任务开始 HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`；保留原有 dirty/untracked 工作。使用 tla-performance-profiling、tla-call-chain-analysis、tla-model-validation。

## 环境与产物

实际 CUDA 设备可用：两张 Tesla P100-PCIE-16GB，每张 56 SM；CUDA 12.4，JDK 12。普通对照统一物理 GPU 1，独立 JVM、4 GiB heap、ParallelGC、FP80、seed1、相同原始 MCNanoMedium 配置及容量。诊断与 sanitizer 另行执行；普通样本中没有并发编译、另一个自有 GPU 任务或 oracle。环境原文见 baseline/environment-commands.json 及日志。

准备阶段比对 691 个生产源码文件与既有已验收 manifest 一致。源码冻结、dirty patch/status、模型/config 和默认产物保护摘要见 baseline/manifest.json。复用的 observer/launch-experiment 均按每个源码和产物摘要核实，来源见各目录 reuse.json、reused-manifest.json；不把历史运行当作本轮测量。

普通基线：`/data/tmp/nano-recursion-20261115/candidate-compaction-abort`；JAR SHA256 `435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a`，native SHA256 `77e3ab9f0fefe18dbdc1cb142fc87d19c42479fceee8dcea1b3e7e34b81c3d64`。

## 调用链与计时边界

```mermaid
sequenceDiagram
    participant J as GpuTlaCheckedFrontier.stepGpuSegmented
    participant N as GPUCheckedKernel.genericFrontierRunGpuSegment
    participant C as gpuSegmentProcessInput
    participant K as genericResidentStepKernel<HasView,HasCalls>
    participant P as GPU root graph compaction
    participant H as CPU sidecar / CSR
    J->>N: dynamicHeap / roots / descriptors
    N->>C: each source descriptor
    C->>K: sequential launches on existing compute stream
    Note over K: fused Next, recursive IR, checks, VIEW, canonical FP/digest, visited
    K-->>C: existing control fence
    loop output compaction capacity retries
        C->>P: Mark / Measure / scan / Assign / Copy / Map
        P-->>C: OK / explicit overflow, reduced chunk
    end
    Note over P: retry never executes Next or inserts visited again
    C-->>J: accepted payload / full edge payload
    J->>H: checks / CSR drain
    J->>N: genericFrontierCommitLayer
    J->>J: publish next frontier only after success
```

源码入口为 GpuTlaCheckedFrontier.java:542，GpuCheckedNativeBackend.java:179，GPUCheckedKernel.java:73，GPUCheckedTla.cu:10121（launch cap），GPUCheckedTlaEvalBody.cuh:15（lane scratch ownership），GPUCheckedTla.cu:3389（scratch capacity/overflow/publication）。scan 的现有同步边界在 GPUCheckedTla.cu:9554 及 10342 周边。

独立观测产物使用开关 TLC_GPU_TIMELINE=1 和 tlc.gpu.checked.timeline=true。CUDA event 均在既有 fence 后读取，不增加 stream/event synchronize；缺失 fence、event error、descriptor/attempt/commit 不完整即拒绝账本。设备事件、主机调用墙钟、CPU partition 分别报告；scan 主机调用嵌套于 attempt，payload 使用另一 stream，不重复相加。

## 已完成的原 8-block 完整诊断

observer8-full exit0：1,120,079 generated / 530,587 distinct / queue0 / depth11；原配置 TypeInvariant、SafetyInvariant 和死锁检查无错误。该配置没有声明活性性质，不宣称验证活性。

CUDA compute-stream 账本：generation 269.234 s、成功压缩 0.510 s、失败压缩 5.598 s，分别占所覆盖的这三类时间区间 97.782%、0.185%、2.033%。generation 包含融合身份/检查以及主机提交间隙，不等于递归本身耗时；也不等于 kernel-active cycles。163 attempts / 51 failed，share overflow 只使值图扫描及压缩重做。

六阶段设备区间累计：Mark 5.984 s / Measure 0.0083 s / scan 0.0053 s / Assign 0.0133 s / Copy 0.0878 s / Map 0.0018 s。scan 主机调用累计 5.996 s，主要包含等待前置 Mark；它不是额外可叠加的 5.996 s。CPU edge decode/sidecar 30.634 s，native 主机墙钟 279.602 s，native 主机区间并集以外未解释 3.682 s，payload 独立 stream 区间 0.069 s，层墙钟累计 310.240 s，进程墙钟 313.82 s。

第 8/9/10 层 generation 分别 58.500 / 80.355 / 82.927 s，失败压缩 1.544 / 1.537 / 0.509 s。此诊断与编译/另一设备诊断并行，不进入普通性能样本。观测开销需另行核对后才能接受最终排序。

## 单一候选机制

只将 gpu-segmented 递归 generation 的上限从 1,024 lanes（8 blocks）扩大至 8,192 lanes（64 blocks，128 threads/block），并在 resident preparation 配对预分配对应帧区。非递归 kernel 和参数/IR/值处理完全不变，非 segmented 路径仍保留原 1,024-lane preparation。

每个 GpuTlaCallData 为 54,536 bytes；帧区从 53.258 MiB 增至 426.063 MiB，增加 372.805 MiB。每个 launch lane 通过 blockIdx.x*blockDim.x+threadIdx.x 独占一个 slice，跨 launch 只在既有同一 compute stream 顺序复用。已有 lane 边界检查、64 frames / 512 thunks、错误传播、visited/稳定ID碰撞政策和层 fail-stop/commit 不变。显存不足仍显式失败；本轮不承诺递归模型没有额外空间成本。

前六层 nvprof 预检（诊断，有界且未完成模型）：8/16/32/64 blocks 的 Next kernel 累计 10.907 / 7.336 / 4.260 / 2.997 s；相同 89,142 generated excluding Init / 63,443 distinct / frontier45,504。不能据此宣称完整运行提速。第8–10层16/32/64-block观测层墙钟分别48.203/62.135/64.145s、30.800/41.350/41.584s、23.192/30.172/30.931s。所有观测都明确有界到第10层，最终结论使用另行普通完整运行。

## 回归与未完成项

新 GGpuRecursiveLaunchLanes 测试覆盖 9,000-source frontier、第二次 launch、帧区复用、VIEW 忽略字段重复候选、显式自循环。纯 CPU 完成 36,001 generated / 18,001 distinct / depth3；64-block 实验产物逐源 CPU 完整后继多重集核对 36,000 条边完全一致，VIEW fingerprint、stable ID 双射/连续性通过。

新鲜纯 CPU Medium 同样完成 1,120,079 generated / 530,587 distinct / depth11。该运行用于语义对照，带并行编译负载，不作为 CPU 性能样本。相关 CPU fixtures 的成立/真实不变量违反/真实活性违反均匹配预期退出码。

主机观测合约：12 Python 账本测试通过，5 C++ modes 通过（assertions + -ftrapv，未运行 UBSan）。没有将这些主机测试标作 GPU 正确性证明。

首轮 Nano8 memcheck 因 RSS 采样器 ps 表头解析错误导致 supervisor 退出，已终止其自有 orphan 进程并保存 monitor-failure.json；其退出码未知，不计通过。早期五个诊断样本 RSS=0 是采样缺失，不是实际零内存；完整 TLC time -v 日志仍可用于 RSS。修复并主机 smoke 后的采样才有效。最初 lanes oracle 没有 CPU sidecar，因观察不到边而拒绝；该缺失观测记录保留，不计功能失败或通过。增加显式 host invariant 的测试后 oracle 才成立。

最终候选原生库 SHA256 为 `60d6a61070e7d70f971c12fa4bb0f50ebe05da323bd3f000da4b525261c56bc5`，JAR 与基线完全相同。两次独立 native 编译返回 0；candidate64 用时 1,144.34 s，launch-observer 用时 1,122.25 s，完整 NVCC argv 及 ptxas 原文均保留。81 个 device function 的指令字摘要与所有资源字段完全一致，只忽略 dump 中 source-path identifier 元数据；没有新增寄存器/local/栈资源。recursive Next kernel 为 REG255 / STACK UNKNOWN / SHARED0，静态无法给出其完整栈需求，不宣称无 spill。

最终 native 完整 oracle 在 8 GiB heap 下完成：depth11 / distinct530587 / CPU普通后继1120078 / GPU普通后继1120078 / stable_id_bijection=true，exit0。它逐实际 GPU 完整代表核对 CPU TLC 后继多重集及所有目标 VIEW fingerprint，包含已访问目标；没有让 CPU oracle 决定 GPU visited。普通 generated 包含1条Init。原 4 GiB oracle 在完成第9层后于第10层 GC overhead OOM，堆栈位于观察工具规范化字符串；失败原始日志保留，8 GiB只用于oracle，性能实验仍4 GiB。8 GiB oracle耗时456.84 s、RSS峰值7.37 GiB；这不是模型普通性能。

32 个独立 JVM 回归进程全部exit0：直接/相互/非尾递归、惰性实参、词法绑定、primed、深度耗尽/层失败、VIEW/visited身份、host action对已visited目标检查、mixed invariants、synthetic stuttering、CSR管道、CPU及GPU graph/SCC标签对照。没有运行合并JVM套件。重新用当前源码编译选中的测试及oracle/helper类，所有实际使用class字节摘要一致；helper classpath无生产类覆盖。fixture完整运行保留真实不变量违反（GPU exit255，异常明确 invariant0 violated）、真实活性违反（exit13，接受环）和递归VIEW明确拒绝（exit255）；拒绝不记作功能支持。

9,000源状态新fixture在8/16/32 blocks的memcheck均0 errors；最终64-block候选四种memcheck/initcheck/racecheck/synccheck均exit0且0 errors/hazards，另Nano完整前六层memcheck exit0、0 errors。它们验证实际高lane路径及复用，racecheck不构成global memory所有权的形式证明，索引/stream代码审计仍必要。最终候选nvprof实际前六层Next grid为1,1,1,2,19,64,56，block128，7次调用，Next累计2.938s（诊断，不是完整性能）。

8→64 blocks的前六层nvprof metric诊断，SM activity最大12.783%→75.757%；achieved occupancy最大0.054719→0.053214，简单跨调用平均0.038862→0.032524。后者不是按耗时加权，不能与SM activity混淆。说明更多SM得到工作，不意味着每SM occupancy改善。

非本任务的外部CPU TLC进程pid41867在本轮中途由用户终端启动，4workers /16GiB heap /独立ABA模型。完整保留该进程，不改调度；性能系列记录external Java RSS与host CPU ticks。本轮结论限于同机共享host上的平衡对照，不声称整机独占。

以上普通完整计时、定向退化检查及8-block完整观测开销对照均已完成，详见后文。此前合并 JVM 套件失败和全库测试编译问题不在本轮修复范围，没有笼统声明全套通过。

递归 VIEW、高阶递归实参、递归生成动作仍保持既有明确拒绝；不把拒绝路径当作支持通过。Large 本轮未进行完整运行。


## 普通完整 Medium 性能验收

在所有自有编译、observer、sanitizer 和其他 GPU 负载结束后，物理GPU1使用新独立JVM。预先固定顺序为 warm A/B、AB/BA/AB；A为已验收8-block普通产物，B为最终64-block普通产物，不携带内部timeline、nvprof或sanitizer。原模型/配置、JVM4GiB、ParallelGC、FP80、seed1、容量完全一致。用户外部4-worker CPU检测持续运行，保留并采样，属于共享host实验。

| 样本 | A 秒 | B 秒 | B−A 秒 |
|---|---:|---:|---:|
| 预热，不计统计 |319.59|120.54|−199.05|
| AB |319.79|114.59|−205.20|
| BA |322.27|115.26|−207.01|
| AB |317.62|120.16|−197.46|
| 正式中位数 |319.79|115.26| |
| 正式范围 |317.62–322.27|114.59–120.16| |
| MAD |2.17|0.67| |

中位数端到端耗时下降63.96%，速度为2.775倍。三个配对收益均远超本组样本波动。所有8次完整原始配置exit0，generated1120079 / distinct530587 / queue0 / depth11，无安全性和死锁错误。配置未声明活性，不宣称Nano活性通过。

探索层墙钟中位数315.902→111.656 s，native墙钟284.696→80.976 s。第8/9/10层普通层墙钟中位数为68.064/91.372/92.715 s→24.185/29.634/30.902 s。按完整进程wall计generated吞吐3502.5→9717.8/s。这些是模型探索操作计数，不是独立状态值吞吐或单kernel吞吐。

GPU采样峰值12818→13192 MiB（+374 MiB），帧区理论增加372.805 MiB，与实测相符；16GiB卡最少约3192MiB余量。Java进程RSS正式样本A2.759–2.958GiB、B2.889–2.926GiB。峰值以nvidia-smi定期采样和time-v RSS记录，不是每次瞬时分配的严格上界。

64-block完整观测开销对照为预定plain/off/on/on/off/plain：115.14/119.26/117.81/121.81/120.00/122.00s。plain中位118.57、off119.63、on119.81s；on−off配对−1.45/+1.81s，不能分辨出稳定的开关额外开销。on账本完整性均通过；不把观测产物当作普通性能产物，也不声称零观测开销。

两次最终64-block完整观测generation区间69.812/70.338s，失败压缩5.874/6.389s。以第一次覆盖compute区间为分母，generation91.94%、失败压缩7.74%、成功压缩0.33%；CPU edge sidecar约30s。压缩份额升高来自generation显著缩短，失败压缩本身没有被本候选优化。generation内递归IR、调用帧、惰性实参、值复制与FP/digest/visited各自份额依然未知。本轮没有第二个性能机制，也没有声称已消除全部GPU性能差距。历史CPU32.84s仅作背景，新CPU语义运行不作为重复性能对照。

## 其他模型的定向退化检查

均使用同一GPU1、JVM4GiB、原输入和容量、独立进程，普通产物关闭内部观测；warm A/B+AB/BA/AB。Dijkstra为原模型12层，KVStore为8层，CoffeeCan为原配置的32条Init切片+4层；三者明确是固定工作量，不代表完整模型检查。Elevator Medium从64条Init跑到queue0、generated14296 / distinct4122 / depth36，含原始完整活性最终检查。

| 模型 | 首轮总墙钟A/B中位秒 | 首轮探索A/B中位 | 完成范围 |
|---|---:|---:|---|
| Dijkstra |7.72 / 7.58|2015.98 / 2023.65ms|固定12层|
| KVStore |10.90 / 12.91|6792.74 / 5993.53ms|固定8层|
| CoffeeCan |4.38 / 4.86|29.57 / 32.34ms|部分Init+4层|
| Elevator |16.32 / 14.08|7121.06 / 6547.29ms|完整安全/活性|

首轮KVStore总wall偏慢但探索偏快；CoffeeCan候选一次探索1118ms远高于通常约30ms。因此明确追加各6对预先固定AB/BA/AB重复顺序，保留原始全部样本，没有删除异常值。确认批次KVStore总wall中位10.685/10.760s（+0.70%），原探索方向反转为6194.18/6885.78ms（+11.17%），配对探索差−1553.78至+1968.75ms。CoffeeCan总wall中位4.165/4.255s（+2.16%），探索31.82/42.69ms（+34.14%，绝对约10.86ms）；其中基线也出现298.81ms延迟，候选另有286.53ms延迟，配对探索差−266.81至+258.32ms。

合并首轮与确认批次，每种产物各9个正式KVStore/CoffeeCan样本，总wall中位分别+0.56%/+2.86%；探索中位分别+6.40%/+24.07%。这些探索百分比不能隐去，短样本及延迟离群使其方向和幅度不稳定，现有样本未分辨出超过观测波动的一致回退，也不能证明零开销。Dijkstra探索+0.38%且在范围内，Elevator本组探索约−8.06%，不把非递归探索波动宣称为优化收益。原始、确认及合并统计全部保留于nonrecursive-confirmation-summary.json，需更精确的极小幅度回归判断时应在host更稳定且固定更大工作量下预注册更多样本。

设备指令与资源完全一致为代码证据，不能取代上述实测。该主机修改只对gGenericHasCalls路径生效，非递归模型不分配帧区、不加入多字循环或同步；不同递归模型则确实承担增加的显存成本。没有修改全局容量、batch、GC或检查默认值。


## 可重复执行与范围

每次运行保存command.json、command.sh、run.log、result.json、samples.jsonl，索引delivery-index.json包含退出码、原始日志摘要、环境/输入/脚本摘要；baseline/manifest.json保存691文件和默认产物保护摘要，candidate64/manifest.json保存最终候选对应源码和产物摘要。最终source delta单独对本轮冻结基线比较，不以Git HEAD差异冒充本轮修改。

普通完整A/B命令生成与执行器：`python3 /data/tmp/nano-medium-performance-20261116/ordinary_perf.py`。它使用已固定ordinary-sequence.json，运行目录拒绝覆盖；完整精确argv应复制每次command.sh到新的输出目录再复现，保留原证据不可覆盖。普通JAR与native必须配对使用，默认dist仍是原来的产物。

分层观测：`python3 /data/tmp/nano-medium-performance-20261116/run_experiment.py NEW_NAME --product launch-observer --blocks 64 --observe --layers 10`；此命令明确有界，不能作为完整结论。普通候选完整运行：`python3 /data/tmp/nano-medium-performance-20261116/run_experiment.py NEW_NAME --product candidate64`，原Medium配置、所有检查与容量与记录一致。

资源监督：每次执行时间1200s（个别明确诊断预算另列）、自身Java RSS16GiB、GPU15500MiB、输出2GiB、磁盘余量至少10GiB；超限终止自有process group，保留最后完整层，不将终止当通过。监控异常也会终止并回收自己的process group，不干预外部进程。GPU峰值为采样值；arena实际分配量按类型与lane数计算。其他既有递归metadata路径仍按其原规则ensure更大frame arena；426MiB是本轮Nano generation配置的测量，不能当作所有递归组合的统一上限。

最终结论的限制：未运行Large完整检测，未对MultiPaxos作本轮性能承诺；未完成所有递归内部子阶段归因；未运行完整Medium的四种sanitizer（高lane fixture四种+Nano前六层memcheck已通过）；未运行全库或合并JVM套件。递归VIEW、高阶递归参数、生成递归动作保持明确拒绝，NOT_VALIDATED。GPU native安全性违规仍可能以exit255通用异常上报，fixture原异常语义没有改变。现有活性反例仍有canonical-ID环已检测而TLC解码反例重建不可用的既有限制，本轮不改变它。


其他模型配对不确定性的补充核查：保留9对配对差，固定seed20261116作20,000次配对bootstrap，探索性95%区间均跨0（KVStore wall−0.46至+0.97s、explore−915至+1385ms；CoffeeCan wall−0.33至+0.48s、explore−8.27至+258.32ms）。这是小样本共享host的探索性分析，不能当作等价性检验，也不能证明没有回退。详细差值/MAD/区间见paired-uncertainty.json。

普通三对图：`/data/tmp/nano-medium-performance-20261116/plots/medium-full-pairs.png`，另有PDF；图仅展示完整普通验收样本，未混入profiling或有界样本。


所有generation event报告的是计算流上完整generation区间，包含同一descriptor中顺序launch之间的主机提交间隙；不声称它等于全部活跃kernel周期。独立nvprof前六层给出实际kernel时间/launch形状并验证单变量扩展趋势；没有对完整模型每个kernel活跃周期作单独完整归因。计时完整性验证证明记录闭合及边界一致，不把这个计量口径限制隐藏在“递归占比”里。

已验证硬件/构建范围为本机P100、sm_60、CUDA12.4、JDK12；未对其他GPU架构或驱动组合作性能承诺。


## 最终8-block观测开销与选择决定

在所有其他自有GPU任务结束后，按预先固定plain/on/on/plain执行四次完整原始Medium。普通319.58/322.39s、观测开启317.77/320.03s，全部exit0、相同1120079 generated /530587 distinct/queue0/depth11。on−plain配对−1.81/−2.36s，观测产物未显示超出这组测量波动的减速；这个结果不证明观测“零成本”。两次on完整ledger均通过descriptor/attempt/halving/payload/commit与时间分区检查。

两次完整8-block generation区间272.0048/272.8636s，成功压缩0.4310/0.5081s，失败压缩5.4279/5.6498s。首个控制观测generation占所覆盖compute区间97.891%、失败压缩1.953%；scan主机调用5.759s为嵌套时间，CPU edge sidecar30.496s，native未解释主机区间3.240s。attempts166/165、失败51/52，不要求不同并发下按代表状态/编码划分得到相同attempt数。正确性由所有后继多重集/身份oracle和最终结果验证。

这与64-block控制观测generation约70s、失败压缩仍约6s，以及分层8/16/32/64趋势共同支持：**本轮应优化generation并行度，压缩不构成原基线的首要耗时。**原8-block上限配套1024个独占lane frame slices，是必须配对调整的容量保护，不能直接删掉；64-block候选同时扩大到8192 slices，保留lane边界检查。

接受候选的依据是完整语义oracle、错误/容量与提交回归、必要sanitizer、同机同配置三对端到端普通收益，以及device code/resource完全一致和定向其他模型对照。候选的额外成本是本配置增加约374MiB显存；不能宣称其他递归形状同样提速，也不能将非递归小样本波动解释为零开销证明。

实际源码修改位置：`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5102`（帧区preparation）和`:10125`（launch capacity）。回归模型为`/root/tlaplus-gpu/gpu_generic_tests/GGpuRecursiveLaunchLanes.tla`及同名cfg。相对于任务开始的dirty基线，只修改该生产文件的这两个位置，新增回归模型与本报告；之前IR/VIEW/CSR/布尔物化/CHOOSE/递归工作全部保留。没有新增执行引擎、visited、身份或图；CPU解析/Init、GPU Next/VIEW/canonical FP+digest/visited/stable ID、共享CSR/SCC/tableau及层提交协议均保持。

最终决定见decision.json；源码对应与默认产物保护见final-production-source-delta.json、protected-artifacts-check.json；完整运行/命令/环境/原始日志摘要和退出码索引见delivery-index.json。实际可用的已验收隔离产物为`/data/tmp/nano-medium-performance-20261116/candidate64/current.jar`及其`native/libtlc_gpu_checked_semantic.so`。
