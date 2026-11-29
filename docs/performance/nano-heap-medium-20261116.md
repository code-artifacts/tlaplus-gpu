# Nano Large 值堆诊断与 Medium 解码优化（2026-11-16）


最终决定：**容量修复接受为显式启用（默认关闭）；性能候选接受；Large未完整完成。** names单机制普通完整Medium中位数106.48→99.15s（减少6.88%），新纯CPU29.68s，GPU仍为CPU的3.341倍。显式分段8192解决已复现的第7层值堆阻塞，Medium分段成本另测为+11.92%，不是默认启用的提速机制。

证据目录：`/data/tmp/nano-heap-performance-20261116`。使用 `tla-performance-profiling`、`tla-call-chain-analysis`、`tla-model-validation` skills。最终独立结论、普通测量表和源码集成核验见后文。

## 冻结版本和执行环境

HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`。冻结时 691 个生产源码文件逐一匹配先前已接受的 128-block manifest；在核对源码清单及 SHA256 后复用其普通 JAR/native。全部既有 dirty/untracked 工作保留，无 Git 提交。原始 Nano TLA/cfg、默认 dist JAR 和仓库根目录 native 均保存保护摘要；本轮产物在独立目录构建。

Linux `3.10.0-1160.108.1.el7`，JDK 12+33，CUDA 12.4.131，driver 550.54.15。两张 Tesla P100 16GB/56SM 可用；普通性能全部使用物理 GPU1，UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`。诊断使用的设备分别记录在每次 command.json。普通 JVM 为 `-Xms128m -Xmx4g -XX:+UseParallelGC`，worker1，FP80，seed1，原始 Medium 配置；oracle 使用较大 Java heap，明确排除在普通计时之外。

用户原有 CPU TLC 进程 PID44403 持续存在，没有停止、修改调度或写其目录。普通性能期间没有并发的自有编译、oracle 或其他 GPU 作业。每次资源样本记录共享主机负载；结果限定此共享主机环境。

|产物|JAR SHA256|native SHA256|
|---|---|---|
|baseline128|`435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a`|`0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085`|
|capacity，只有分段|`5ae56039829f91d6f61e40aba4d0d9cb889e070e4c5e6485b790c85b148010ed`|同 baseline|
|names，只有解码优化|`84138371ae478b3392291b413a0968a2d8ba1eac3996a092d5a45809222bb69f`|同 baseline|
|integration，两项互操作|`231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e`|同 baseline|
|observer，独立观测|`899f1d2268fe485a2a4ef3ae557af9d49a1ba5e290105571423c93da0a3ac637`|`3425ba314fc2b1fed21461905d524b335e9ca54dedcbe5f0df104d751eb3beb4`|

capacity、names、integration 的 Java 修改均从冻结源码分别编译，以对应类替换冻结 JAR 内同名类，记录编译命令、类文件及全源码摘要。native 字节完全一致，设备指令、grid、寄存器及帧区没有因这两个候选变化。observer native 单独编译 exit0，耗时1375.375s；不作为普通性能产物。

保护摘要：默认 dist JAR `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383`；根目录 native `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f`。模型和配置摘要见 `baseline/manifest.json`。

## Large status=5 的实际根因

实际调用链如下，函数均来自本次冻结 checkout：

```mermaid
flowchart TD
    A[GpuCheckedAutoFrontier.step] --> B[GpuTlaCheckedFrontier.stepGpuSegmented]
    B --> C[GpuCheckedNativeBackend.genericFrontierRunGpuSegment / JNI]
    C --> D[gpuSegmentProcessInput]
    D --> E[genericResidentStepKernel]
    E --> F[Next / recursive IR / genericCheckedStageExplicitEdge]
    F --> G[GPU checks then VIEW FP64 + digest]
    G --> H[checkedFindOrInsertFingerprint / stable ID]
    E --> I[gpuTlaAllocWords]
    I -->|IR heap status7 to successor status5| J[generation fence / control / RuntimeException]
    J --> K[runtime FAILED; no layer commit; retry refused]
    H --> L[ordinary / accepted value compaction]
    L --> M[Java processEdgeBatches / assigned checks / CSR drain]
    M --> N[genericFrontierCommitLayer]
    N --> O[Java publish frontier]
```

源码锚点：`GPUCheckedTla.cu:2473` 为 `gpuTlaAllocWords`，`:3487` 为 `gpuTlaSuccStatusForEval`，`:6098` 为边检查/身份插入，`:9907` 为 `gpuSegmentProcessInput`，`:9949` 为 sourceTop，`:10234` 为 generation 后控制读取，`:10797` 为 commit。Java 原始入口/提交在 `GpuTlaCheckedFrontier.java` 的 `stepGpuSegmented`。完整关系记录于 `call-chain-audit.json`。

耗尽的是 `gGenericHeap + gGenericHeapTop`，单位为 **64 位字**，偏移为 int。它与递归调用帧 arena、两个输出压缩堆分别分配。池内包括固定 Init/常量前缀、当前 descriptor 的整个动态输入值图，以及该 descriptor 全部 generation launch 所产生的临时值和候选值；被丢弃候选的中间值也占用空间。按 descriptor 重置到 `fixedPrefixWords + dynamicWords`，并非每个 kernel launch 重置。前一 descriptor 的输出先压缩、消费，下一 descriptor 才可复用临时堆。

原始128产物有界重现 status5，exit1，86.558s，最后完整提交6层。独立 observer 捕获第7层首个失败分配：

|字段|实测|
|---|---:|
|descriptor source_base / sources|0 / 23,095|
|固定前缀|69,298 words = 554,384 bytes|
|输入动态值图|1,622,849 words = 12,982,792 bytes|
|sourceTop|1,692,147 words|
|池容量|134,287,026 words = 1,074,296,208 bytes|
|配置额外容量|134,217,728 words|
|首次失败保留 offset / request|134,287,021 / 7 words|
|当时剩余|5 words，请求超过2 words|
|累计 high water，含失败 atomic 保留|134,307,110 words|
|CUDA free / total|2,779,906,048 / 17,059,545,088 bytes|
|accepted / edges|151,993 / 205,356|

因此是软件池上限；当时 CUDA 仍有约2.589GiB空闲。没有 CUDA allocation 错误，也未达到递归帧上限。`atomicAdd` 失败后 top 仍增加，其他线程可提前停止，**high water 既包含失败保留，也不是完整需求估计**。不能据此推算恰好需要多大堆。

没有发现本次输入中 descriptor 间未重置或跨 descriptor 泄漏；同一 descriptor 内使用单调分配器是现有生命周期。没有改分配器回收机制。分段新算术使用 long 计算 descriptor 个数并检查 root 区间/数组边界；实际 heap top 远小于 INT_MAX。本轮没有证明原分配器对任意 INT_MAX 规模请求安全，未以本次数据冒充通用最大容量证明。

错误由 IR heap7 映射为 successor5，经 generation fence/control 返回 Java，进入 FAILED，发生在完整层提交之前。失败现场 Java 已提交统计仍停6层，而 native visited/ID 可能已有该层部分插入。测试明确验证失败会话拒绝再次 step；没有声称回滚 native 副作用，**不重跑失败 generation 段**。

## 容量方案：生成前显式分段

capacity 只改 `GpuTlaCheckedFrontier.java`，增加 opt-in 属性：

```text
-Dtlc.gpu.generic.gpu.segment.generation.max.states=8192
```

默认0沿用原 descriptor。正数仅支持既有 gpu-segmented 前端，在任何 generation 副作用之前将 source root 区间切成至多指定状态数的 descriptors。保持原 source 顺序、sourceBase、完整根和 immutable 输入堆引用；不重编码状态，不 CPU 去重，不创建新的 visited/ID，不改 native/IR/JNI格式。分段 helper 检查维度、负数、root interval 溢出、descriptor数量及Java数组范围。只有启用时才遍历/分配新 descriptors，默认路径只选择原输入。

每个子段在现有 native 协议内完成生成和压缩后才开始下一子段，层内所有子段完成并通过检查后才提交。标签/CSR和稳定ID保持全会话共享。容量不足仍 fail-stop。8192是本轮显式资源方案，未设为全局默认，也不保证任意未来层或模型都够用。

Large 继续执行结果：

|运行|退出/时间|结果|
|---|---|---|
|原128，目标7层|1 / 86.558s|第7层status5，最后提交6|
|分段8192，原1M visited|1 / 265.295s|越过原heap点，后续status1；accepted30,551、edges92,578均未达262,144 staging上限，调用链定位为1,048,576-slot visited插入容量。未直接导出全slot快照|
|分段8192，显式4M visited，目标7层|0 / 189.079s|第7层完整提交，累计1,724,687 distinct，frontier1,402,548|
|分段8192，显式8M visited，目标8层|143 / 721.889s|720s预算终止，最后完整提交7；未完成第8层|

第7层291,240个源生成1,993,656个普通后继，接受1,402,548个新VIEW身份。4M预算运行峰值 heap73,417,844words，GPU13,678MiB，RSS4,647,260,160bytes；8M运行第7层计数相同，整次GPU峰值13,758MiB、RSS5,609,811,968bytes。第8层预算前没有再次观察到status5，不等于已证明全层容量充足。

visited显式4M/8M是独立资源预算，未改默认值。每slot约8-byte FP、8-byte digest、4-byte稳定ID，另有页指针/计数器；1M/4M/8M主体分别20/80/160MiB。128-block递归帧区维持16,384lanes、893,517,824bytes，64frames/512thunks，均未变。完整Large的visited、host frontier、输出和最终总耗时需求仍未闭合；不继续单纯延长超时。

## Medium 新时间账本

独立可关闭 observer 完整运行108.08s、11层闭合，生成1,120,078条普通边，163次压缩尝试、53次失败。CUDA事件的compute-stream区间和host墙钟分开；payload另一个stream可重叠，scan主机调用嵌套于attempt，均不重复求和。

|项目|秒|口径|
|---|---:|---|
|generation|55.192348|compute stream区间，含Next、递归IR、GPU检查、身份/visited|
|成功压缩|0.506947|compute stream区间|
|失败压缩|6.736891|compute stream区间|
|native总体|66.739478|host墙钟，包含上述设备等待|
|CPU边解码和既有检查|35.969237|host独立分区|
|accepted检查|0.000092|host独立分区|
|CSR drain|0.000653|host独立分区|
|commit|0.000935|host独立分区|
|其他host|0.001896|host独立分区|
|层总墙钟|102.712291|11层总计|
|native未覆盖host区间|3.535612|已知区间并集以外，包含控制/JNI/其他kernel和等待|
|scan主机调用|7.128380|嵌套，包含前置Mark等待，不再相加|
|payload传输|0.070803|另一个stream，不加到compute占比|

Mark/Measure/scan/Assign/Copy/Map设备区间分别7.104046/0.008564/0.018327/0.013321/0.088873/0.001861s。所有53次失败都是SHARE_OVERFLOW：edge42次5.297072s，accepted11次1.439819s。重试只重复扫描、压缩、搬运，**不重算Next/递归/性质/身份或visited**。

新普通native的独立nvprof完整trace（105.32s诊断）测得实际generation kernel54.957695s/59launch，Mark7.360735s，memcpy0.099558s，其他设备0.119703s。它与完整事件账本相符：最大已知单项仍是融合generation，其次host边处理，再次压缩。本轮没有增加grid。

独立的lane0/block、clock64采样仅覆盖确定的少量线程，记录inclusive区间：edge staging11.579%、GPU invariants1.460%、VIEW/FP/digest5.701%、visited insert0.004899%、IR求值22.374%、调用locals复制10.490%。这些是**采样线程generation elapsed的比例**；invariants/身份位于edge内，locals位于IR内，IR也包含检查/复制，彼此重叠且受线程调度、分支差异影响。不能相加，不能外推完整kernel，更不能说是纯递归占比。choice walking、值比较/分配、延迟实参细项等仍未完全分离。

observer off/on/inner单次完整诊断分别107.29/108.08/100.63s；它们只作一致性和开销范围检查，不能证明零开销或负开销。普通计时使用无观测产物，全部诊断单列。没有重复有严重丢样的历史PC sampling/replay；本轮不声称新硬件指标定量拆分了整个kernel。

## 最小性能机制：复用已注册的规范字段名

JFR在新基线上发现主线程反复执行 `SemanticDecoder TAG_RECORD → UniqueString.uniqueStringOf → synchronized InternTable.put`。baseline完整JFR107.86s，主线程1331samples（96截断），188个top frame位于InternTable.put，218个inclusive样本经过UniqueString；names独立JFR97.84s，1114samples，分别降为8/8，host edge partition38.273→29.424s。采样数量不当作精确秒数，JFR运行不混入普通样本。

names只改 `CheckedValueEncoder.java`：现有 `SEMANTIC_STRINGS` 从保存String改为保存已注册的canonical UniqueString。注册阶段驻留一次，TAG_RECORD解码直接取得同一token，TAG_STRING复用既有StringValue(UniqueString)构造器。字符串ID、token、字符表和碰撞检查保留；decode仍为每个状态分配独立容器/Value，没有缓存完整状态或共享可变解码值。无需native、wire、IR、CSR格式变更。UniqueString运行时重置未新增支持；实际生产调用只有类静态初始化，TLC内重置代码仍注释，现有合并JVM生命周期限制未宣称修复。

此机制减少既有CPU sidecar的冗余工作，不改变检查分配。CPU继续解析/Init及既有TypeInvariant；GPU继续Next/递归、SafetyInvariant、完整代表上的VIEWFP/digest、visited与稳定ID。被VIEW忽略字段仍保留并参与Next和检查，检查先于去重。canonical-ID共享图、CSR/SCC/tableau和完整层提交协议保持原样；没有CPU去重驱动GPUvisited，没有改变碰撞政策，也不把双摘要当成无碰撞证明。

## 语义及失败验收

capacity、names、integration分别通过完整Medium独立CPU后继**多重集**oracle，exit0，耗时503.592/446.819/504.729s（诊断）。对每个实际GPU完整代表调用纯CPU求后继，逐值精确比较含重复/已visited/VIEW忽略字段的1,120,078条普通边，同时核对CPU VIEW FP80、正值连续ID、规范VIEW↔ID双射和visited覆盖。oracle不驱动GPUvisited。并发稳定ID整数不要求跨进程一致。

Medium完整CPU和GPU为1,120,079 generated（含1Init）、530,587 distinct VIEW identities、queue0、depth11，TypeInvariant、SafetyInvariant、死锁无错误。原cfg没有声明TemporalInvariant/WF/SF等活性性质，**没有Nano活性通过结论**。

Large有界精确oracle完成前6层后，从第6层已提交frontier选择24,577个源，覆盖8192边界及不整除尾段，保持输入图不变，仅切root区间；CPU/GPU累计584,135条普通后继精确相等（前6层445,662条，加选择源第7层138,473条），421,740IDs/VIEWFP/双射检查通过，exit0、219.054s。它是选择源的有界后继差分，未冒充第7层全部后继oracle或完整Large参考。

新增主机回归：source分段10,000随机试验、3,402,830,987个root状态区间覆盖，无gap/overlap，非法维度/INT溢出拒绝；字符串注册Unicode、并发、嵌套roundtrip、token、解码对象独立性及注入碰撞拒绝均通过。相关测试作为独立main保留，命令和日志列入索引。

每个候选32个独立JVM执行，共64项全部exit0，覆盖直接/相互/非尾递归、primed/延迟实参/词法绑定、frame容量、VIEW16项、命名函数、host检查失败不提交、已visited目标检查、对称与synthetic stuttering、CSR管道及CPU/GPU标签/SCC图。合并JVM套件及全库未运行，已知历史编译/合并问题未声称修复。

`GGpuRecursiveWideLaunch`原始fixture，Width17000，capacity选4093非整除子段，覆盖同stream多descriptor/多launch、递归、VIEW重复候选及普通self-loop。完整CPU/GPU68,000条普通边、34,001身份、depth3逐值相等。capacity memcheck/initcheck/racecheck/synccheck全部exit0、0errors/hazards；names plain和memcheck通过，names init/race/sync没有重跑，因Java-only修改/native与执行区间相同而明确记NOT_RERUN。没对完整Nano运行四种sanitizer；racecheck不替代global-memory所有权审计。

低heap强制status5及后段frame失败验证runtime FAILED、最后完整层不变、再次step拒绝；不承诺撤销部分visited。短失败运行显存采样峰值0表示监控未捕获瞬时分配，不能解释为没分配。observer12项Python和5种C++mode通过，-ftrapv/assertions，未运行UBSan。

递归VIEW、高阶递归实参、生成后继中的递归动作继续显式拒绝/NOT_VALIDATED；拒绝路径不算递归功能通过。MultiPaxos、其他GPU、全库、合并JVM和完整Large CPU oracle均未验证。本轮没有扩展这些能力。

## 重现、资源边界与证据

每次完整argv/environment/cwd在对应目录的 `command.json`，可执行形式在 `command.sh`；`run.log`、`result.json`含退出码/统计，`samples.jsonl`含显存/RSS及外部负载。所有摘要收录最终 `delivery-index.json`。重现时必须使用新的输出/metadir，避免覆盖证据。

Large根因：`pending-gpu/large-observer-failure7/command.sh`；修复层：`pending-gpu/large-capacity8192-hash4m-bounded7/command.sh`；下一层预算停止：`pending-gpu/large-capacity8192-hash8m-bounded8/command.sh`；边界oracle：`pending-gpu/large-capacity8192-boundary-oracle/command.sh`。

Medium性能：`pending-gpu/ordinary-names-2-baseline/command.sh`、`ordinary-names-3-names/command.sh`、`ordinary-cpu-3/command.sh`。CPU命令完全不携带checked-auto等GPU执行属性。capacity测量使用capacity-only JAR及显式8192，names普通测量没有分段属性，互不混入归因。integration全量oracle8192及默认分段关闭plain只作互操作验收，排除在单机制性能对比之外。

普通每次360s、Large下一层720s、GPU15,500MiB、自有JavaRSS16GiB、单次输出2GiB、磁盘可用至少10GiB；oracle预算另见各command，Javaheap8–10GiB。资源监督终止仅停止自有进程组，保留最后提交层。固定heap和帧区失败继续显式传播。资源采样不构成瞬时峰值严格上界。检测只有frontier为空且要求检查全部完成才成立，预算停止不算通过。

运行器遗留 `command.json.full_model_verified=false` 是启动计划占位，实际完成以exit、`result.json.full_complete`、frontier/queue及oracle日志共同核对，见completion-metadata-audit.json。初版host测试缺Gson classpath、observer构建转换断言、profile host测试漏--output等工具问题均保留日志并用正确命令重跑，未计为模型通过。

## 完整普通性能及分项核对

预先固定AB/BA/AB，独立进程、诊断关闭，保留预热及全部样本。names之前A/B预热，capacity之前增加B预热，A已有本轮多次预热/测量；每对names后补测新CPU。下表都是原Medium完整检测，计数/深度/检查范围一致。单项候选分开构建、分开测量，不将合并运行作为单项收益证据。

|配对|names基线秒|names候选秒|新CPU秒|候选−基线秒|
|---|---:|---:|---:|---:|
|1|108.23|100.08|26.94|-8.15|
|2|106.48|96.29|29.94|-10.19|
|3|105.71|99.15|29.68|-6.56|

|指标|baseline128|names|纯CPU|
|---|---:|---:|---:|
|中位秒|106.480|99.150|29.680|
|MAD秒|0.770|0.930|0.260|
|范围秒|105.710–108.230|96.290–100.080|26.940–29.940|
|RSS峰值范围GiB|2.806–2.961|2.886–2.981|1.703–1.793|

按generated/完整进程秒，中位吞吐10519.1→11296.8/s；层探索中位101.806→93.257s。显存采样峰值均13,618MiB，无额外device buffer。候选GPU/新CPU中位时间比为3.341，仍有显著差距。

三对native墙钟分别67.128→66.955、66.338→65.889、67.391→67.004s；非native层墙钟35.697→27.905、35.422→26.346、34.415→26.253s。这与JFR的重复驻留消除吻合，主要收益位于host解码/检查分区，不能宣称generation本身加速。本轮性能优化后仍保留融合generation第一、host边处理第二、失败压缩第三的排序；未重新用候选CUDA事件把全部内部细项精确拆开。

显式capacity-only分段代价：

|配对|不分段秒|分段8192秒|B−A秒|
|---|---:|---:|---:|
|1|109.06|119.90|+10.84|
|2|108.93|125.90|+16.97|
|3|107.93|121.91|+13.98|

中位108.93→121.91s，增加11.92%；范围107.930–109.060 / 119.900–125.900s，MAD0.13/2.01s。显存固定池总分配不变，峰值均13,618MiB，降低的是descriptor内临时值高水位，不能声称减少固定cudaMalloc总量。源分段带来更多descriptor处理/输入搬运，并限制每段可用launch宽度；没有用它替代已接受的128block默认。

## 非递归最终公共路径检查

预先固定A/B预热及AB/BA/AB三对，A为baseline128，B为integration且分段默认0。此组验证最终公共Java路径，Nano两个单项收益仍由上面各自独立对照归因。所有32个预热/正式进程exit0，全部同模型逐层sources/generated/accepted/distinct、范围和检查配置markers一致。Dijkstra12层、KVStore8层、CoffeeCan32Init切片+4层是固定工作量，未作完整检测结论；ElevatorMedium完整安全/活性检查，14,296generated/4,122distinct/queue0/depth36。

|模型|进程A/B中位秒|A/B范围秒|探索A/B中位ms|探索变化|范围|
|---|---:|---|---:|---:|---|
|Dijkstra|6.230/7.370|5.890–6.750 / 4.700–8.440|1998.336/2002.182|+0.19%|有界|
|KVStore|9.920/9.690|9.490–9.960 / 9.060–10.890|6397.230/6099.139|-4.66%|有界|
|CoffeeCan|4.080/4.420|3.390–4.420 / 4.310–4.560|28.487/28.848|+1.27%|有界|
|Elevator|14.700/14.400|14.510–16.200 / 14.330–16.840|7300.325/7330.230|+0.41%|完整|

完整样本、MAD、配对差值和资源峰值在nonrecursive-performance/summary.json及nonrecursive-paired-analysis.json。短模型的进程时间含解析/JIT/初始化/清理且共享host波动明显；不能仅凭三对中位数作零开销承诺。

初轮Dijkstra/CoffeeCan进程中位分别+18.30%/+8.33%，因此另外预先固定A/B预热及AB/BA交替六对，保留初轮，没有挑选最快样本。追加28个预热/正式进程全部exit0，工作量仍与初轮逐项一致。

|模型/批次|配对数|wall A/B中位秒|探索A/B中位ms|
|---|---:|---:|---:|
|Dijkstra/追加|6|6.145/5.805|2011.805/2006.804|
|Dijkstra/合并|9|6.230/5.940|2005.947/2002.713|
|CoffeeCan/追加|6|4.095/4.165|30.718/34.512|
|CoffeeCan/合并|9|4.080/4.310|30.094/34.278|

Dijkstra追加批次方向反转，合并9对wall减少4.65%、探索减少0.16%，未定位持续回退。CoffeeCan合并9对wall仍+5.64%（+0.23s），探索30.094→34.278ms（+4.183ms，+13.90%）；wall配对差−0.84至+1.49s，探索配对含约−1.07s/+251ms离群，正常差值也有约1–5ms。短样本存在回退信号，尚未消除或可靠归因，不能用范围重叠证明性能等价。该限制明确保留；需要更稳定主机、更长工作量才能判断通用影响。本轮接受的是Nano完整运行的稳定收益，不宣称所有已跑通模型效率不变。

KVStore及Elevator的三对范围重叠、配对方向混合，未确认超出波动的回退；不将较低中位数当成这两个模型加速证据。最终判断见decision.json，追加原始数据/资源/统计见nonrecursive-confirmation及nonrecursive-confirmation-analysis.json。

## 最终交付状态

- 容量修复：`ACCEPT_OPT_IN`，只在显式设置generation.max.states时分段，原失败层完整提交及有界精确后继差分通过。
- 性能候选：`ACCEPT_NAMES`，单项普通完整3对全部更快，host分区归因与独立JFR吻合。
- Large：`NOT_COMPLETE`，第7层提交，第8层预算停止；无完整性质结论、完整CPU图参考或完整资源需求承诺。

源码只集成已接受的两个Java机制，新增对应两个主机回归工具；集成源码逐文件匹配已验收integration产物的source manifest，最终主机测试再运行。普通native仍为原128字节，没有覆盖默认JAR/native或改原模型/cfg，没有Git提交。最终git状态、保护摘要、源码差异、类文件和产物验证见source-integration.json及final-verification.json。

建议后续以剩余融合generation作新一轮独立性能问题，保留当前递归/错误/身份语义；Large需要按实际增长继续审查第8层及后续visited/值图/host预算。当前证据不支持宣称性能问题全部解决或Large已经跑通。
