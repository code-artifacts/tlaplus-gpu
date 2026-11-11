# CSR 多字动作标签：实现与完整验证

日期：2026-11-10。证据目录：`/data/tmp/elevator-wide-20261110`。

两个未修改的原配置均已在 `checked-auto + unified` 上完成完整检测，退出码 0，未发现不变量、死锁或活性错误。这里的活性分配为既有的 CPU labels、CPU trim/SCC/tableau；Next、canonical fingerprint/digest、visited 和稳定状态 ID 继续在 GPU。

| 原配置 | Init | 生成状态 | 不同状态 | 队列 | 完整深度 | 动作位/字数 | 总墙钟 | 最终活性耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ElevatorLivenessMedium | 64 | 14,296 | 4,122 | 0 | 36 | 156 / 3 | 12.291 s | 2.520 s |
| ElevatorLivenessLarge | 729 | 230,899 | 50,653 | 0 | 39 | 240 / 4 | 659.544 s | 587.940 s |

Medium：[完整日志](/data/tmp/elevator-wide-20261110/complete-ElevatorLivenessMedium/run.log)、[命令](/data/tmp/elevator-wide-20261110/complete-ElevatorLivenessMedium/command.json)、[退出码](/data/tmp/elevator-wide-20261110/complete-ElevatorLivenessMedium/result.json)。Large：[完整日志](/data/tmp/elevator-wide-20261110/complete-ElevatorLivenessLarge/run.log)、[命令](/data/tmp/elevator-wide-20261110/complete-ElevatorLivenessLarge/command.json)、[退出码](/data/tmp/elevator-wide-20261110/complete-ElevatorLivenessLarge/result.json)。

## 源码与构建来源

HEAD 为 `e45f948822a1b2523b769775a7bbeda6159b2722`，分支 `clean-master`，工作区起始即有未提交修改。首先保存 [git status](/data/tmp/elevator-wide-20261110/initial-status.txt)、[初始 diff](/data/tmp/elevator-wide-20261110/initial.diff) 和 [文件摘要](/data/tmp/elevator-wide-20261110/initial-hashes.json)。本报告的“修改前”指此次任务开始时的完整工作区，包含已完成的 `OPCODE_nrfs` 和有限 `SetOfRcdsValue` 编译修复，未使用干净 HEAD 冒充基线。

[基线源码核验](/data/tmp/elevator-wide-20261110/baseline-source-verification.json) 确认重建基线 Java 源码与初始清单无差异；基线 native 源码也按初始摘要断言。修改前、后均重新编译全部生产 Java 源码并打包，native 分别从对应 CUDA 源码重建。Java 使用 JDK 12、`javac --release 11`；native 使用 CUDA 12.4、`nvcc -O3 -lineinfo -std c++17`。完整编译命令分别保存于 `before-java-build`、`before-native-build`、`final3-java-build`、`final4-native-build`。

| 产物 | SHA-256 |
|---|---|
| `before/current.jar` | `c1835439df09165863640f565cafda04dfb73a8d7fa38f8eab39e65bbe4cee86` |
| `final/current.jar` | `4abbf7d7194e4346e5225ba331d024db1be92387f55da7660a8e297950779911` |
| `before-native/libtlc_gpu_checked_semantic.so` | `450daaa194172e98d7c087f0b6144225772b5ecc4b15377e36308f5e3967ac94` |
| `final-native/libtlc_gpu_checked_semantic.so` | `2cfc769f9d444945e75a1528ea6f7403268b4e03233698eb336c18ebd7fbe678` |

路径均相对于本次证据目录。完整源码/产物摘要：[final-provenance.json](/data/tmp/elevator-wide-20261110/final-provenance.json)。完成原配置后再次核对，最终 JAR/native 摘要不变，helpers 不覆盖任何生产 class。原 `Elevator.tla`、两个 cfg、既有 IR 编译器修复、仓库根目录 native 库均与初始摘要相同，见 [final-preservation.json](/data/tmp/elevator-wide-20261110/final-preservation.json)。已安装 dist JAR 与初始源码重建 class 的比较另存于 [class 摘要](/data/tmp/elevator-wide-20261110/installed-class-comparison.json) 和 [反汇编比较](/data/tmp/elevator-wide-20261110/installed-bytecode-comparison.json)；运行明确选择证据目录内重建产物；未用安装产物的旧行为判断源码。没有提交或覆盖用户其他工作。

## 实际根因及调用链

原支持检查经 `GpuCheckedSemanticDescriptor.select` → `LiveCheck.supportsUnifiedGpuEdges` → `GpuHostCsrBuilder` 拒绝超过 64 的动作谓词总数。存储和消费者同样是单个 `long`，因此只删除该保护会造成偏移回绕、EA/AE 掩码混叠以及公平性错误。

实际布局重新从 `Liveness.processLiveness` 生成：

- Medium：6 分支，动作偏移 `0,26,52,78,104,130,156`；每分支 256 个 PEM、3 个 tableau 节点；状态/tableau 共 18 位。
- Large：8 分支，动作偏移 `0,30,60,90,120,150,180,210,240`；每分支 1,024 个 PEM、3 个 tableau 节点；状态/tableau 共 24 位。

证据：[Medium 布局](/data/tmp/elevator-wide-20261110/layout-ElevatorLivenessMedium/run.log)、[Large 布局](/data/tmp/elevator-wide-20261110/layout-ElevatorLivenessLarge/run.log)。这些数字没有进入模型特判。

当前实际 unified CPU-label 调用链：

```text
GpuCheckedAutoFrontier.initializeUnified
  -> 原 GPU IR / descriptor / GPU frontier
  -> GPU Next + canonical visited + 稳定 ID
  -> GpuCheckedSemanticSidecar.checkCanonicalEdge / finishEdgeBatch
  -> LiveCheck.addNextUnifiedGpuEdges
  -> 缓存的 GpuHostCsrBuilder：TLC 原求值器计算完整动作/状态/tableau 标签
  -> LiveCheck.addNextGpuCsr
  -> GpuOffHeapCsrGraph：共享 canonical-ID CSR
  -> GpuDirectLiveCheck：CPU trim + tableau product + Tarjan SCC
```

另外审计了 `GpuCheckedTlaSuccessorCompiler`、`GpuCheckedTlaSuccessorIR`、`GpuCheckedSemanticDescriptor`、`GpuCsrCycleFilter`、`GpuCheckedNativeBackend`、JNI、CUDA edge record、native CSR ring、WF enabled 汇总及 proven-false 来源。native 的单字协议仍为 v3；宽标签不经过该 ring 或单字 SCC 上传 ABI。

## 多字布局与修改位置

- [GpuHostCsrBuilder.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuHostCsrBuilder.java:13)：准备 `actionBitCount`、`actionWordCount=max(1,ceil(bits/64))` 和分支偏移。普通边、自循环都使用按行连续排列的 `long[]`，访问 `base+(bit>>>6)` 和 `1L<<(bit&63)`；无每条边新增对象或数组。保留独立的 state/tableau 64 位保护。
- [GpuCsrActionMask.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuCsrActionMask.java:1)：PEM 进入检查时准备 EA/AE 多字掩码，边扫描复用这些掩码。跨分支、跨字访问使用全局偏移。
- [GpuOffHeapCsrGraph.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuOffHeapCsrGraph.java:429)：读取/校验宽度、版本、节偏移、字节长度、对齐、重叠及分支布局；多字 getter 校验 word index；旧单字 getter 对宽包显式报错。
- [GpuDirectLiveCheck.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuDirectLiveCheck.java:144)：宽 EA 逐边过滤，宽 AE 在同一 SCC 所有内部边上累积，包含 synthetic stuttering；所有 obligation、state 条件、promise 和可达性仍需满足。仅宽模型使用多字循环和 CPU trim 分支，单字模型保留原掩码路径及紧凑标签。
- [LiveCheck.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/LiveCheck.java:232)：一次准备并复用 builder，避免逐批重复构造布局。宽格式不支持 DiskGraph 物化时明确抛错。
- [GpuCsrEdgePipeline.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCsrEdgePipeline.java:187)：native ring 收到 v4 明确报告应使用 host canonical-ID ingestion；不会按 v3 截断。

### 格式兼容

| 协议 | header | action 宽度 | 使用位置 |
|---|---:|---|---|
| v2 | 16×8 B | 1 word | 现有 host compact 格式，原布局保留 |
| v3 | 16×8 B | 1 word | 现有 native ring；word 15 为可选 fairness-enabled 汇总偏移 |
| v4 | 18×8 B | 明确的多 word | unified host labels → shared CSR → CPU direct checker |

v4 保留 header words 0–15 的意义，word 16 为 `actionBitCount`，word 17 为 `actionWordCount`，要求 bitCount>64 且 wordCount 与公式一致。header word 14 仍为 packet 总字节数；words 6–13 仍依次指向 fingerprints、IDs、state labels、self action labels、self presence、row offsets、target IDs、edge action labels。所有节按 8 字节对齐。self/edge 标签采用 `row*actionWordCount+word` 排列。包大小和数组乘法使用精确加乘/长整数和 int 边界检查，修正 row-offset 长度计算的 int 加法溢出风险。

v4 host 完整求值不生成 fairness-enabled 汇总，word 15 为 0。WF/SF 的 enabled 语义已包含在精确动作谓词值中，未省略 ENABLED 求值。现有 native v3 的单字 enabled 汇总不改变；它不是宽图消费者的输入。proven-false 的公开协议目前只描述 word 0；宽检查仅对 word 0 使用该证书，高位绝不回绕。unified host-label 初始化仍将此优化证书清零。state/tableau、promise、tableau 邻接等其他 64 位掩码具有独立语义，未无依据扩大。

宽标签由现有单线程 host builder 写入批次平坦数组，没有新增 CUDA 并发标签写入，因此没有新的跨线程 OR 或同步需求。native 单字生产者和同步所有权未改变。

### 解除容量后继续修复的真实问题

在 [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2407) 补齐布尔栈值进入 Tuple、Map、Function 时的 heap BOOL 表示，并允许 EQ/NEQ 处理布尔栈值。此前 Elevator 第一 GPU 层出现 status 4；诊断 native 定位到 CanServiceCall 相关表达式中的布尔 tuple 被误报 stack underflow。新增布尔函数测试又检出 EQ 类型错误，随后修复。复用现有值 ABI，不新增值体系；仅需要布尔物化时分配现有 heap value。

在 [gpuTlaChooseOffset](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:3109) 为 unified bounded CHOOSE 复用现有 `semanticSetNext`/`semanticCompare` 的规范化枚举，匹配 `Tool.java` 的 normalized CPU CHOOSE。原 GPU 依赖动态集合物理存储顺序，Large 虽有相同状态总数，深度却为 36。修复后逐层完整状态与 CPU 一致，深度恢复 39。只对 unified CHOOSE 使用此逻辑，其他量词/循环不增加排序；区间候选 O(1)，显式集合按现有比较选取下一项，不复制完整集合。

两项运行时修复均源于解除容量限制后实际出现的语义问题；不是多字标签本身需要另一套执行引擎。

## 完整检测与 CPU 核对

原模型和 cfg 未修改，TypeInvariant、SafetyInvariant、TemporalInvariant、WF/SF、死锁检查均保留。命令没有 `-depth` 等探索界限，没有关闭活性，没有使用 legacy-fast。日志明确显示 `CHECKED_AUTO_UNIFIED` 和 `identity=GPU-canonical-visited`。CPU 没有接管 Next 或 visited。

Medium 另用本次 JAR 的 CPU 路径全量检查，退出码 0，生成 14,296、不同状态 4,122、深度 36，最终 6 分支活性通过：[CPU 日志](/data/tmp/elevator-wide-20261110/cpu-plain-complete-medium/run.log)。

Large 的 230,899 / 50,653 / 深度 39 及无错误结论与用户给出的 CPU 全量参考一致。该历史 CPU 用时 34 分 48 秒、JVM/GC/构建不同，不能作为严格加速比基线。

额外运行 CPU 和 GPU 的完整 frontier oracle，比较解码后、排序的结构化状态内容。`accepted-00` 至 `accepted-39` 共 40 份文件全部字节一致，最后一层为空，总计 50,653 个不同状态：[比较索引](/data/tmp/elevator-wide-20261110/large-frontier-comparison.json)、[CPU oracle](/data/tmp/elevator-wide-20261110/cpu-frontier-oracle-large/run.log)、[GPU oracle](/data/tmp/elevator-wide-20261110/gpu-frontier-oracle-large/run.log)。这两项 oracle 自身不作活性决定；最终活性结论来自上方两个原配置的完整 TLC 运行。

Large CSR 是一个共享 canonical-ID 图：50,653 行、230,170 条普通边，另每行保留 synthetic self-loop。有效 packet 共 11,179,560 B，40 chunks；已保存 [CSR 副本](/data/tmp/elevator-wide-20261110/complete-large.csr) 和 [布局统计](/data/tmp/elevator-wide-20261110/complete-large-csr-layout.json)。CPU 日志的 405,224 是多个分支图节点统计（8×50,653），不是 GPU 需要复制 8 份 canonical 图。GPU progress 的 generated=230,170 仅为 Next，TLC 总 generated 另含 729 Init；`rawEdges=0,csrEdges=0` 是现有 native transfer 计数器，host-label 录图不计入该计数，不能据此推断图为空。

### 构建过程中的失败与中断

- 用本次重建基线重新执行两原 cfg，均在 BFS 前容量拒绝，退出码 255：`rebuilt-baseline-*`。
- 初次宽支持后因布尔 tuple IR 失败：`tlc-final-ElevatorLivenessMedium.cfg`、`diagnostic-medium`。该轮不是最终结果。
- 修正布尔 tuple 后 Medium 完成，但 CHOOSE 仍未规范化，该早期深度 32 的结果被最终深度 36 的运行替代。
- 早期 Large 用 33,554,432 words 临时堆发生 status 5 / heap overflow，未提交失败层。增加本次运行参数至 134,217,728 words，没有改全局默认。早期峰值 44,562,978；最终规范化 CHOOSE 后峰值 32,315,015，仍保留这次显式容量配置；未声称较小容量已经验证足够。
- `heap-large` 是发现 CHOOSE 差异后主动终止的旧运行，退出 143，未给出最终性质结论。其使用中的 JAR 曾被旧脚本直接覆盖，终止后资源读取另出现 ZIP/Class 错误；该轮不作验证依据。后续构建采用新文件后原子替换，最终运行与测试期间不再覆盖对应产物。
- 首次性能预热与旧 Large 占用显存重叠导致 OOM，已排除；正式 `controlled-*` 与补测均在本任务其他 GPU 作业释放后串行执行。

## 回归测试

新增 [GpuCsrWideActionTest.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/test/tlc2/tool/liveness/GpuCsrWideActionTest.java) 和 [GGpuWideActions.tla](/root/tlaplus-gpu/gpu_generic_tests/GGpuWideActions.tla)、成立/违反两 cfg：

- 63/64/65、127/128/129，以及 156、240、513 位；高位独立真假、普通边与 synthetic 自循环、多分支跨字、malformed 包和旧 getter 拒绝截断。
- EAAction 与 AEAction 高位分别真/假，word 0 proven-false 不得错误排除高位义务。
- WF/SF 和 tableau 的成立结论、真实活性反例，使用实际 TLC 状态和 CPU `LiveCheck.finalCheck` 对照。
- 同一个 LabelCount=1 小模型，原 compact 标签和加入无引用谓词的宽布局均与 CPU checker 结论一致，包括真实反例。
- 显式请求 GPU SCC/trim 的宽图返回 UNSUPPORTED，设置不被悄悄重写。
- 测试隔离重置并恢复 CPU `LiveWorker.errFoundByThread`：它会保留上次反例标志，不能使后一项测试跳过实际 CPU 求解。该调整仅在测试中。

新增宽测试 **8/8** 在同一 JVM 运行通过：[最终日志](/data/tmp/elevator-wide-20261110/final8-wide-whole-class/run.log)。相关 HostBuilder、Direct、OffHeap、CoffeeCan/Dijkstra integration 既有 **22 个方法** 独立 JVM 通过。早期 `regressions.json` 中 compact 测试的临时 cfg 后缀及 CPU 静态标志隔离失败均已由后续最终测试修正，不能把早期日志统称全绿。

相关 GPU/compiler/runtime/semantic/device/fairness/模型/pipeline 测试 **70 个方法独立 JVM 通过**，其中既有 69 项加 v4 ring 拒绝用例。布尔与 CHOOSE 扩展使 NamedFunction device oracle 达到 **117 次 TLC/设备比较**，并穷尽 3 状态小模型。详见 [有效测试清单](/data/tmp/elevator-wide-20261110/test-summary.json)。脚本初次错误强制 `live.gpu.trim=false` 导致 6 项失败，恢复测试要求的 `true` 后，修改前/后 12 次重跑全部通过，见 [修正运行索引](/data/tmp/elevator-wide-20261110/corrected-device-regressions.json)。

新模型的完整 GPU TLC 运行：性质成立退出 0；GoalValue=2 的真实违反退出 13，保留 canonical-ID 图上的 accepting cycle 结论：[成立](/data/tmp/elevator-wide-20261110/whole-wide-gpu-truth/run.log)、[违反](/data/tmp/elevator-wide-20261110/whole-wide-gpu-violation/run.log)。纯 CPU 命令对同一违反配置在重建基线和最终 JAR 上均退出 13，并输出 0→1→0 循环反例：[CPU 基线](/data/tmp/elevator-wide-20261110/cpu-only-violation-before/run.log)、[CPU 最终](/data/tmp/elevator-wide-20261110/cpu-only-violation-final/run.log)。GPU wide 当前没有解码完整 TLA 反例轨迹的能力，仍沿用既有 CPU SCC 违反报告，未改成“通过”。

必须保留的测试限制：

- 同一 JVM 合并原有 **67 项，前后均失败 16 项**，完整失败签名相同；出现算子被绑定到无关 Java 方法的既有全局状态问题。不是“全部套件通过”。[共同合并基线](/data/tmp/elevator-wide-20261110/common-combined-before/run.log)、[共同合并最终](/data/tmp/elevator-wide-20261110/common-combined-final/run.log)。
- 全部 GPU 测试源统一编译，前后均因 `GpuSafetyInvariantPlanTest` 引用缺失 `GpuGenericTlaIR` 失败。相关选定测试单独编译通过。[基线编译](/data/tmp/elevator-wide-20261110/all-test-source-compile-corrected-before/run.log)、[最终编译](/data/tmp/elevator-wide-20261110/all-test-source-compile-corrected-final/run.log)。此前一轮脚本 classpath 误指旧 after 路径的失败已排除。
- CPU CLI 附带整套 GPU 探针属性运行新反例时出现错误的无错误结论，修改前后均可复现；去掉这些 GPU 属性的纯 CPU 命令均正确退出 13。源码定位到既有 `ModelChecker.java:1416` 的 Init 活性注册仅判断 `!GpuCheckedAutoFrontier.requested()`，遗漏同时判断是否开启 GPU；当 CPU 命令仍携带 checked-auto profile 时会漏注册 Init。基线和最终均存在；本次没有修改这一独立问题，不把这些辅助 CPU 运行作为语义 oracle。原始 Large 逐层完整状态对照和独立 JVM 的 CPU LiveCheck 对照均另有证据。

## 性能比较及成本

同机 GPU 0 Tesla P100 16 GB（UUID `GPU-9435b6fa-0a24-f351-4483-63ff7a95d20d`），同 JVM `-Xms128m -Xmx4g -XX:+UseParallelGC`、同配置、同工作量、同测量程序。每种产物每模型先预热 1 次，再交错采样 3 次；CoffeeCan 首轮墙钟上升后增加交错配对样本至前后各 9 次。基线和最终分别使用对应源码重建 JAR/native。另一个约 1,910 MiB 的既有 GPU 0 进程未干预，运行环境保存在 [environment.txt](/data/tmp/elevator-wide-20261110/environment.txt)。

**以下是有界性能样本，不是这些模型的完整检测或最终活性结论。**

| 模型 / 固定工作量 | 生成后继 | 结束 distinct | 次数/产物 | 墙钟中位数：前→后 | 变化 | 层耗时之和中位数：前→后 |
|---|---:|---:|---:|---:|---:|---:|
| Dijkstra MC，12 层 | 5,106 | 2,181 | 3 | 3.3733→3.2219 s | −4.49% | 1917.91→1924.55 ms |
| KVStore MCKVsnap，8 层 | 27,882 | 13,462 | 3 | 3.5734→3.6248 s | +1.44% | 2361.03→2336.69 ms |
| CoffeeCan3000Beans，32 Init 采样、4 层 | 254 | 非完整 Init | 9 | 0.9693→1.0171 s | +4.93% | 22.722→23.538 ms |

| 模型 | 墙钟范围：前 | 墙钟范围：后 | 层时间范围：前→后 |
|---|---:|---:|---|
| Dijkstra | 2.9736–3.4768 s | 3.1228–3.2255 s | 1909.47–1925.30 → 1918.00–1932.89 ms |
| KVStore | 3.4737–3.6293 s | 3.4736–3.6768 s | 2265.72–2368.39 → 2287.59–2393.95 ms |
| CoffeeCan | 0.7167–1.2683 s | 0.7671–1.2186 s | 17.022–29.126 → 17.465–32.055 ms |

所有样本退出 0，候选工作量一致；CoffeeCan 每层接受状态还与 CPU 精确值 oracle 比较。原始数据：[正式索引](/data/tmp/elevator-wide-20261110/performance-runs.json)、[Coffee 补测](/data/tmp/elevator-wide-20261110/coffee-followup-runs.json)、[汇总和逐层数据](/data/tmp/elevator-wide-20261110/performance-analysis-final.json)。Coffee 首轮 n=3 墙钟 +13.1% 的事实保留在 `performance-analysis.json`；增加样本后范围重叠，探索层增加约 0.815 ms。当前没有确认超出观测波动的性能回归；样本量有限，不保证所有模型效率不变，也不将 Dijkstra 的墙钟下降当作确定加速收益。

实际成本：宽标签相对单字每条普通边与每个 source self-label 额外占 `(wordCount-1)*8` 字节。Large 对 230,170 条普通边和 50,653 个 source 共增加 6,739,752 B 标签，另每 v4 chunk header 增加 16 B。宽 EA/AE 检查执行多字循环，Large 全部 PEM 的 candidateVisits 为 160,762,248，最终 CPU 活性检查占主要时间。≤64 位使用原 compact 协议，不新增宽数组或多字扫描；仍有宽度分支、通用布尔/CHOOSE 修复等代码影响，以上用测量界定，未承诺零开销。

## 支持组合与明确限制

| 动作标签 | label 计算 | trim / SCC | 状态 |
|---|---|---|---|
| ≤64 位 v2/v3 | 既有 CPU 或 GPU 分配 | 既有 CPU / GPU 组合 | 相关 device、fairness、pipeline 测试覆盖；保留 native GPU SCC 单字能力 |
| >64 位 v4 | CPU 完整 TLC 求值 | CPU / CPU | 本次实现；两个原 Elevator 完整检测、新模型成立与违反均验证 |
| >64 位 v4 | GPU label 生产 / native ring | 任意 | 未实现宽 native 协议；不将 v4 交给单字 ABI |
| >64 位 v4 | CPU | GPU trim 或 GPU SCC | 明确拒绝，不静默换处理器；完整小模型退出 255 |
| >64 位 v4 | CPU | DiskGraph 物化 / direct=false | 不支持；明确拒绝 |

宽 CSR 支持不等于宽 GPU SCC 支持。未实施 GPU SCC/trim 的多字 CUDA kernel、宽 native ring 生产、宽 ENABLED summary 优化。state/tableau 仍总计最多 64 位、promise 及各 tableau 的既有限制保留。所有标签字保留精确含义，未用截断、移位回绕或改变公平性绕过容量。

最终原配置没有剩余执行阻塞。尚未完成全仓库测试、上述宽 GPU 组合和所有模型的完整性能验证；新小模型发现的 CPU CLI 与 checked-auto profile 混用时漏注册活性 Init 的既有问题尚未修复。

## 复现

使用已验证的重建产物，完整可执行命令脚本：

```bash
bash /data/tmp/elevator-wide-20261110/run-ElevatorLivenessMedium.sh
bash /data/tmp/elevator-wide-20261110/run-ElevatorLivenessLarge.sh
```

脚本采用绝对 JAR/native 路径和独立 rerun metadir，保留完整 CPU Init、GPU Next、原 cfg 与最终活性检查。每次复跑需选择未存在的 metadir。参数、环境、工作目录、超时和全部日志以各运行的 `command.json` / `run.log` / `result.json` 为准。
