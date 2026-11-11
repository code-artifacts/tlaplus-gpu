# Elevator 原始配置：GPU IR 修复与验证记录

日期：2026-11-09（UTC）。证据目录：`/data/tmp/elevator-ir-20261109`。

## 结论

已修复两个通用的编译兼容性问题：非递归命名函数未进入现有函数构造器，以及有限记录集合常量未转换为现有可编码集合表示。两个原始配置均已越过这些编译错误。

**本次 checked-auto + unified 运行尚未完成两个原配置的模型检测。** 后续实际运行暴露了当前 CSR 活性标签实现的明确容量限制：Medium 的动作标签总数为 156，Large 为 240，而现有 canonical-ID CSR 每条边只保存一个 64 位动作标签。两者在 GPU visited 初始化前被拒绝，退出码均为 255，搜索深度均为 0。GPU 路径未得到最终安全性、死锁或活性结论，也未发现可确认的模型性质违反。

2026-11-10 补充：用户提供的 Large 配置 CPU 完整检测日志显示 `Model checking completed. No error has been found.`，包含最终 8 分支活性检查。该结果作为用户提供的 CPU 完整基线记录于第 9 节，不属于本次代理重跑或同参数性能对比。

此限制属于当前实现；它不证明当前架构无法扩展。此次保留容量保护，没有修改 CSR ABI、标签消费者或运行时来掩盖限制。

## 1. 源码、工作区与产物核实

- 分支：`clean-master`；HEAD：`e45f948822a1b2523b769775a7bbeda6159b2722`。
- 开始时工作区已有五个修改过的生产文件：`GPUCheckedTla.cu`、`GpuCheckedAutoFrontier.java`、`GpuCheckedSemanticRuntime.java`、`GpuCsrEdgePipeline.java`、`GpuTlaCheckedFrontier.java`，以及多个未跟踪文件。均保留。
- 本次生产代码修改仅涉及 [GpuCheckedTlaIRCompiler.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIRCompiler.java)。另增加一个测试类、一个 TLA+ 测试模型、一个测试配置及本报告。
- 最终对初始清单中的 41 个文件重新计算摘要，只有本次修改的编译器发生变化。Elevator 原模型、两个原 cfg、上述既有修改、已安装的 JAR 和 native 库均未被本次任务改动。
- 已安装 JAR 的编译器 class 与从初始工作区重建的 class 相同，但其 frontier、semantic runtime、CSR pipeline、kernel 等 class 与当前源码重建产物不同。因此已安装聚合产物并非完整对应当前工作区。
- 基线 JAR 和最终 JAR 均重新编译全部生产 Java 源码，再覆盖到提供资源和依赖的 JAR 副本。native 从当前工作区 CUDA 源码重建；修改前后比较使用同一份重建 native。没有仅替换编译器 class 后混用旧运行时。
- 运行 classpath 中的 helpers 与最终生产 JAR 没有同名 class 覆盖。

SHA-256：

| 对象 | 摘要 |
|---|---|
| 基线 `/data/tmp/elevator-ir-20261109/before/current.jar` | `debb231cfeb33661f9aee984693c21f4164001645d21ae3d4edd32e635268dcd` |
| 最终 `/data/tmp/elevator-ir-20261109/final/current.jar` | `534d43033a975565f8a09b92a259daed999676fb25d9fbe892ab189898746c0d` |
| 共用 `/data/tmp/elevator-ir-20261109/native/libtlc_gpu_checked_semantic.so` | `8459107b008d2ca4b7098c9984acb3d80941ac4c6fc6f9037a12bc4642037b0f` |
| 最终编译器源码 | `beba4094abec066429a81583619072f205192a7e4a09466b647d5f732672812f` |
| 未改动的 CUDA 源码 | `2fc30d0f5daf641f36e2ebec38ee0077e2f3bc75b845969c6b81a4d0695926e9` |

详细依据：[初始状态](/data/tmp/elevator-ir-20261109/initial-status.txt)、[初始差异](/data/tmp/elevator-ir-20261109/initial.diff)、[class 产物对比](/data/tmp/elevator-ir-20261109/class-provenance.json)、[最终清单](/data/tmp/elevator-ir-20261109/final-manifest.json)、[全部 Java 源码摘要](/data/tmp/elevator-ir-20261109/final-java-source-hashes.json)。

## 2. 实际调用链与最小修复

### 2.1 非递归命名函数

基线重建产物复现原始错误的完整栈见 [probe-before 日志](/data/tmp/elevator-ir-20261109/probe-before-ElevatorLivenessMedium/run.log)。实际编译链为：

```text
GpuCheckedAutoFrontier.initializeUnified
  -> GpuCheckedTlaSuccessorCompiler.compileActions(..., true)
  -> GpuCheckedTlaIRCompiler.compileExpr / compileOpAppl
  -> 未分派的 OPCODE_nrfs 落入 compileConstant
  -> 动态状态引用被按非常量表达式拒绝
```

SANY 将 `F[i \in S] == body` 这类非递归命名函数表示为 `OPCODE_nrfs`。原 switch 只将匿名函数构造器 `OPCODE_fc` 分派到 `compileFunctionConstructor`。

在 [编译器第 562 行](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIRCompiler.java:562) 增加 `OPCODE_nrfs` 分派，复用现有有限函数编译逻辑。函数的形式参数、tuple 参数、多维绑定、外层 LET/算子参数、动态域、当前态与后继态读取均经过已有绑定和 IR 生成路径。没有将状态引用折叠为 Init 原型值；递归函数没有被冒充为非递归函数支持。

### 2.2 有限记录集合常量

第一项修复后实际出现的下一错误见 [probe-after 日志](/data/tmp/elevator-ir-20261109/probe-after-ElevatorLivenessMedium/run.log)。`ElevatorCall == [floor: Floor, direction: Direction]` 在 TLC 中是惰性的 `SetOfRcdsValue`，原有常量编码不能直接处理它。

在 [emitConstant 第 1544 行](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIRCompiler.java:1544) 将此种有限常量调用 `toSetEnum()` 后交给现有常量池。转换发生在编译阶段，保留其集合语义并使用既有 SetEnum 值 ABI。其他常量类型沿用原路径。

### 2.3 架构与语义影响

- CPU 继续负责解析与 Init；Next 仍编译为原有 GPU IR。
- GPU canonical fingerprint/digest、visited、稳定状态 ID 和原 CSR/SCC/tableau 实现均未改动。
- 未新增 IR opcode、值 ABI、执行引擎、visited 或图身份体系；未修改检查位置的分配机制。
- 未新增每个状态或每条边的扫描、复制、重复求值或同步；记录积枚举属于该常量的编译准备工作。
- 未修改 Elevator 模型或原 cfg，未删除任何不变量、TemporalInvariant、WF/SF 或死锁检查，未用 legacy-fast、CPU Next 或有界探索替代这两个配置的完整运行。
- 容量、批次、GC、同步及检查策略没有代码默认值改动。测量参数沿用工作区已有四模型运行工具。

## 3. 后续明确阻塞：CSR 动作标签容量

最终失败的调用链：

```text
GpuCheckedSemanticDescriptor：检查 unified 活性支持
  -> LiveCheck.supportsUnifiedGpuEdges
  -> new GpuHostCsrBuilder(solutions)
  -> 跨 solution 累加动作标签数，超过 Long.SIZE 抛出异常
  -> LiveCheck 返回 false
  -> descriptor 拒绝 unified；尚未初始化 GPU visited
```

相关实现：

- [GpuHostCsrBuilder.java:16](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuHostCsrBuilder.java:16)：累加每个 solution 的动作偏移；第 39 行拒绝超过 64 位。
- [LiveCheck.java:221](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/LiveCheck.java:221)：捕获此容量异常，返回不支持 canonical-ID edges。
- [GpuCheckedSemanticDescriptor.java:129](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedSemanticDescriptor.java:129)：拒绝启用 unified。
- [GpuDirectLiveCheck.java:223](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuDirectLiveCheck.java:223)：消费者要求偏移不超过 64，区间长度对应完整动作向量；mask 使用 `long`。
- [GpuOffHeapCsrGraph.java:474](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/GpuOffHeapCsrGraph.java:474)：每条边读取一个 `long` 动作标签；现有 native v2 CSR 同样采用单个 `long`。

从原始模型与配置构造实际 liveness solutions 得到：

| 原配置 | solutions | 每 solution 动作位 | 动作位合计 | 状态与 tableau 位合计 | 每 solution PEM 数 |
|---|---:|---:|---:|---:|---:|
| ElevatorLivenessMedium | 6 | 26 | **156** | 18 | 256 |
| ElevatorLivenessLarge | 8 | 30 | **240** | 24 | 1024 |

每个 solution 均有 3 个 tableau 节点和 1 个 promise。证据：[布局探针源码](/data/tmp/elevator-ir-20261109/LabelLayout.java)、[Medium 布局](/data/tmp/elevator-ir-20261109/layout-ElevatorLivenessMedium/run.log)、[Large 布局](/data/tmp/elevator-ir-20261109/layout-ElevatorLivenessLarge/run.log)。

直接放宽容量判断会导致 Java 位移重叠和消费者拒绝，不能保留公平性语义。单独将多个 solution 的偏移重叠也不满足现有消费者的向量长度和 mask 合约。后续可研究通用谓词共享及索引映射，或扩展现有 CSR 标签宽度；两者均需协调标签生成、布局和消费者，并验证公平性。本次未实施这些扩展，不能据此宣称两配置已经跑通。

## 4. 两个原配置的实际执行

最终重建 JAR 与重建 native 的完整 TLC 运行：

| 原配置 | CPU Init 数 | 日志 distinct | BFS 深度 | 退出码 | 总墙钟时间 | 最终结论 |
|---|---:|---:|---:|---:|---:|---|
| ElevatorLivenessMedium.cfg | 64 | 0（visited 未初始化） | 0 | 255 | 1.4684 s | 被 CSR 活性标签容量阻塞 |
| ElevatorLivenessLarge.cfg | 729 | 0（visited 未初始化） | 0 | 255 | 2.1704 s | 被 CSR 活性标签容量阻塞 |

两者均报告：

```text
GPU semantic backend: requested=unified, enabled=false,
rejected=liveness checker cannot consume canonical-ID edges
UnsupportedOperationException:
unified canonical identity unavailable: liveness checker cannot consume canonical-ID edges
```

这些数字不表示空状态图或性质通过。Next 编译已通过，但没有进入 GPU BFS；未执行完整安全性/死锁检测与最终活性检查。

逐项记录：

- Medium：[命令与参数](/data/tmp/elevator-ir-20261109/final-tlc-ElevatorLivenessMedium.cfg/command.json)、[完整日志](/data/tmp/elevator-ir-20261109/final-tlc-ElevatorLivenessMedium.cfg/run.log)、[退出码与耗时](/data/tmp/elevator-ir-20261109/final-tlc-ElevatorLivenessMedium.cfg/result.json)。
- Large：[命令与参数](/data/tmp/elevator-ir-20261109/final-tlc-ElevatorLivenessLarge.cfg/command.json)、[完整日志](/data/tmp/elevator-ir-20261109/final-tlc-ElevatorLivenessLarge.cfg/run.log)、[退出码与耗时](/data/tmp/elevator-ir-20261109/final-tlc-ElevatorLivenessLarge.cfg/result.json)。

## 5. 回归测试

新增 [GpuCheckedNamedFunctionTest.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/test/tlc2/tool/gpu/GpuCheckedNamedFunctionTest.java)，配套 [测试模型](/root/tlaplus-gpu/gpu_generic_tests/GGpuNamedFunctionsSmall.tla) 与 [配置](/root/tlaplus-gpu/gpu_generic_tests/GGpuNamedFunctionsSmall.cfg)。

- 覆盖单参数、多参数、tuple 绑定、动态函数域、LET 捕获、不同常量及状态实参、当前态/后继态引用、有限记录积。
- 9 个谓词 × 3 个当前态 × 3 个后继态，共 81 次设备 IR 与 TLC 求值比较。包含随状态改变真值的谓词，防止错误的常量折叠或原型状态绑定。
- 同一小模型经 unified GPU Next 与 visited 完整耗尽 3 个状态，各步新增数为 1、1、0。此测试没有建立原 Elevator 模型的活性结论。
- 新增编译回归在基线 JAR 上按预期失败；最终构建的两个新增测试均实际运行通过，设备测试显式启用。

相关测试共 **69 个方法，在各自独立 JVM 中均通过**，覆盖 15 个测试类：NamedFunction、Unified、UnifiedDevice、SemanticDevice、SemanticLivenessDevice、FairnessCoverage、Dijkstra、KVsnap、CoffeeCan、MultiPaxos、InvariantChecker、ExecutionPlan、PermutationGroup、SemanticRuntime、CsrEdgePipeline。

测试限制必须保留：

- 同一 JVM 合并运行原有 67 个测试，基线与最终产物都失败 16 个；失败名称和首条异常签名完全一致。出现算子错误绑定到无关 Java 方法的现象，疑似现有全局状态污染，未完成根因诊断。
- 将新增测试一并在同一 JVM 运行时有 20 个失败。因此不能报告“合并测试套件全部通过”。
- 全部 GPU 测试源统一编译被既有 `GpuSafetyInvariantPlanTest` 对缺失 `GpuGenericTlaIR` 的引用阻塞；本次相关测试已单独编译并运行。

证据：[逐方法测试清单](/data/tmp/elevator-ir-20261109/isolated-tests.json)、[新增设备测试日志](/data/tmp/elevator-ir-20261109/test-GpuCheckedNamedFunctionTest-deviceFunctionsMatchTlcAcrossCurrentAndNextStates/run.log)、[合并测试前后比较](/data/tmp/elevator-ir-20261109/combined-existing-test-comparison.json)、[测试源编译限制](/data/tmp/elevator-ir-20261109/compile-regression-tests/run.log)。

## 6. 其他模型性能比较

**以下全部是固定工作量的有界性能样本，均不表示完成模型检测。** 原配置的完整运行结果仅见第 4 节。

同机、同 GPU、同 native、同 JVM 参数、同配置和同采样工具。每个模型基线/最终各运行 3 次，顺序为 before、final、final、before、before、final。状态生成工作量一致。

| 模型与固定工作量 | 生成后继总数 | 样本结束 distinct | 墙钟中位数：前 → 后 | 变化 | 层耗时之和中位数：前 → 后 |
|---|---:|---:|---:|---:|---:|
| Dijkstra `MC`，12 层 | 5,106 | 2,181 | 3.3271 → 3.4232 s | +2.89% | 1.92099 → 1.91649 s |
| KVStore `MCKVsnap`，8 层 | 27,882 | 13,462 | 3.7241 → 3.4224 s | −8.10% | 2.32574 → 2.25811 s |
| MultiPaxos `MultiPaxos_MC`，12 层 | 44,044 | 19,301 | 25.6672 → 25.7184 s | +0.20% | 24.29164 → 24.33309 s |
| CoffeeCan 3000Beans，32 个采样 Init、4 层 | 254 | 未完整枚举 Init | 0.97432 → 0.96727 s | −0.72% | 0.022514 → 0.024425 s |

墙钟最小值—最大值：

| 模型 | 修改前 | 修改后 |
|---|---:|---:|
| Dijkstra | 3.1315—4.1857 s | 2.9712—3.6750 s |
| KVStore | 3.4759—3.8248 s | 3.4221—3.6255 s |
| MultiPaxos | 25.6250—25.6695 s | 25.4270—26.2221 s |
| CoffeeCan | 0.9678—1.0687 s | 0.9174—1.2297 s |

CoffeeCan 普通探针的首批 6 次尝试均触发 `INIT_DIAGNOSTIC_BUDGET_4096`，未计入性能结果。随后使用工作区已有 `GpuRepairCoffeeSlice`，采样 32 个实际 Init，固定探索 4 层，并用 CPU 精确 oracle 比较候选和接受状态；6 次运行退出码均为 0，接受状态摘要一致。日志明确标记 `full_init=false`、`temporal_decision=NOT_REQUESTED`。

在这组有限样本中，没有确认超出观测波动的性能下降。CoffeeCan 层耗时中位数增加 8.49%，约 1.9 ms；修改前范围 21.66—26.23 ms、修改后范围 22.53—25.32 ms，相互重叠。Dijkstra 的层耗时略减。每组仅 3 次，不能据此保证所有模型或完整检测效率均不受影响，也不能将 KVStore 的下降归因为确定的加速收益。

证据：[统计与逐层工作量](/data/tmp/elevator-ir-20261109/performance-analysis.json)、[前三模型运行索引](/data/tmp/elevator-ir-20261109/performance-runs.json)、[CoffeeCan 运行索引](/data/tmp/elevator-ir-20261109/coffee-performance-runs.json)。各索引对应目录均含命令、日志与退出码。

## 7. 运行环境、参数与复现

- GPU 0：Tesla P100 16 GB，UUID `GPU-9435b6fa-0a24-f351-4483-63ff7a95d20d`；驱动 550.54.15；CUDA 12.4。
- JDK：`/usr/local/jdk/jdk-12`；Java 生产源码编译使用 `--release 11`。
- JVM：`-Xms128m -Xmx4g -XX:+UseParallelGC`；TLC：`-workers 1 -fp 80 -seed 1 -checkpoint 0`。
- `checked-auto + unified`、`gpu-segmented`；`live.direct=true`、`live.scc=cpu`、`live.trim=cpu`，沿用现有允许的检查分配。
- 批次 65536；frontier 131072；accepted 262144；output 131072；output heap 4194304；share 262144；stack 98304；max states 131072；hash 1048576；heap extra 33554432；edge 262144。完整 property 名称和值在每次 `command.json` 中记录。
- 清除继承的 `TLC_GPU_*`、Java options 和 `CLASSPATH`；设置 `LC_ALL=C`、`CUDA_VISIBLE_DEVICES=0`，native 搜索路径指向本次重建目录。
- 环境采样时已有无关 Python 进程使用 1910 MiB 显存，未干预该进程。性能结果反映当时共享机器环境。

生产 Java 编译、JAR 打包、native 编译均退出 0；Java 编译保留了 11 条既有警告。完整构建命令：[Java](/data/tmp/elevator-ir-20261109/final-source-java-build/command.json)、[JAR](/data/tmp/elevator-ir-20261109/final-jar-package/command.json)、[native](/data/tmp/elevator-ir-20261109/native-source-build/command.json)。

native 编译命令：

```bash
/usr/local/cuda-12.4/bin/nvcc -O3 -lineinfo -std=c++17 -Xptxas=-v -shared -Xcompiler -fPIC \
  -I/usr/local/jdk/jdk-12/include -I/usr/local/jdk/jdk-12/include/linux \
  /root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu \
  -o /data/tmp/elevator-ir-20261109/native/libtlc_gpu_checked_semantic.so
```

原配置运行器为 [run.py](/data/tmp/elevator-ir-20261109/run.py)，其 `tlc final` 模式使用最终 JAR 与重建 native；第 4 节的 `command.json` 保存实际执行的全部 argv、cwd 和环境覆盖。可用新输出目录重放记录命令：

```python
import json, sys
from pathlib import Path
root = Path('/data/tmp/elevator-ir-20261109')
sys.path.insert(0, str(root))
from run import run
for cfg in ('ElevatorLivenessMedium.cfg', 'ElevatorLivenessLarge.cfg'):
    recorded = json.loads((root / ('final-tlc-' + cfg) / 'command.json').read_text())
    argv = recorded['argv']
    argv[argv.index('-metadir') + 1] = str(root / ('replay-states-' + cfg))
    code = run('replay-tlc-' + cfg, argv, recorded['timeout'], Path(recorded['cwd']))
    print(cfg, code)
```

首次重放前需确保新输出目录名称未被使用。原始证据不被覆盖。

## 8. 剩余工作与验证边界

1. 当前 CSR 跨 solution 标签容量是有源码和实际布局证据的明确阻塞，修复编译器后两个原配置仍未进入 GPU BFS。
2. 尚未支持这两个原配置所需的完整动作标签布局；未完成其状态空间探索、最终安全性/死锁与 WF/SF/tableau 活性判定。不能推断后续没有其他兼容性或容量问题。
3. 尚未诊断既有合并 JVM 测试污染及全部 GPU 测试源编译问题。独立 JVM 的相关测试通过不能替代完整套件通过。
4. 四模型性能比较仅覆盖上述固定工作量。没有完整检测的前后耗时对比，也没有对所有模型的效率保证。

## 9. 用户提供的 Large CPU 完整检测结果（2026-11-10 补充）

来源：用户在当前会话粘贴的终端命令与完整输出。日志自带运行时间为 2026-09-30 14:16:54—14:51:43，时区未注明；此处仅记录该结果，没有重新执行这次 CPU 检测。

用户执行的命令，按绝对路径记录：

```bash
java -jar /root/tlaplus-gpu/tlatools/org.lamport.tlatools/dist/tla2tools.jar \
  -config /root/tlaplus-gpu/experiment/middle/Elevator/ElevatorLivenessLarge.cfg \
  -modelcheck /root/tlaplus-gpu/experiment/middle/Elevator/Elevator.tla
```

| 项目 | 用户提供的日志结果 |
|---|---|
| 初始不同状态 | 729 |
| 生成状态总数 | 230,899 |
| 不同可达状态 | 50,653 |
| 剩余队列 | 0 |
| 完整搜索深度 | 39 |
| 活性检查分支 | 8 |
| 最终活性图节点合计 | 405,224 |
| 中途活性检查 | 11 s |
| 最终完整活性检查 | 33 min 20 s |
| 总耗时 | 34 min 48 s |
| 检测结论 | Model checking completed. No error has been found. |

关键结束输出：

```text
Checking 8 branches of temporal properties for the complete state space with 405224 total distinct states
Finished checking temporal properties in 33min 20s
Model checking completed. No error has been found.
230899 states generated, 50653 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 39.
Finished in 34min 48s
```

完整活性检查完成且搜索队列为空，日志支持这次 CPU 检测完整结束、未报告安全性、死锁或活性错误。用户未提供 shell 退出码，因此不另行填入数值退出码。

`405224 = 8 × 50653`。当前源码的 [LiveCheck.check0](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/liveness/LiveCheck.java:795) 将各分支 `getDiskGraph().size()` 相加后打印该统计；它是各分支活性图的节点总数，不能作为 405,224 个不同可达模型状态解读。

CPU 路径为每个 solution 创建独立的 `LiveChecker` 或 `TableauLiveChecker`，使用底层为 `long[]` 的 `BitVector` 保存标签；`GraphNode` 将完整位向量序列化，`LiveWorker` 按谓词索引读取。因此没有当前 unified CSR 的跨分支单个 `long` 容量限制。这与该 CPU 日志成功完成 8 分支检查相符。

按日志汇总耗时，最终活性检查约占总时间 `2000 / 2088 = 95.8%`。其余约 88 s 包含解析、Init、状态探索、中途活性检查和其他开销，不能全算作纯 BFS 时间。该 CPU 样本的主要耗时集中在最终活性检查；只加速 GPU Next 无法消除这一部分成本。

性能可比性限制：该日志为 Java 12、1 worker、30,688 MB 可用堆、默认 GC，fingerprint polynomial 索引 125、seed `-2288661494994093902`；本报告 GPU 验证为 `-Xmx4g -XX:+UseParallelGC -fp 80 -seed 1`。用户所用 JAR 显示 revision 为 `${git.shortRevision}`，未提供这次历史运行的 JAR 或模型摘要。该结果可作为 CPU 完整检测的参考基线；尚未证明其产物与本报告重建版本完全一致，也不构成严格的 CPU/GPU 耗时对比。
