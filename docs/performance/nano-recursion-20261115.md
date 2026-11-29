# GPU 递归值算子实现与验证

通用 GPU 递归值调用已实现，Nano Medium 原配置已完成检测。2026-11-15 的继续工作以逐边 CPU oracle 保持正确性，并将经剖析确认的压缩重试优化加入工作区；三对完整运行的 GPU 墙钟中位数从 427.18 降至 324.38 秒，仍慢于 CPU 的 32.84 秒。Large 复现实际容量失败，扩大该次运行资源预算后完成第 7 层，仍在 1,800 秒时限内未完成，**未通过完整验收**。新证据及明确限制见文末“2026-11-15 继续验收”；此前 `/data/tmp/nano-recursion-20261114` 的实现与测量作为历史基线保留，新证据位于 `/data/tmp/nano-recursion-20261115`。默认 dist JAR/native 未覆盖，未提交 Git，不以部分探索代替完整结论。

## 版本、产物与工作保护

- 起始 HEAD：`db20d2720bd9376c3024454b01f7d8b3749b713d`，分支 `clean-master`，起始工作区有未提交修改。
- `baseline.json`、`baseline.patch`、`before/source` 保存起始状态、受保护文件摘要及完整生产源码；`before/current.jar`、`before/native/libtlc_gpu_checked_semantic.so` 为本次源码基线的重建产物。
- 本次相对基线只改变六个生产文件：`GpuCheckedTlaIR.java`、`GpuCheckedTlaIRCompiler.java`、`GpuCheckedTlaSuccessorCompiler.java`、新建 `GpuCheckedRecursiveAnalysis.java`、`GPUCheckedTla.cu` 和新建 `GPUCheckedTlaEvalBody.cuh`。`final10-source-delta.json` 和 `final10-incremental.patch` 保存完整增量。
- 先前的命名函数、有限记录集合、布尔物化、CHOOSE、多字 CSR、VIEW 及身份实验修改均保留。其他已有生产源码与起始摘要相同；原始 Nano TLA/cfg、distribution JAR 和根目录 native 库未改动。见 `protection-check.json`。
- 所有新产物放在独立证据目录，未安装覆盖现用产物。final10 对全部生产 Java 源码重新编译；JAR 只从 distribution 复用非 class 资源。native 也从 final10 的源码快照重建。
- 机器：80 CPU cores、约 251 GiB RAM、两块 Tesla P100 PCIe 16 GB；CUDA 12.4、JDK 12，Java `--release 11`。native 使用 `-O3 -lineinfo -std=c++17 -Xptxas=-v -gencode=arch=compute_60,code=sm_60`。
- 每次运行目录都有 `command.json`、`command.sh`、`run.log`、`result.json`；命令使用绝对 JAR/native 路径，并清除外部 GPU/JVM 注入变量。`manifest.json` 保存每个生产源文件及产物 SHA-256。

最终产物均在 `/data/tmp/nano-recursion-20261114/final10`：

| 产物 | SHA-256 |
|---|---|
| `current.jar` | `435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a` |
| `native/libtlc_gpu_checked_semantic.so` | `72887b73a4c9a6bb1fd9a8df71553a5966bbedd28f8aa9fbfe8408d605ab7656` |

`final10-class-provenance.json` 对 1,098 个生产 class 逐字节核对；测试 classpath 无生产 class 覆盖。`final10/validation-source` 和其 manifest 保存本次测试/辅助程序的源码快照，与当前工作区一致。构建参数及 GPU/驱动/JVM 环境分别保存在 final10 manifest、构建日志及 `final-environment.json`。完整 Nano 命令见 [final10-nano-commands.sh](/data/tmp/nano-recursion-20261114/final10-nano-commands.sh)；执行时须使用这套新产物，现用 dist JAR/native 未被替换。

## 实际调用链与根因

CPU TLC 的 `SymbolNodeValueLookupProvider.getOpContext/getVal` 把表达式实参绑定为携带调用者上下文的 `LazyValue`。`Tool.evalApplImpl` 在需要参数时求值，调用环不靠无限编译展开处理。

GPU 原表达式编译器通过内联用户算子生成有限 IR，遇到递归定义明确拒绝。Next 编译器还会为动作展开、动态域和 primed 变量生成顺序分析算子依赖；只在表达式入口删除拒绝条件，会让这些分析反复展开调用环。因此需要同时扩展编译分析和现有 IR 求值器。

当前实际链路为：

```text
CPU FastTool 解析/语义处理/Init
  → GpuCheckedExecutionPlan / GpuCheckedSemanticDescriptor
  → GpuCheckedTlaSuccessorCompiler（Next 的关系及依赖顺序）
  → GpuCheckedTlaIRCompiler（值表达式及递归子程序）
  → GpuCheckedTlaSuccessorIR（既有程序打包/常量重定位）
  → GpuCheckedAutoFrontier / GpuTlaCheckedFrontier
  → GpuCheckedNativeBackend / GPUCheckedKernel JNI
  → genericFrontierRunGpuSegment / 既有 CUDA Next kernels
  → 同一 IR 求值器的普通或调用帧入口
  → 原有检查分配、canonical fingerprint/digest、visited、稳定 ID
  → 需要活性时进入原有共享 canonical-ID CSR、标签及 SCC/tableau
```

解除递归编译阻塞后，本次还发现一个真实的后继遗漏：`requiresNextState()` 没有沿 `LazyValue` 及编译期模块替换解析实参，也没有处理 LET。Nano 的 `ValidateSignature` 将 `lastHash'` 作为 `expectedHash` 传入，`signature.data = expectedHash` 因而被误排为赋值前的 filter。GPU 读取旧的 lastHash，合法后继被滤掉。这项错误来自通用编译依赖分析，与算子名称无关。

证据不是总状态数推断：`nano-medium-representative-oracle-4` 在相同完整 source 上发现第七层缺 61 个 VIEW 后继；`nano-single-source-11` 保存的单一 source 为 CPU 22/GPU 20，直接 GPU Next 枚举也缺失；IR 日志显示相关 filter 排在 lastHash 赋值前。修复后 `final9-single-source` 为 CPU/GPU 22/22，两个独立 ProcessBlock 实例分别 2/2、1/1。

修复在准备阶段解析词法实参、LET 和模块替换；生成器依赖收集同步处理替换及量词域。没有新增逐候选分析或状态复制。`GGpuPrimedLazyFilters` 对普通和递归包装后的 primed 实参，用 CPU Next 独立验证完整后继集合。

主要修改位置：

| 文件 | 本次职责 |
|---|---|
| [GpuCheckedRecursiveAnalysis.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedRecursiveAnalysis.java:14) | 调用环依赖摘要及不动点 |
| [GpuCheckedTlaIRCompiler.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIRCompiler.java:323) | 子程序登记、词法捕获、延迟参数 |
| [GpuCheckedTlaSuccessorCompiler.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaSuccessorCompiler.java:1453) | 递归值依赖与 primed lazy 筛选顺序 |
| [GpuCheckedTlaIR.java](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIR.java:82) | 调用 ABI、校验、保守尾调用转换 |
| [GPUCheckedTla.cu](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:3372) | 显式 arena、启动选择、分段与错误传播 |
| [GPUCheckedTlaEvalBody.cuh](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTlaEvalBody.cuh:1) | 同一求值循环的指令实现，按编译期开关包含 |

[递归语义回归](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/test/tlc2/tool/gpu/GpuCheckedRecursiveValueTest.java:89) 包含 primed lazy 筛选、整批容量错误和配置栈保持；原有测试修改只把“拒绝递归”预期更新为编译到调用帧，没有删除实际检查。

## 调用图、IR 和参数语义

`GpuCheckedRecursiveAnalysis` 在有限语义符号集合上做单调不动点计算，汇总读取、primed 依赖和动作组合，按实参替换形式参数依赖，处理 LET、量词绑定和模块替换。调用环不通过无限内联展开。

普通非递归算子保留原内联路径。递归函数按语义节点、当前/下一状态读取模式及必要词法捕获登记，登记入口后再编译函数体，允许直接递归与相互递归。延迟实参编译为调用者上下文中的 thunk。每个表达式最多 64 个局部绑定，局部槽按活动调用环境寻址，不覆盖被挂起的调用者。

嵌入式子程序 ABI 为 v1，原根表达式 RETURN 后追加子程序和实参 thunk：

| opcode | 含义 |
|---|---|
| CALL 71 | 高 32 位为实参个数，低 32 位为表达式内目标偏移 |
| THUNK 72 | 延迟表达式入口及调用者环境 |
| BIND_ARGUMENT 73 | 在当前帧的局部槽绑定实参 |
| FORCE_LOCAL 74 | 在捕获环境求值，或读取本次调用已求出的值 |
| SUBRETURN 75 | 恢复返回位置、栈边界、局部环境和循环栈边界 |
| FUNCTION 76 | ABI 版本、arity 和保守严格性标记 |
| TAILCALL 77 | 通过证明的单形参自身尾调用复用帧 |
| EVAL_ARGUMENT 78 | 在旧环境完成严格实参求值后再复用帧 |

Java/native 校验版本、arity、入口、长度、槽索引及执行容量。目标相对各表达式，原常量重定位继续使用。没有更改 CSR、JNI 状态值编码或状态身份格式。

未使用的实参不会被无条件提前求值，包括含除零表达式的实参；IF/CASE、短路和延迟环境均有 CPU 对照。实参缓存只在一次兼容的求值环境内生效，不跨 source、next 绑定或状态缓存。返回结果继续引用既有值堆；返回时不释放仍可能被结果引用的复合值。

尾调用优化仅接受自身调用、单形参、前导条件证明严格需求值该形参，且 CALL 位于直接返回位置的情况。新实参在旧环境中求完并物化后才复用帧；多参数交换、相互递归、非尾调用使用普通延迟调用。此优化不保证消除临时值分配或保证终止。

## GPU 临时空间与错误处理

调用帧在同一 IR 循环里显式管理，不使用 CUDA C++ 算子递归，不逐次 malloc，也不在压栈上做跨线程原子操作。每个活动 lane 独占 host 管理的 device arena 切片。

资源上限是 64 个活动环境（包括根和实参求值环境）、512 个存活 thunk、64 个局部槽；原操作数栈 256 项、循环栈 64 项仍保留。它们是执行容量，耗尽必须失败，不能作为语义递归截断。final10 的内部临时槽由 32 字节压紧为 24 字节，字段访问不变，也不进入值堆或 JNI；推算每个调用切片为 54,536 字节。

递归 segmented Next 启动最多同时准备 1,024 个 lane 切片，约 53.26 MiB，在既有批次内分段处理所有 source。普通程序不分配该 arena。递归活性 metadata/stuttering 的某些入口按实际 lane 数扩容，不能把 53.26 MiB 视为所有组合的统一上界；大图该组合仍需单独评估。

操作数栈、循环栈、调用帧、thunk 和值堆错误通过既有 status 传播。GPU 可能已对同批早先候选做局部 visited/CSR 写入，但遇错整次检测终止，不发布成功层或继续给出完整性质结论。新 `GGpuRecursiveCapacity` 专门验证一个成功候选与一个帧耗尽候选同处一个批次：CPU 可枚举两个；GPU 必须异常退出，不能成功结束。

初版局部调用帧导致 CUDA 栈溢出，已被全局临时 arena 替代。中间产物又出现已有命名函数测试的栈回归：非递归 kernel 静态帧 64,976 → 65,968 字节；standalone IR 验证入口将明确配置的 96 KiB 栈降为 64 KiB，暴露越界。final10 一方面压紧内部临时槽，一方面让 standalone 初始化保留已经配置的较大栈；没有增大默认栈或其他全局容量。最终资源、默认 64 KiB 测试及性能结果须共同验收。

## 架构保持与能力边界

CPU 仍解析、Init 和执行既有分配的检查；GPU 仍生成 Next、计算完整状态或 VIEW 的 fingerprint/digest、维护 visited 与稳定 ID。完整代表状态继续用于后继和检查。调用帧不进入身份，也没有新增 visited、执行引擎或活性图。

无递归 IR 在准备/启动时选普通入口，预处理移除 CALL 分派和帧逻辑；无递归 kernel 不分配或复制调用帧。两个入口包含同一 `GPUCheckedTlaEvalBody.cuh` 指令实现。检查执行位置及现有 CSR/SCC/tableau 分配不因递归强制改变。

| 组合 | 当前验证口径 |
|---|---|
| 直接/相互/非尾递归值、返回后算术及多次调用 | 设备求值与 CPU TLC 比较 |
| LET、捕获、模块替换、延迟错误实参、动态局部绑定、当前/下一状态 | 小模型与逐表达式/后继 oracle |
| 递归 Next + 投影 VIEW、忽略字段仍参与 Next/检查 | 完整小模型、真实不变量反例及 CSR 图 oracle |
| 递归值 + CPU labels/SCC | 完整小图及 WF/tableau/真实活性反例 |
| 递归值 + GPU labels/SCC | 完整小图边/标签 oracle；不能外推大图或所有宽标签组合 |
| 递归 VIEW 表达式 | native 明确拒绝 `recursive VIEW expressions are not yet supported` |
| 生成后继的递归动作关系 | 编译器明确拒绝；没有 CPU Next 回退 |
| 递归高阶形式参数/算子值实参 | 编译器明确拒绝，尚无闭包支持 |
| 在递归运行时形参内部再加 prime | 明确拒绝；与受支持的 F(x') 不同 |
| resident/drain、大图递归 metadata、高阶或组合式递归动作、递归与复杂对称 VIEW | 未完成全面设备验证，不宣称支持 |

## 原始 Nano 配置与 CPU 对照

两份原 cfg 均声明 TypeInvariant、SafetyInvariant、VIEW，保留默认死锁检查。Spec 没有要求活性性质，不能宣称已验证 Nano 活性。原 SafetyInvariant 只引用 CryptographicInvariant；PublicKeyOf 由动作和 CryptographicInvariant 调用，BalanceAt / ValueOfSendBlock 由发送块校验等动作调用，均属于原配置的实际路径。BalanceInvariant 未列入配置，因此虽然定义了 SumBag，本次原配置不代表执行或验证了 SumBag。SumBag 类型的非尾递归由独立语义 fixture 覆盖。

起始重建产物对两个 cfg 都复现递归值编译拒绝，Init 为 1，深度 0。attempt6/7 的 Medium 虽退出 0，但因真实后继遗漏不能接受；日志保留。

纯 CPU Medium：退出 0，1,120,079 generated / 530,587 distinct / queue 0 / depth 11，31.241 秒，无错误。纯 CPU Large：300.719 秒预算超时退出 124；最后进度 9,408,918 generated / 6,353,340 distinct / queue 4,555,734 / depth 10，尚无完整结论。CPU 命令不含 GPU 执行属性。

| 原始配置及路径 | 退出码 | 墙钟秒 | generated / distinct / queue 或 frontier | 深度 | 最终结论 |
|---|---|---|---|---|---|
| Medium CPU | 0 | 31.241 | 1,120,079 / 530,587 / 0 | 11 | 完整，无不变量或死锁错误 |
| Medium final10 GPU | 0 | 411.083 | 1,120,079 / 530,587 / 0 | 11 | 完整，无不变量或死锁错误 |
| Large CPU | 124 | 300.719 | 9,408,918 / 6,353,340 / 4,555,734 | 进度 10 | 超时，未完成 |
| Large final10 GPU | 124 | 901.641 | 445,662 后继 / 322,139 / 291,240 | 最后完整层 6 | 超时，未完成 |

Large GPU 行的 generated 不含 Init，统计取自最后完整层，并非被终止时尚未完成的第七层部分计数。CPU 行取自进度日志，两端未完成运行的统计不能当作相同工作量性能比较。原配置没有活性要求，以上均不声称验证了 Nano 的活性。

最终产物的 `final10-representative-oracle` 对 GPU 实际选取的全部完整代表状态，用 CPU TLC 枚举每个动作，比较规范化 VIEW 值的 SHA-256 清单，并确认 GPU 完整代表是 CPU 的实际后继：全部 11 层无缺失/额外后继，530,587 distinct，CPU 枚举 1,120,078 个后继，638.984 秒，退出 0。加 1 个 Init 即 CPU CLI 的 generated。逐层结果和规范化清单摘要保存在运行目录及 `final10-representative-oracle-output`。它证明同源后继集合一致；没有把独立 CPU CLI 遍历的每条边另存一份大图，不能声称两份大图文件已经逐边比较。前版 final9 的完整 oracle 也通过，561.606 秒，作为历史证据保留。

最终 CLI 的 Medium 全量结果见下文。每条命令都保存完整环境、执行位置及容量。Nano 验证因实际值堆溢出证据，将该次运行 extra heap 从 33,554,432 增为 134,217,728 words；全局默认和性能比较参数均未改。

## 回归与性能验证口径

下文分别统计新增独立 JVM、32 个既有相关方法、16 个既有 VIEW 方法、CSR 包和六个宽标签/WF/SF/tableau 方法，以及合并 JVM 的结果。错误性质、资源失败及明确拒绝是预期非零退出，不能混同测试失败。

已知 baseline 也失败的 `GpuCheckedSemanticDeviceTest.deviceCanonicalizationAndSetToSeqMatchTlc` 为不支持 Java override `IsInjective`。合并 JVM 存在 TLC 共享符号/模型缓存污染，baseline 和中间版本均失败；不能把独立 JVM 通过表述成合并套件通过。部分全库测试源在既有工作中无法编译；本次只报告实际编译和运行的相关测试，不宣称全库通过。

性能协议：同一 GPU 1、JVM `-Xms128m -Xmx4g -XX:+UseParallelGC`、worker 1、seed 1、FP64 80、相同 checked-auto/unified/fp64-digest 参数，先预热，然后 AB/BA/AB 三组交错配对。逐项原始结果及每次 nvidia-smi 查询后间隔 0.2 秒的 GPU 温度/时钟/显存采样（实际间隔还包含查询耗时）均保存。固定样本的吞吐使用各层后继 generated 之和除以探索阶段时间；Elevator 阶段驱动使用总体 generated（含 Init）除以探索时间，两端口径一致。墙钟包含初始化和 JIT，不能把不同口径的绝对吞吐交叉比较。

| 模型 | 固定工作量与结论范围 |
|---|---|
| Dijkstra | 12 层，5,106 generated / 2,181 distinct；有界性能样本 |
| KVStore | 8 层，27,882 generated / 13,462 distinct；有界性能样本 |
| CoffeeCan | 32 个 Init 的 4 层切片，带 CPU 后继 oracle；有界性能样本 |
| Elevator | 原 Medium 完整检测，14,296 generated / 4,122 distinct，含最终活性检查 |
| MultiPaxos | 4 层，51 generated / 28 distinct；有界性能样本 |

历史约 0.9% 的 Dijkstra 差异属于此前 VIEW 工作，本次基线已经包含那些修改，本报告只测量本次增量。中间版本的性能数据保留在证据目录，不代替最终产物的验收。

final10 的墙钟、探索中位数、范围、吞吐、显存及 registers/stack/spill 对照见下文；各组原始数据独立保存。


final10 重建完成：Java 7.991 秒，native 1,221.799 秒；native 库体积由基线 13,876,872 增到 23085384 字节。HasCalls/HasView 的必要 kernel 组合导致二进制增长，不能称为零成本。


## final10 内核资源与回归结果

资源取自相同 nvcc 参数的 ptxas 输出和 cuobjdump，不能把 `STACK:UNKNOWN` 当作完整动态调用栈为零。

| 无递归入口 | 基线 registers / 静态栈帧 / spill store/load bytes | final10 |
|---|---|---|
| genericResidentStepKernel，无 VIEW | 255 / 64,976 / 452,372 | 255 / 62,960 / 452,372 |
| standalone gpuTlaEvalIrKernel | 245 / 30,240 / 0,0 | 247 / 28,208 / 0,0 |

standalone 入口寄存器增加 2，不能声称全部机器码资源逐项不变。两者均不含递归帧存储；完整动态栈因既有复合值递归比较无法静态确定。生产 Next 的 spill 未增加；实际性能须用下表测量。新二进制约 22 MiB，比基线约 13 MiB 大；native 构建从 588.764 秒增到 1,221.799 秒。

final10 已通过 8 个新增独立 JVM 方法（有限编译、包校验、CPU/device 值 oracle、单表达式容量错误、整批容量错误、递归动作拒绝、primed lazy 筛选、保留显式栈配置）。32 个既有独立方法为 31 通过、1 个基线既有失败（IsInjective）；此前新增的命名函数栈溢出回归已经消除。合并同一 JVM 时基线与 final10 都为 32 tests / 8 failures；这些合并结果并非通过。


final10 已完成相关串行套件：16 个 VIEW 方法、CSR pipeline 类及 6 个多字标签语义方法均通过；6 个方法包括高位独立性、自循环、WF/SF、tableau、真实反例及未支持 GPU 分配的明确拒绝。默认 65,536 字节栈下，命名函数设备测试在基线与 final10 都通过，见 `final10-named-original-stack-before` / `final10-named-original-stack-final10`。本次没有靠增加全局栈容量规避回归。

重新编译既有 `GpuSafetyInvariantPlanTest` 时，基线和 final10 都报同一处 `GpuGenericTlaIR` 类型不存在（该测试仍使用旧类名）。`stale-test-compile-before` / `stale-test-compile-final10` 保存相同诊断；它未被计为通过，也不是本次递归改动新增错误。未修复与本任务无关的旧测试 API。

完整批次容量错误的 final10 CLI 证据为 `final10-recursive-capacity-gpu`：退出 255，`status=9, accepted=1`，显示同批曾有候选被暂存，但错误没有被忽略，检测没有报告完成；CPU 相同配置退出 0。该处 successor status 9 是 VALUE_CAPACITY_EXCEEDED 外层传播码，不应与独立 IR 的 capacity code 10 混淆。


final10 两个原配置的完整可复制命令见 `/data/tmp/nano-recursion-20261114/final10-nano-commands.sh`，单次运行的 `command.json` 记录外层 900 秒预算、完整参数和环境。`final10-class-provenance.json` 验证 tests classpath 对生产 JAR 没有同名 class 覆盖，且 JAR 中全部生产 class 与本次 javac 输出逐字节一致。


最终 Medium CLI：`final10-Nano-Medium`，退出 0，411.083 秒；1,120,079 generated / 530,587 distinct / queue 0 / depth 11；TypeInvariant、SafetyInvariant 和默认死锁检查完整结束，无错误。配置的执行分配为 GPU invariant ordinal 1、host invariant ordinal 0；GPU VIEW 投影模式 2、状态根索引 [0,3]，fingerprint 和 digest 均来自 VIEW，完整状态保留。峰值值堆计数为 113,668,183 words（约 867 MiB），不等于总显存。

`final10-model-outcomes.json` 按最终 TLC 完成消息、退出码和队列重新判定完整性。旧通用 runner 的 `result.json.complete` 字段专用于 `WORKLOAD_BOUNDED_COMPLETE` 标记，不能把其中的 false 误读为 CLI 的完整检测失败，也不能把该字段用于验收原模型。

另外补跑 17 个既有模型/公平性编译方法，基线和 final10 各自 15 通过、2 个相同的 IsInjective 既有失败；涉及 Dijkstra、CoffeeCan、KVStore、MultiPaxos、量词公平动作、动作参数绑定及 tableau 变化下标。见 `compiler-related10-results.json`（34 次独立 JVM 运行）。两个最终 Compute Sanitizer memcheck（递归值 oracle 和已有命名函数设备测试）均退出 0，报告 0 errors；没有把初版 stack overflow 的旧日志删除。

`GpuRecursiveProgramAudit` 在编译阶段审计 Dijkstra、KVStore、CoffeeCan、MultiPaxos、Elevator 的完整表达式程序，CALL/TAILCALL 均为 0；结合 host 的 HasCalls 门控和普通入口的预处理证明，这些程序不分配递归 arena。显存采样存在 CUDA 动态栈保留和采样相位差异，不能将瞬时峰值差都解释为递归存储。

`GGpuPrimedLazyFiltersPlain` 的独立回归验证：相同测试源码下基线失败，明确报 `PlainNext depth=0` 应有 x=1,y=1 后继却返回空集；final10 通过，然后继续验证递归包装。分别见 `scheduling-proof-before` / `scheduling-proof-final10`。


## final10 首轮交错性能数据

下表每个版本排除预热后各 3 次，完整原始 40 次均保存、没有删除不利样本。括号为最小—最大；探索指标为各层 step 的和。Nano 同时使用 GPU 0，CPU/JVM 负载可能影响墙钟，针对波动较大的三个模型已追加无 Nano 检测进程的隔离负载补测，结果见后文。

| 模型 | 基线墙钟 s | final10 墙钟 s | 基线探索 ms | final10 探索 ms | 工作量范围 |
|---|---|---|---|---|---|
| Dijkstra | 4.976 (4.192—5.230) | 5.078 (4.134—7.712) | 2051.854 (2018.149—2055.077) | 2004.485 (1996.082—2005.427) | 固定工作量样本 |
| KVStore | 7.534 (7.334—8.135) | 7.808 (7.131—9.195) | 4962.456 (4774.333—5318.098) | 5093.638 (4663.347—5294.860) | 固定工作量样本 |
| CoffeeCan | 2.579 (1.920—2.722) | 2.879 (2.572—3.280) | 33.248 (30.222—45.959) | 37.121 (34.263—37.509) | 固定工作量样本 |
| Elevator | 15.404 (14.597—16.184) | 15.298 (15.064—15.402) | 见独立阶段测量 | 见独立阶段测量 | 完整原 Medium |
| MultiPaxos | 3.924 (3.625—4.637) | 3.623 (3.224—4.787) | 828.687 (818.834—833.336) | 823.903 (819.396—825.036) | 固定工作量样本 |

CoffeeCan 的 254 个 generated、144 个累计 distinct 来自 32 个采样 Init 的切片，不能当作全模型数量。显存使用 nvidia-smi 采样，查询后间隔 0.2 秒，实际间隔包含查询耗时：Dijkstra 两端峰值中位数 12,012 MiB，KVStore 12,020 MiB，Elevator 11,968 MiB，MultiPaxos 11,980 MiB；CoffeeCan 两端为 11,878 / 11,932 MiB，采样范围重叠且存在 CUDA 栈延迟分配影响，不能据此宣称每模型多分配了递归 arena。

Elevator 另用同一个完整原配置、同一检查路径的 `GpuRecursivePerformancePhases` 驱动测量完整探索及最终活性阶段，各 1 次预热 + 3 次交错重复，全都完整生成 14,296 / 4,122、queue 0、depth 36，并完成 finalCheck：

| 阶段 | 基线中位数（范围）ms | final10 中位数（范围）ms |
|---|---|---|
| GPU 初始化及 Init 插入 | 846.204 (663.504—1166.196) | 1456.002 (998.528—1519.249) |
| 完整探索 | 8083.835 (7456.256—8226.982) | 7343.124 (7342.671—7609.425) |
| 完整活性检查 | 3704.937 (3643.929—3829.751) | 3710.116 (2645.395—3767.332) |
| 整个阶段驱动墙钟 s | 14.000 (13.603—14.405) | 13.799 (13.049—14.520) |

初始化中位数增加约 610 ms；本组整个完整运行的中位数减少约 201 ms，不能据此声称初始化成本不存在。二进制和 kernel 组合增加是实际成本，初始化变化尚未单独归因。以上 CLI、阶段驱动及固定工作量驱动是不同口径，数据分别保存，没有混作同一次运行。首轮 KVStore 探索 +2.64%、CoffeeCan +11.65%（约 3.87 ms）的范围均重叠；后文六对隔离补测没有复现这些下降。初始化阶段的隔离复验见后文。


## 原始 Large 的实际限制

`final10-Nano-Large` 按保存的 900 秒外层验证预算停止，墙钟 901.641 秒、退出 124。最后完整 BFS 层为 6：445,662 个后继 generated（不含 Init），322,139 distinct，frontier 291,240，峰值值堆计数 109,925,406 words。第七层扩展未结束，没有完整安全性、死锁或状态图结论。日志没有新的 IR 能力拒绝或性质违反，不能把超时解释成模型通过，也不能据此证明架构永远无法完成 Large。

本次两份原 cfg 均未修改，但 Large 的后续完整验证仍需要更长运行及更大的资源规划：当前命令 hash capacity 为 1,048,576，低于独立 CPU 未完成运行已达到的 6,353,340 distinct。该配置后续有资源容量限制；本次实际停止原因是时间预算，并没有运行到 visited 满错误。没有将 visited 资源限制当作有界成功，也没有静默丢弃状态。未无依据修改全局默认或其他模型的测量参数。

CPU Medium 墙钟 31.241 秒，GPU final10 411.083 秒，约为 CPU 的 13.16 倍；该 GPU 递归路径当前较慢。两端执行位置和实现不同，这个比值不是隔离出的“调用帧开销”。起始 GPU 产物不支持递归、无法完成同一 Nano 工作量，所以没有可作为递归增量性能基线的旧 GPU 全量结果。递归 arena 的约 53.26 MiB、更多显式帧读写、较大的 native 二进制和构建耗时是已知成本；完整状态、动态值和 host 检查仍有原有成本，尚未逐项剖析。


Nano 的 GPU 0 显存采样保存于 `final10-nano-gpu-samples.jsonl`，按各命令/结果时间戳汇总在 `final10-nano-memory-summary.json`。Large 全段与最终代表状态 oracle 的采样峰值均为 12,818 MiB；Medium 只覆盖后半段，观测峰值也是 12,818 MiB，不能称为其全程峰值。采样包含 nvidia-smi 查询耗时，实际间隔中位数分别约 1.52 秒（Large）、1.76 秒（oracle）、0.53 秒（Medium 已采部分）；这些是整块 GPU 的占用，不能解释为递归 arena 的独立增量。


## 隔离负载的重复性能比较

Nano 的最终 CLI/oracle JVM 退出后，在同一 GPU 1、相同 JVM/模型/参数下追加 1 次预热及 6 对 AB/BA 交错实测（总 42 次）。同一时段只运行本次一个模型 JVM；系统其他服务保留。每次工作量、检查合同和退出码一致，全部原始数据保存于 `final10-isolated-performance.json`，统计见 `final10-isolated-performance-summary.json`。未删除首轮的不同结果，也未把两组不同负载下的绝对时间混在一起。

| 模型 | 基线墙钟 s（范围） | final10 墙钟 s（范围） | 基线探索 ms（范围） | final10 探索 ms（范围） | 探索变化 |
|---|---|---|---|---|---|
| Dijkstra | 8.494 (7.687—9.945) | 8.191 (7.846—10.544) | 2043.882 (2031.732—2141.213) | 2018.305 (2013.431—2088.367) | -1.25% |
| KVStore | 12.830 (11.444—13.919) | 12.602 (11.045—12.807) | 6802.943 (6628.698—7597.749) | 6196.609 (6020.895—6841.210) | -8.91% |
| CoffeeCan | 6.463 (5.229—7.788) | 5.506 (4.926—6.885) | 43.184 (38.539—57.972) | 41.884 (35.698—57.761) | -3.01% |

以上都是固定工作量样本，工作量与首轮相同，不是原模型全量检测。三者首轮的耗时增加没有在隔离组复现；结论仅限这些模型和工作量。CoffeeCan 的探索仅几十毫秒，容易受调度及同步波动影响，不将表中下降称为确定加速。

| 模型 | 基线 generated/s 中位数（范围） | final10 generated/s 中位数（范围） | 基线 / final10 采样显存峰值中位数 MiB |
|---|---|---|---|
| Dijkstra | 2498.2 (2384.6—2513.1) | 2529.8 (2445.0—2536.0) | 12012 / 12012 |
| KVStore | 4100.3 (3669.8—4206.3) | 4499.9 (4075.6—4630.9) | 12020 / 12020 |
| CoffeeCan | 5888.7 (4381.4—6590.7) | 6064.7 (4397.4—7115.3) | 11582 / 11580 |

Dijkstra 和 KVStore 的每次采样峰值分别稳定为 12,012、12,020 MiB。CoffeeCan 的基线采样范围 11,578—11,932 MiB，final10 为 280—11,586 MiB；其中一次短运行只捕获到初始化阶段的 280 MiB，存在漏采峰值，不能以此估计该运行真正峰值或宣称显存下降。采样是整块 GPU 占用，CUDA 动态栈及时间相位也会影响数值。所有每次采样记录均保留。


隔离固定样本的设备温度为 37—41°C。nvidia-smi 每次查询后等待 0.2 秒，实际采样间隔的各次中位数为 1.68—2.12 秒，见 `final10-isolated-sampling-summary.json`；不是固定 5 Hz 的显存分析。未完成完整 SASS 与 occupancy 分析，不据静态帧下降宣称所有资源或机器码性能不变。


## Elevator 初始化差异的隔离复验

为核查首轮初始化中位数增加约 610 ms，再在隔离条件下运行同一完整原 Medium 配置：1 次预热 + 6 对 AB/BA 交错实测，总 14 次。每次均为 14,296 generated / 4,122 distinct / queue 0 / depth 36，并完成最终活性检查；没有删减检查或改动原配置。原始数据为 `final10-isolated-phase-performance.json`，汇总为 `final10-isolated-phase-performance-summary.json`。

| 指标 | 基线中位数（范围） | final10 中位数（范围） | 中位数变化 |
|---|---|---|---|
| 完整驱动墙钟 s | 17.992 (15.610—20.172) | 16.267 (14.918—18.369) | -9.59% |
| 初始化及 Init 插入 ms | 3319.685 (2832.537—3635.715) | 2956.635 (2692.177—3680.678) | -10.94% |
| 完整探索 ms | 7695.692 (7010.371—9258.227) | 7285.018 (6971.659—8178.031) | -5.34% |
| 最终活性检查 ms | 3344.877 (2600.320—3640.703) | 2667.841 (2556.530—3483.034) | -20.24% |
| 探索 generated/s | 1858.0 (1544.1—2039.3) | 1962.4 (1748.1—2050.6) | +5.62% |
| 采样显存峰值 MiB | 11968 (11968—11968) | 11968 (11968—11968) | +0.00% |

首轮初始化增加没有在这 6 对复验中复现，不能认定为本次递归机制导致的固定初始化回退。两组绝对时间不同，系统负载和测量驱动开销明显；不把本组下降当作确定加速，也不把首轮数据删除。初始化包含准备、原有 GPU 初始化和 Init 插入，未进一步分离动态库加载成本。

## 验收结论与剩余工作

- **架构**：保持 checked-auto + unified 的原职责，未新增引擎、visited、身份体系或活性图，未回退 CPU Next，未把 VIEW 去重迁到 CPU。原始 Nano 模型与 cfg、起始其他工作和现用产物均保留。
- **递归语义**：直接、相互和非尾值调用、延迟参数及保守尾优化已有 CPU/device 对照。容量耗尽明确失败；同批部分候选成功不允许检测继续报告完整结论。额外修复 primed lazy 实参的依赖顺序，最终 Medium 全部完整代表的后继集合通过 CPU 对照。
- **Nano 完整性**：Medium 原配置完整通过；Large 在 900 秒预算内未完成，CPU Large 参考也未完成。两份配置均完整结束的目标尚未达成。Large 的下一步是更长运行和以实际内存需求规划该次命令的 visited/frontier/值堆容量；当前没有新的编译能力拒绝证据，不能宣称 Large 已通过或架构无法完成它。
- **性能验收**：在本次同机、同 GPU、同参数的五个代表模型及已记录工作量中，最终重建产物未发现超出测量波动、可重复确认的性能回退；三种固定样本与完整 Elevator 的隔离复验没有复现首轮差异。该范围内满足性能验收条件。Dijkstra、KVStore、CoffeeCan、MultiPaxos 的有界性能样本不证明其完整检测结论，也不能保证所有模型、所有规模或每个阶段零开销。
- **实际成本**：递归 Next 的 arena 约 53.26 MiB，递归活性 metadata 某些组合可能分配更多；native 库增大约 66%，构建时间增大约一倍，standalone 无递归入口增加 2 个寄存器。Medium GPU 411.083 秒，对比 CPU 31.241 秒，当前递归路径没有获得整体加速，需另行剖析吞吐瓶颈。
- **能力边界**：递归 VIEW、高阶递归实参、生成后继的递归动作及递归运行时形参内部加 prime 明确拒绝；Nano 的投影 VIEW 不属于递归 VIEW。resident/drain、大图递归 metadata、复杂对称组合、全部宽标签与递归组合未全面验证。递归与 CPU/GPU 标签及 SCC 的验证限于报告中的小图。未完成完整 SASS/occupancy 分析或全库测试。
- **测试限制**：既有 IsInjective 支持失败、合并 JVM 的 8 项相同失败和旧测试源码编译失败仍保留；没有将其算作通过。新增测试、现有独立方法、预期性质反例、容量错误、明确拒绝与未运行项分别记录。

最终证据索引：`final10-delivery-index.json`；源码及已有工作的保护复核：`final10-final-protection-check.json`；原始配置实际结论：`final10-model-outcomes.json`；最终完整后继对照：`final10-oracle-outcome.json`。构建产物未安装到默认路径，也未创建提交。

## 2026-11-15 继续验收：基线、口径与限制

本节记录在上述 final10 正确性基线上进行的后续工作，取代上文对 Large 停止原因和当前性能的概括。源码没有提交，也没有安装候选到默认产物位置。

证据根目录为 `/data/tmp/nano-recursion-20261115`。`baseline/status.txt`、`baseline/dirty.patch` 保存继续工作时的全部已跟踪修改及 untracked 清单。`baseline/manifest.json` 对当前生产源码逐文件核对 final10 的源码清单，确认全部一致，因此复用 final10 JAR/native，而非按文件时间猜测产物对应关系。基线仍是上文 SHA-256 为 `435b4363…` 的 JAR 与 `72887b73…` 的 native。原 Nano 两份 TLA、两份 cfg、默认 dist JAR、根目录 native 的摘要亦保存在该 manifest。CUDA、驱动、JVM、系统环境在 `baseline` 下单独保存。

此次工作区新增三个诊断驱动 `tools/GpuRecursionLayerProbe.java`、`tools/GpuRecursionMicroProbe.java`、`tools/GpuRecursiveEdgeAudit.java` 和 `experiment/simple/GpuRecursionProfile`，不进入生产 classpath。独立的 observation JAR 只增加计时或只读 oracle hook。算法候选先在证据目录的独立源码快照构建、完整验收，三对端到端收益稳定后才把四处压缩修改应用到工作区 `GPUCheckedTla.cu`。没有改生产默认容量、批大小、GC、同步或检查分配策略。

`GpuRecursionLayerProbe` 调用现有 checked-auto frontier，继续执行原配置的检查，并在指定完整层数后报告 `full_model=false`，用于固定工作量剖析。它不提供完整检测结论。早先试用 `tlc.gpu.generic.max.depth=5` 的 CLI 命令没有限制本版本主循环，这些 `output-profile` 运行已停止并排除出有效固定工作量比较，日志保留。

### Medium 正确性基线及当前 oracle

基线纯 CPU CLI 和 GPU CLI 均完整得到 generated **1,120,079**、distinct **530,587**、queue **0**、depth **11**，无 TypeInvariant、SafetyInvariant 或死锁错误。原配置没有声明活性性质，未把 Nano 运行描述成活性通过。

候选 native 的 `candidate-medium-oracle` 已退出 0，462.954 秒，全部 11 层 CPU/GPU 后继 VIEW 集合 missing=extra=0，530,587 个不同 VIEW；CPU 对 GPU 选取的完整 source 代表枚举了 1,120,078 个后继，加 Init 即 CLI generated。每个新 GPU 完整代表均为 CPU 实际后继，规范化清单保存在 `output/cpu-views-*.sha256` 与 `gpu-views-*.sha256`。

上述 oracle 的精确范围是：以 GPU 实际保留的完整代表为共同 source，用 CPU TLC 独立 Next 求值比较每层新增 VIEW 集合，并验证完整代表。规范化值用 SHA-256 清单存储，存在其摘要碰撞假设。

为补齐普通边及全部稳定 ID 的核对，新增 observation-only `tools/GpuRecursiveEdgeAudit.java`：在独立 `edge-audit-java/current.jar` 的原完整边 sidecar 中插入观察 hook，逐 source 用 CPU TLC 枚举**完整后继多重集合**，逐 GPU 边用长度编码的完整规范化值精确消去对应项（该核对不使用 SHA-256 代替值相等），包含目标已经 visited 的边。同步检查 source/target stable ID 与规范化 VIEW 的双向映射、CPU VIEW FP64 与边上的 GPU fingerprint 相等。观察器不决定 visited 或 GPU 下一层；原检查和 commit 继续执行。

`candidate-medium-edge-audit` 已完整退出 0：11 层、CPU/GPU 普通边均 **1,120,078**，全部 source 的完整后继多重集合无缺失/额外，所有 **530,587** 个 visited 身份都进入 stable-ID/VIEW 双射，ID 范围 1…530,587 无空洞。本次 Nano synthetic stuttering 数为 0，这项不能据该运行宣称已覆盖；其覆盖来自独立设备回归。完整命令、观察 JAR 源码及摘要、逐层计数和退出结果分别保存。编译观察器时一次缺少 `Tool` import 的错误已修复，日志保留。

这两个 oracle 都在 GPU 实际选择的完整代表上做独立 CPU Next 求值；没有另外保存独立 CPU CLI 选择代表所得的两份完整图文件，不把它们表述成独立两份 CPU/GPU 图文件逐边差分。常规生产 JAR 没有观察 hook。

### Large 的实际停止原因及资源预算

首先用同一 final10 产物、原始 Large 配置、原 JVM 和原资源参数，将外部时间预算延长到 1,800 秒，保存于 `large-diagnostic`。该运行在 1,571.418 秒自然退出 **255**，而非时间终止，错误为：

```text
generic GPU segmented successor staging failed
(status=1, accepted=51613, edgeCount=110465,
 stateCapacity=262144, edgeCapacity=262144)
```

最后完整层为 6；第 7 层没有提交。`semanticFindOrInsertFingerprintLayout` 在 visited 探测完全部槽后设置 overflow；`genericFrontierRunGpuSegment` 把 overflow 且原 status 为 OK 转成 successor status 1。日志中的 accepted/edgeCount 均未到容量，递归帧耗尽则走 IR status 10 → successor status 9。因此此错误强烈指向 visited 表满，而不是递归帧容量。故障瞬间的 visited 占用未单独导出，不能把推断说成已经测得 100% 占用。

层统计如下；generated/accepted 是该层增量，distinct 是累计值，frontier 是层提交后的下一层 source 数。后继 generated 不含 Init。

| 完整层 | generated | accepted/frontier | 累计 distinct | 重复比例 | native ms | 全层 ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2 | 3 | 0.00% | 54.43 | 58.71 |
| 2 | 20 | 20 | 23 | 0.00% | 100.40 | 109.72 |
| 3 | 240 | 220 | 243 | 8.33% | 182.08 | 205.43 |
| 4 | 3,160 | 2,420 | 2,663 | 23.42% | 432.99 | 552.11 |
| 5 | 41,336 | 28,236 | 30,899 | 31.69% | 6,730.68 | 7,967.73 |
| 6 | 400,904 | 291,240 | 322,139 | 27.35% | 316,565.71 | 332,384.09 |

第 6 层结束时，累计 D2H payload 为 435,675,848 bytes，230 次 D2H 调用，D2H wait 约 160 秒。这里的 wait 包含等待同 stream 之前的 compaction kernel，并非实测 PCIe 复制耗时；不能用 payload/wait 推算 PCIe 带宽。`time -v` 最大 RSS 为 3,998,104 KiB。该次最初的逐秒采样读到了 time 包装进程，不能代替 Java RSS；后续资源预算运行已按子进程查找 Java PID 修正采样。

随后 `large-resource-budget2` 对这一次全量尝试使用显式资源预算：

| 资源 | 此次设置/上限 |
|---|---|
| JVM | `-Xms128m -Xmx16g -XX:+UseParallelGC` |
| visited capacity | 16,777,216 |
| frontier segment / output maximum states | 8,192 / 8,192 |
| accepted capacity | 262,144 |
| 时间 | 1,800 秒 |
| GPU 显存 | 14,848 MiB |
| host RSS | 24 GiB |
| 本次输出目录 | 2 GiB |
| 递归 arena | 1,024 lanes，共 55,844,864 bytes；每 lane 64 环境、512 thunks、64 locals |

完整命令、预算、每秒进程/GPU采样及定期 `jstat -gc` 保存在运行目录。外部监视器在任何上限超出后终止进程组，不继续发布检测结论。递归 arena 的静态容量已知，内部耗尽沿原错误路径 fail-stop；本次没有设备峰值计数器来导出活动帧/thunk 高水位，不能报告容量余量百分比。先前一次 segment=4096、output=8192 的无效预算被准备阶段正确拒绝，保存在 `large-resource-budget`；这不是模型性质失败。

修正预算的运行在 1,803.885 秒因 **TIME_BUDGET** 停止，进程返回 -15。最后完整层为 **7**：累计后继 generated **2,439,318**、distinct **1,724,687**、frontier **1,402,548**；第 8 层尚未提交。GPU 采样峰值 **13,096 MiB**，Java RSS 采样峰值 **10,072,551,424 bytes**，均未触及设定上限。第 6 层 native/全层为 36,058.52/45,067.64 ms；第 7 层为 336,914.75/387,629.75 ms，单层生成 1,993,656、接受 1,402,548，重复比例 29.65%。第 7 层后累计 D2H payload 2,470,469,320 bytes，D2H wait 约 0.227 秒。

该次 114 个有效 `jstat -gc` 样本显示，Java heap used 采样峰值约 5.35 GiB，committed 峰值约 9.16 GiB；最后一个样本累计 GC 11.534 s，不能解释大部分 1,800 秒。1,264 个 GPU 样本的间隔中位数为 1.038 s，utilization 中位数 100%，85.84% 样本至少 90%，12.42% 样本为 0%。这些是采样值，不是逐阶段硬件计数；它们支持运行主要等待 GPU 活动结束，不能证明 SM 饱和，也不能提供递归自身的耗时比例。汇总见 `large-resource-observations.json`。

扩大预算同时改变 visited 和分段资源，不是单变量优化对照；不能把第 6 层快约 7 倍归因于某一改动。证据支持：原配置资源不足会导致失败，候选数量约按层显著增长，原大块 compaction 存在高代价重试；扩展预算后的直接停止原因是时间。没有观察到该次显存/RSS超限、递归帧耗尽或性质违反。未完成的第 8 层不能据此作完整安全性、死锁或容量结论。

Large CPU 参考仍只有历史 300 秒未完成样本：9,408,918 generated、6,353,340 distinct、queue 4,555,734。它不是完整 oracle，也不是与上述 GPU 相同层数的性能对照。**Large 仍 NOT_VALIDATED；没有宣布完整通过。**

### 分阶段剖析与递归微实验

固定 Large 原配置前 5 层：generated 44,758、distinct 30,899、frontier 28,236，driver 明确报告 `full_model=false`。frontier 的 source 编码大小及各层 Java heap、generated、accepted、重复比例、值堆和传输统计保存在 `large-depth5-*` 的 `RECURSION_PROBE_LAYER`；完整第 6/7 层只有上述 CLI 原有观测，没有 source 编码大小和每层帧高水位，不补造数据。

`nvprof` 的 CUDA kernel 时间显示：

| 相同前 5 层 | Next 融合内核 | mark accepted | copy marked | map roots | 实际 D2H memcpy |
|---|---:|---:|---:|---:|---:|
| 原 output=131072 | 3.48272 s | 1.49574 s | 1.77960 s | 176.87 ms | 3.2132 ms |
| 仅 output=8192 | 3.44396 s | 5.3761 ms | 1.4003 ms | 0.0947 ms | 3.3249 ms |
| 独立候选，output 仍 131072 | 3.48380 s | 193.20 ms | 1.6435 ms | 0.0844 ms | 3.2186 ms |

只改变 output 上限的实验说明，过大的 compaction chunk 会填满 sharing 表，随后失败重试中的长探测及复制成为实际瓶颈。原 Mark/Copy/Map 约占该样本 GPU activity 的一半。更小 output 并不减少 Next 工作量，复制调用次数增加也不等于性能必然下降。这个参数实验没有被安装成全局默认。

Next 内核融合了普通 IR、递归值、canonicalization、VIEW、FP64/digest 和 visited；该 3.48 秒不是递归调用自身的时间。P100 上的 PC sampling 在 period=10/20/26、缓冲区加大后仍丢失约 45%—97% 样本，保存在 `large-depth5-pc*`。保留样本提示字符串查找及局部槽复制值得后续研究，但**不能作为可靠时间占比**。没有据这些样本实施字符串、调用帧或值语义优化。Nsight Compute 不支持该 Pascal 设备，本次使用 nvprof；未完成 Nano 各融合子阶段、spill stall、occupancy、实际活动帧数量的独立计量。

进一步的 `large-depth5-launch-trace` 保存了 CUDA launch geometry：7 次 Next 的 grid 为 1/1/1/2/8/8/3 blocks，每 block 128 threads、255 registers/thread。对应源码 `genericFrontierRunGpuSegment` 对 HasCalls 的 launchCapacity 上限为 1,024，GPU driver 查询确认 P100 有 56 个 SM。因此最大一次 launch 的 8 个 blocks 也只能同时占用至多 8 个 SM；nvidia-smi 的 GPU busy=100% 不能解释为 SM 全部利用。这个并发上限是已确认的调度约束，尚未用只改变 arena/launch lanes 的隔离实验测定它占整体时间多少，不能将“至多 8/56 SM”直接换算为确定加速倍数。本轮没有改变该容量/调度；提高并发必须连同 arena 预算、值堆并发与完整代表/错误传播重新验收。

单独的 `diagnostic-java` 只在原 `processEdgeBatches` 外加计时，完整 Medium CLI 得到同样 1,120,079/530,587/0、depth 11、退出 0。全层累计 399.050 s，其中 JNI/native 374.068 s，完整边解码及 CPU sidecar 检查 24.980 s（全层的 6.26%），accepted checker 0.055 ms，CSR drain 0.0017 ms；墙钟 404.34 s。sidecar 计时包含解码、状态构造和原 CPU 检查，不是单独纯谓词时间。Nano 没有活性 CSR，这个近零 drain 不代表活性模型的 CSR/SCC 成本。此观察 JAR 不作生产性能候选。

CPU 分层观察使用 `diagnostic-cpu-java` 独立 JAR，只为原单 worker `Worker` 队列增加层切换计时，不替换 CPU BFS。`cpu-layer-medium` 完整退出0、计数和性质结果相同；第1—11层分别约 9.43/30.18/75.07/307.76/805.48/2331.24/5185.94/6139.50/5700.46/4498.98/525.61 ms，合计25.610s。逐层 sources/generated/accepted/distinct 在日志及 `cpu-layer-observations.json`。这是一次观察运行，不能与后面的独立重复CLI墙钟中位数混为同一次测量。

`micro-matrix` 有 43 个独立 JVM；每项 10 次预热 + 100 次 public JNI IR 求值，都与 CPU TLC Boolean 求值核对，全部退出 0。固定一个 shape、只改变深度 0/1/4/8/16/24；另外覆盖 direct、mutual、non-tail、多参数、未使用的含除零延迟参数以及递归返回 record。跨 shape 的算术和参数语义不完全相同，不将其差值全部归因为 arity。

| shape | depth 0 kernel 平均 μs | depth 24 kernel 平均 μs |
|---|---:|---:|
| 非递归 Plain（只有 depth 0） | 5.594 | — |
| Tail | 56.537 | 496.97 |
| Direct，返回后做算术 | 59.312 | 813.66 |
| Mutual | 56.606 | 762.96 |
| Two | 68.503 | 1,091.1 |
| Four | 101.04 | 1,764.5 |
| Lazy，三个未使用的错误实参 | 62.919 | 908.55 |
| Composite，返回 record | 65.057 | 886.70 |

JNI 中位数与 kernel 时间分别保存；例如 Tail24 的 JNI 为 0.5884 ms，Direct24 为 0.9043 ms，Four24 为 1.8744 ms，Plain0 为 0.0947 ms。这些是单 lane standalone IR 微实验，不能外推 Nano 的递归时间占比或端到端收益。没有把未强制求值的错误实参优化成提前求值。

### 局部候选及架构审计

候选在 `candidate-compaction-abort`，完整源快照、`candidate.patch`、JAR/native SHA-256、构建命令及日志均保留。JAR 与 final10 相同，native 独立重建，1152.378 秒，退出 0。最初一次脚本误匹配到另一探测循环，编译失败，保存在 `candidate-compaction-abort-build-error`；修正后的构建才用于所有候选验证。

候选只修改 `GPUCheckedTla.cu` 的输出压缩：

- `gpuSegmentClaimShareSlot` 在长线性探测中每 256 槽读取已有原子错误状态；另一 lane 已证明该块失败后停止无用扫描。
- `gpuSegmentCopyMarkedKernel`、`gpuSegmentMapAcceptedRootsKernel` 在该块已有非零状态时直接返回。
- 原 host `genericFrontierRunGpuSegment` 与 edge compaction 仍只对 HEAP/SHARE overflow 缩小块重试；单状态仍无法放入、其他执行错误仍终止。

错误状态只从 OK 进入失败，kernel 沿原 stream 顺序启动，无新增 barrier。成功块仍使用相同值映射；失败块原本就不会发布。本改动没有修改 Next、参数延迟/词法绑定/primed依赖、VIEW/FP/digest、visited/稳定ID、共享CSR或层提交。Init、检查执行位置、SCC/tableau 均保持。它是已观测压缩瓶颈的候选，**没有宣称已优化递归调用本身**。

该候选会在普通压缩入口增加原子状态读取，所以不能靠源代码分支断言其他模型零开销。`cuobjdump --dump-resource-usage` 核对 81 个 kernel：Next 的 registers/stack/local 等资源报告未变化，CopyMarked registers 27→29，MapAcceptedRoots 19→21，二者 stack/local/shared 仍为 0。该报告不等于完整 SASS/动态 occupancy 相同，也不能证明没有运行时开销。通过下述完整性能验收后，四处修改已加入工作区；逐文件核对确认当前全部生产源码与构建并测试的候选快照完全一致，无需再以时间戳猜测对应关系。JAR/native 保留在独立目录，默认产物一直未覆盖。

### 本轮回归与未验证项

`candidate-regressions/results.json` 记录 37 项独立进程运行，均退出 0：8 个递归方法、16 个 VIEW 方法、5 个命名函数/统一路径方法、CSR pipeline JUnit 类、2 个 CPU/GPU 标签/SCC 小图 oracle、4 个递归 IR sanitizer。JUnit 类和 graph oracle 内部有多个断言，37 是运行次数，不是全部断言或测试方法数。

覆盖直接/相互/非尾递归、primed lazy、栈配置、单表达式及整批容量 fail-stop、不提交性质失败层、已访问目标仍做动作检查、VIEW 身份与对称处理，以及 synthetic stuttering。小图测试并不能替代 Large 的完整验收。

另在 `continuation-diagnostics-corrected` 对真正涉及改动的 Large 前 5 层执行 memcheck/initcheck/racecheck/synccheck，并用 CPU/GPU 标签与 SCC 执行真实活性反例 fixture。原 `continuation-diagnostics` 的四次 sanitizer 因命令漏掉 Java 可执行文件而返回 255，属于工具启动错误，日志保留，不算通过；更正命令后的结果单独记录。

更正后四项压缩 sanitizer 均退出 0、零错误，分别约 180.28/136.84/40.51/14.18 秒。CPU/GPU 标签与 SCC 两条真实活性反例均退出 13。`candidate-extra-regressions` 另有 18 次运行：六个多字标签/WF/SF/tableau 方法与六种 fixture 的 CPU/GPU 对照，实际状态与性质结论保持；不变量违反 CPU=12、GPU=255，活性违反两端=13，递归 VIEW 为 CPU=0、GPU=255 明确拒绝。预期非零没有算成功能通过，完整反例与错误文本保留。racecheck 主要覆盖 shared-memory hazards，工具零错误不是所有 global-memory 并发正确性的证明；原子读写和 stream 所有权仍需代码审计。

本轮没有重跑合并同 JVM 套件及无法编译的旧全库测试。历史基线与 final10 的合并套件均为 32 tests / 8 failures，独立方法中的 IsInjective 仍是已知支持失败；不能以本轮独立 JVM 结果称全库通过。

递归 VIEW、高阶递归实参、生成后继的递归动作仍显式拒绝，状态均为 **NOT_VALIDATED**，拒绝测试不算功能成功。Medium 已在观察运行中验证完整稳定 ID 双射及逐 source 的完整后继多重集合；独立 CPU CLI 完整边图、Large 完整 CPU/oracle、每层递归帧/thunk 高水位、融合内核中递归单独占比、大图递归活性组合均未完成验证。

### 本轮非递归模型性能

`candidate-representative-performance` 在诊断/oracle 结束后，同一 GPU 1、同 JVM/原配置/工作量，以两个版本各一次预热、AB/BA/AB 三对独立 JVM 运行，总 40 次；没有同时运行本次其他模型 JVM或编译。系统已有服务保留。`representative-workload-verification.json` 核对全部逐层 generated/accepted/distinct 或完整 phase 计数，版本间无工作量差异。表内为中位数（范围）；MAD 和所有原始运行在 `candidate-performance-summary.json` 与各目录中。

| 模型 | 基线墙钟 s | 候选墙钟 s | 基线探索 ms | 候选探索 ms | 验证范围 |
|---|---:|---:|---:|---:|---|
| Dijkstra | 8.04 (6.81—8.43) | 7.80 (6.98—7.89) | 2009.029 (2005.209—2043.585) | 2013.131 (1998.911—2020.269) | 固定12层，5106 generated/2181 distinct |
| KVStore | 12.35 (11.88—12.72) | 11.95 (9.71—12.07) | 6497.987 (6454.499—6731.677) | 7012.020 (6075.822—7587.895) | 固定8层，27882 generated/13462 distinct |
| CoffeeCan | 5.30 (5.24—5.55) | 5.35 (5.22—5.54) | 40.224 (36.377—40.468) | 42.934 (41.823—51.244) | 32个Init、4层，254 generated/144 distinct |
| Elevator | 16.26 (15.54—18.29) | 16.31 (15.73—16.90) | 7065.863 (6602.752—7780.878) | 6937.709 (6788.359—7881.041) | 原Medium完整，14296/4122/queue0/depth36，含最终活性 |
| MultiPaxos | 7.26 (6.72—8.74) | 7.01 (6.64—7.11) | 1026.883 (855.701—1914.013) | 840.969 (837.818—848.943) | 固定4层，51 generated/28 distinct |

首轮 KVStore 探索中位数 +7.91%、CoffeeCan +6.74% 触发进一步核查，没有删除首轮结果，也没有直接判为无回退。`coffee-compaction-profile` 的 ABBA 四次 profiler 运行显示：Next 合计保持在 7.522—7.542 ms；CopyMarked 原版合计 31.840—32.543 μs，候选 49.312—50.113 μs，即该4层额外约 **18 μs**。这是可测得的实际代价，约为40ms探索的0.05%，不能解释首轮约2.71ms整体差异。profile 运行不混入端到端样本。

对这两个有变慢信号的样本，追加 `candidate-sensitive-repeat`：各版本一次预热 + 六对 AB/BA 交错独立进程，共 28 次，全部工作量及退出状态保持。

| 模型 | 基线墙钟 s，中位数/范围/MAD | 候选墙钟 s，中位数/范围/MAD | 基线探索 ms，中位数/范围/MAD | 候选探索 ms，中位数/范围/MAD |
|---|---|---|---|---|
| KVStore | 12.625 / 11.29—13.93 / 0.590 | 12.530 / 11.53—13.36 / 0.320 | 6821.771 / 6318.385—8008.695 / 305.179 | 6390.650 / 5988.310—7297.373 / 295.018 |
| CoffeeCan | 5.680 / 4.92—6.92 / 0.505 | 5.300 / 4.49—6.22 / 0.155 | 49.718 / 39.608—282.963 / 6.175 | 42.778 / 33.241—51.859 / 3.403 |

补测没有复现首轮的整体下降，区间重叠，CoffeeCan 有明显长尾，不能把中位数下降外推为确定加速。结果支持“这些工作量未确认可复现整体回退”，不支持“所有模型零开销”。CopyMarked 的约18μs增量和两个压缩kernel增加2个寄存器仍如实保留。

采样显存：Dijkstra 两端各 12,012 MiB、KVStore 各 12,020 MiB、完整 Elevator 各 11,968 MiB；MultiPaxos 范围 11,920—11,980 MiB。CoffeeCan 太短，多次只采到初始化的280MiB，另一些捕获11,568—11,978MiB，不能把半数漏峰形成的约6GiB“中位数”当真实显存峰值或宣称显存节省。RSS 用每次 `time -v`，原始最大RSS、采样显存、温度和时钟均随日志保存。吞吐以固定 generated/探索秒计算，数据与工作量一起保存；上述有界样本均未作完整模型或最终活性结论。

### Medium 完整 CPU/GPU 交错实验及优化决定

最初 `medium-repeats` 的八次独立进程为 CPU/GPU 各一次预热及各三次正式样本，完整计数一致：CPU 29.89/27.13/28.23 s，中位数28.23、MAD1.10；GPU 409.96/403.90/401.96 s，中位数403.90、MAD1.94，GPU/CPU14.31倍。当时存在其他GPU上的本次诊断/oracle与共享host负载，不能当作最终隔离优化验收，也不与下一组绝对时间混合。

最终 `candidate-medium-performance` 等待其他本次模型/编译/诊断全部结束；同机 GPU1、同 JDK12、`-Xms128m -Xmx4g -XX:+UseParallelGC`、同原Medium cfg、workers1、seed1、FP80、原visited/output/arena等容量，以独立进程进行三方交错。顺序：CPU预热/候选预热/基线预热，CPU/B/C，CPU/C/B，CPU/B/C。CPU命令删除全部GPU执行属性，使用纯CPU Next/visited。每次完整结束，无模型边界或深度截断。

| 路径 | 三次正式墙钟 s | 中位数 s | 范围 s | MAD s | generated/墙钟秒中位数 |
|---|---|---:|---|---:|---:|
| CPU | 33.73、32.84、29.35 | 32.84 | 29.35—33.73 | 0.89 | 34,107.16 |
| final10 GPU 基线 | 425.22、427.18、432.52 | 427.18 | 425.22—432.52 | 1.96 | 2,622.03 |
| 压缩优化 GPU | 324.38、318.61、324.60 | 324.38 | 318.61—324.60 | 0.22 | 3,452.98 |

CPU预热40.19s、候选预热327.90s、基线预热417.10s单独保留、未纳入正式统计。全部12次（含预热）都退出0，generated **1,120,079**、distinct **530,587**、queue0、depth11，原TypeInvariant/SafetyInvariant与死锁检查均无错误。Nano原配置没有活性要求。`medium-final-outcomes.json` 汇总每次深度及结论；每次命令/原始日志/资源采样/退出码都在运行子目录。

优化端到端耗时减少 **24.06%**，约1.317倍吞吐；两组GPU正式墙钟范围不重叠。探索全层中位数422.800→316.153s，JNI/native累计中位数386.495→282.775s。各阶段逐层中位数/范围在 `medium-phase-summary.json`。主要层的完整时间如下，保留CPU边检查等原路径：

| 完整层 | 基线全层中位数 ms | 优化全层中位数 ms |
|---|---:|---:|
| 6 | 22,052.14 | 11,038.43 |
| 7 | 71,297.05 | 35,138.89 |
| 8 | 98,235.12 | 67,845.16 |
| 9 | 113,041.91 | 92,184.10 |
| 10 | 102,119.92 | 93,933.45 |
| 11 | 12,965.93 | 11,710.63 |

三次正式样本最大RSS：CPU1,890,967,552 bytes，基线GPU3,159,678,976，候选GPU3,205,148,672；GPU显存采样峰值两版均12,818MiB。Java heap的逐次精确峰值没有另做分配跟踪，不能把RSS当作heap峰值；独立观察run与Large的jstat数据分别报告。采样峰值不能作为严格瞬时峰值上界。

即使此次优化稳定有效，**候选GPU仍约为CPU耗时的9.88倍**。这一收益来自已确认的值堆输出压缩重试，递归调用本身的耗时比例仍未可靠分离。既有arena切片和8block并发上限、动态值解释/复制、字符串索引等仍是后续需隔离剖析的范围；本轮没有凭微实验就改动词法绑定、参数顺序、延迟值、帧回收或尾调用语义。

由于完整Medium逐边与身份oracle、相关语义/错误/活性回归、实际压缩路径四项sanitizer及端到端收益均已验证，四处修改已应用到工作区 `GPUCheckedTla.cu`。原final10快照和全部结果保留。当前全部生产源码与独立候选构建快照逐文件一致；候选JAR仍为 `435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a`，native为 `77e3ab9f0fefe18dbdc1cb142fc87d19c42479fceee8dcea1b3e7e34b81c3d64`。独立产物在 `candidate-compaction-abort`，默认dist和根目录native未替换、未提交Git。

### 本轮最终结论与证据入口

- **Medium正确性保持**：原配置完整检测、CPU同源完整后继多重集合、VIEW fingerprint及全部稳定ID双射均核对成功。另有同源逐层VIEW集合oracle；没有宣称独立CPU CLI图文件逐边差分。
- **Large仍未完整验收**：原预算实际容量退出255，扩展预算后在第8层处理中触及1800秒时限，最后完整层7，frontier1,402,548；没有最终安全性、死锁或完整oracle结论。最终压缩优化只在Large固定前5层及相关sanitizer中验证，没有据此再宣称完成Large。CPU Large也未完成。下一次完整运行前仍需visited余量、源frontier/host内存增长、值堆与递归arena的预算分析。
- **超时原因的证据层次**：原大块输出压缩失败重试是实测瓶颈；visited容量失败有实际错误及调用链证据；扩大资源后的候选数量增长、GPU活动时间及8block限制均有观测。Java GC和CPU边sidecar无法解释大部分耗时。递归、普通IR、canonical/VIEW、FP64/digest、visited在融合内核内尚未可靠拆分，不把总native时间称为递归占比。
- **性能收益**：本轮相同完整Medium工作量，端到端427.18→324.38s，减少24.06%；仍慢于CPU32.84s。五个代表模型及二者六对补测没有确认可复现整体回退；小型CopyMarked合计约18μs增加、寄存器+2的成本明确保留，不承诺所有模型零开销。
- **架构与协议**：CPU解析/Init、既有检查分配，GPU Next/VIEW/fingerprint/digest/visited/stable ID、共享canonical-ID CSR及SCC/tableau、层提交和fail-stop保持。没有CPU去重决定GPUvisited、Next CPU回退、另一个图或执行引擎。
- **尚未验证**：Large完整结果/独立oracle；递归自身独立时间占比；活动帧/thunk高水位和容量余量；完整动态occupancy/spill stall；递归VIEW、高阶递归实参和递归动作生成；大图递归活性组合；合并JVM/旧全库测试问题。明确拒绝仍是NOT_VALIDATED，未算成功能通过。

新证据索引：`/data/tmp/nano-recursion-20261115/delivery-index.json`。全部保存命令及退出码，环境和源码/产物/model/cfg摘要、原始日志在该目录下，`evidence-sha256.json` 固定最终证据清单，`final-protection-check.json` 核对默认产物和原模型保护，`candidate-compaction-abort/candidate.patch` 是相对本轮基线的四处生产源码增量。此前报告的既有失败和所有无效启动/中间失败均保留，没有以独立JVM通过声称全库通过。
