# MultiPaxos_MCno：18 层日志与有界设备剖析

日期：2026-11-10。证据目录 `E=/data/tmp/tlc-mcno-performance-20261110`。

## 结论与范围

**主要耗时已经定位到 fused Next / GPU invariant / canonical fingerprint / visited
kernel，而不是 CPU 接收检查或 PCIe 数据搬运。** 这是本轮同配置有界前缀的设备
活动证据；原 18 层日志没有 kernel 分项，不能给第 14–18 层填上未经测量的占比。

kernel 内部的 Next/IR、无序结构排序/比较、FP64/digest、visited 各自动态时间
仍未分别闭合。当前证据支持优先减少每候选的重复结构遍历和大函数资源压力，
不支持增加 visited/工作 heap 来获得提速。仅提高 batch/input 上限还存在实际
逻辑分段未变的问题。

本轮没有修改生产 runtime，没有更改性质、身份规则或提交顺序，没有启动完整
探索。新增的是两个分析脚本和隔离目录中的有界 Java 测量驱动；未重新进行
完整正确性或 Sanitizer 验收。

## 1. 核对实际配置与产物

原始证据：`/data/multipaxos-gpu-highmem.v0EtZo/run.log`，18 层，无完成页尾或
退出码记录；通过第 18 层未见异常，不代表完整检查完成。原始 CSV/报告保留不改。
CPU 完整日志见原报告引用的 attachment，其中有完成结论：608,476,261 generated、
222,468,367 distinct、深度 37、6h07min。CPU 运行参数不同，不能计算正式加速比。

原配置 `MultiPaxos_MCno.cfg`：**没有 SYMMETRY**，两项不变量 TypeOK、
Linearizability，CHECK_DEADLOCK TRUE，无时序性质。GPU 原始日志和新测量均确认：
`permutations=1, compiledInvariants=[1], hostInvariants=[0], rawEdges=0, csrEdges=0`
（后两项为原长跑统计）。因此置换枚举和活性 CSR/SCC 都不是这次运行的主要成本。
没有对称置换仍然需要集合/函数的语义排序、FP64 与 digest。

原报告给出的资源配置为 stack 98,304 B、visited 134,217,728 槽、工作 heap
134,217,728 words、batch/input/output 各 32,768 状态、accepted/edge 1,048,576、
输出 heap 每个 33,554,432 words、share 1,048,576、Java 8/96 GiB、GC disabled。
不是历史 64 KiB / 2^26 配置。原日志未记录 `cudaDeviceGetLimit` 返回值；本轮也
没有把 requested stack 称为重新测得的 effective stack。

| 本轮冻结对象 | SHA256 |
|---|---|
| HEAD | `e45f948822a1b2523b769775a7bbeda6159b2722` |
| 当前生产 JAR | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| 当前根目录 semantic .so | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| 冻结时 CUDA 源码副本 | `eff43d114f6bbc4f2ea4b6e13b6f8baab960155800b9eb12e8ca479be68a9bba` |
| MCno.cfg | `5795ae1c7e3902c23fc7318d879fb206eb6d6c47f7834463298c2868485293fc` |

重要区别：源码副本包含 shared fingerprint pair，根目录 `.so` 并非此前隔离验收的
共享遍历库 `93a7b2bbefc2b7df2ecf22d48d4312ab5b9ee1fe57bd1b916a4b30161c9f9f13`。
根目录库的 PTX 中仍可看到同一值分别调用 `semanticValueFingerprint(..., false)`
和 `(..., true)`，没有 `semanticValueFingerprintPair` 实现；证据在
`E/native-ptx/run.log` 96882–96960 附近。

**当前源码不能冒充长跑 native 的可复现构建源码。** 原长跑未保存启动时哈希，
其确切二进制归属 UNKNOWN；本轮明确冻结并加载上述 JAR/.so。源码副本仅用于
审查，不用于重建或声称重建了原库。工作树 CUDA 在调查期间存在并行更新：
初次巡检为 `2fc30d0f5daf641f36e2ebec38ee0077e2f3bc75b845969c6b81a4d0695926e9`，
实际冻结副本为表中 `eff43...`。实验没有编译或加载期间的新源码；未覆盖这些
既有或并行修改。最终源码状态与测量输入分别记录。

设备：物理 GPU 1，Tesla P100-PCIE-16GB，UUID
`GPU-6f261a03-be26-9ada-9586-97a95176ce4d`，驱动 550.54.15，CUDA/nvprof 12.4。
GPU 0 上其他任务未触碰。Pascal 上实际 nvprof 成功，不使用不支持的 Nsight Compute。

## 2. 原 18 层：确定事实与优化上限

| 成本 | 累计秒 | 占累计层 wall | 解释 |
|---|---:|---:|---|
| native inclusive | 9,685.369 | 94.66% | 计算、编排、打包、传输及等待；原日志不能继续拆分 |
| accepted CPU 检查 | 546.608 | 5.34% | 包含状态解码及 host checker；不是纯 TypeOK 时间 |
| CSR | 未启用 | 不适用 | 本配置没有时序性质/host action properties |
| 层 wall 合计 | 10,232.001 | 100% | 排除初始化和部分层间工作 |

即使完全消除 accepted CPU 路径，最多减少约 9m07s，速度上限约 1.056 倍。
若 native 整体加快两倍、其余不变，累计层时间约为 5,389 秒，约 1.90 倍；
这是 Amdahl 情景计算，不是已测收益，也不能外推完整模型。

| 层 | 候选/源 | native 微秒/候选 | H2D 字节/源 | D2H 字节/accepted | 非新增候选比例 | JNI 批次 | 推得逻辑输入段 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 5.623 | 133.96 | 859.84 | 953.78 | 57.11% | 1 | 1 |
| 13 | 5.902 | 189.68 | 953.78 | 980.93 | 58.85% | 1 | 3 |
| 14 | 6.108 | 200.87 | 980.93 | 985.90 | 61.12% | 3 | 7 |
| 15 | 6.169 | 209.80 | 985.90 | 980.69 | 63.89% | 8 | 16 |
| 16 | 6.112 | 223.48 | 980.69 | 999.41 | 66.74% | 18 | 34 |
| 17 | 5.965 | 248.82 | 999.41 | 1,011.95 | 69.29% | 36 | 74 |
| 18 | 5.738 | 272.08 | 1,011.95 | 1,018.91 | 71.28% | 71 | 139 |

逻辑输入段从每层 H2D 调用增量/2 推得：native 每描述段分别上传 heap 和 roots；
初态的空动态 heap 特判。这不是 Java `segments` 字段。第 13 层的三个段由本轮
GPU trace 直接确认。第 18 层平均逻辑段约 23,265 源，约为 32,768 上限的 71.0%。
原日志不足以恢复每段分布和每线程长尾；不得把平均值当作完整分布。

第 12→18 层：输入字节/源仅增加约 17.69%，输出字节/accepted 增加约 6.83%，
候选/源增加约 2.05%，但 native 时间/候选增加约 103.10%。因此候选总量增长
解释层时间上涨，不能独自解释单位吞吐下降。结构排序的非线性复杂度、源线程
长尾、分段碎片和缓存行为需要继续分离测量。

## 3. 本轮设备归因：同库、有界 1–13 层

复用已有 `GpuModelWorkloadProbe`，仅在隔离副本中固定 FP polynomial 7、允许 GPU
最多 13 层并加入此 MCno 前缀的计数门槛。CPU 分支仍保持原 12 层限制。13 层仅
67,614 输入源、399,066 候选、164,196 accepted；门槛为输入 131,072、每层候选
500,000、accepted 200,000、累计身份 300,000。后置计数门槛不是内存分配硬上界；
实际内存限制仍由原 native 固定池负责。

本轮复用原 JAR，不叠加 runtime class overlay，只编译测量 helper；不是完整
Java 源码构建。模型不变，原 GPU/CPU 不变量分工与 deadlock 保持启用。helper
使用默认随机 seed（0），未复现原 TLC 的 seed -5734004583031568852；因此此处是
可复现的有界路径归因，不是原长跑相同初态字节序/完整候选的差分验收。

| 范围 | fused s | native s | accepted check s | layer wall s | fused/native | fused/layer |
|---|---:|---:|---:|---:|---:|---:|
| 第 12 层 | 20.929111 | 21.117670 | 2.247909 | 23.365682 | 99.11% | 89.57% |
| 第 13 层 | 72.150660 | 72.473359 | 5.104140 | 77.577661 | 99.55% | 93.00% |
| 前 13 层累计 | 119.488549 | 120.097876 | 约 9.326 | 129.427056 | 99.49% | 92.32% |

独立进程总时间 132.514837s，退出 0，正常 native 清理。计数与原记录同深度一致，
只作为工作量一致性检查，不替代候选、状态、stable ID 精确差分。

全进程 GPU activity：fused 15 次、119.488549s；其他 kernel 256 次、0.085444s；
H2D 104 次、0.008214s；D2H 114 次、0.020725s；D2D 29 次、0.000506s；
memset 440 次、0.005724s。后五项包括初始化/统计，不能与 host wall 当作互斥
阶段相加。没有 dropped-activity 警告；这不等于调度或观测完整性的数学证明。

generation 后读取少量控制字并 `cudaStreamSynchronize(gGpuComputeStream)`，会等待
此前整个 fused kernel 完成。这个同步点是计算的等待位置，不是“传几个整数
耗费了几十秒”。原日志窄范围 D2H wait 计数没有涵盖全部这种等待。

第 13 层三个 fused launch：

| 输入源数 | grid × block | kernel 秒 |
|---:|---:|---:|
| 32,768 | 256 × 128 | 30.133666 |
| 32,768 | 256 × 128 | 31.902693 |
| 2,078 | 17 × 128 | 10.114301 |

尾段只占 3.07% 的源，却占 14.02% 的 fused 时间，是检查任务组织的具体线索。
源状态不同，不能把这项差异全部解释为并行度不足或估算成可直接消除的 10 秒。

nvprof 中 fused 使用 255 registers/thread，block 128；`cuobjdump` 中原库为
sm_52 cubin/PTX，栈报告 UNKNOWN。在 P100 上实际执行活动也报告 255 registers。
按照 65,536 registers/SM，该 block 尺寸有很低的寄存器约束驻留上限（约两个
block、8 个 warp、12.5% 理论 warp occupancy）；这是静态线索，不是动态占用率，
更不是 local-memory/spill 已占多少时间的证据。

## 4. 为什么结构遍历值得优先优化

生产调用链：`stepGpuSegmented` → JNI `genericFrontierRunGpuSegment` →
每逻辑描述段 `gpuSegmentProcessInput` → 每源线程 `genericResidentStepKernel` →
`gpuTlaNextNestedCandidate`/IR → GPU invariant → `checkedStateFingerprint` →
`semanticCanonicalFingerprint` → visited → accepted compaction → D2H →
CPU accepted checks → native commit → Java 发布。

GPU 每源线程串行枚举多个动作和后继。重复候选在 visited 之前仍需完成 GPU
性质与 fingerprint；不能根据后来的重复结果跳过这些检查。

旧 fingerprint 的结构排序没有依赖物理存储已排好序：

- `semanticSetCardinality` 两两比较，最坏 O(n²) 次比较；枚举有序 set 元素还反复扫描。
- `semanticFunctionPair(ordinal)` 对每个 rank 再扫描整个显式 domain；若完整遍历所有
  ordinal，最坏扫描次数 O(n³)，每次比较还可能递归进入复杂值。
- 根目录库对 FP64 与 digest 分别遍历，再次支付上述排序/结构比较；没有对称性
  也不会自动免除它们。不能根据复杂度公式直接计算原长跑的动态占比。

CPU TLC 在 `SetEnumValue.fingerPrint`、`FcnRcdValue.fingerPrint` 中调用
`normalize()`，通过 `isNorm` 保存已经排序/去重的结果，随后顺序遍历；GPU 上述
const value 读取路径每次重新选择语义顺序。这是实际代码机制差别，能解释为何
“GPU 并行处理同样候选”不必然快；尚不能仅凭它分摊所有 CPU/GPU 时间差。

工作树已有 shared pair helper，是最具体的现成候选，但还需核对部署和本配置
验收。此前 **带对称性的原配置 12 层、不同池参数、共同正确性修复后的 A/B**
在 `Unified_GPU_Shared_Fingerprint_Repair_Validation.md` 中测得 41.164→25.082s；
不是这次 MCno 18 层的收益，不能用 39% 直接乘 2h50m。后续 noinline/64 KiB
的结果也不能叠加到本次 96 KiB 产物。

## 5. batch/input=65536 的受控检查

预定 AB/BA/AB、各独立进程、每次最多 13 层、300s 挂起检测，任何失败停止且不
提高限制重试。A 是 32768/32768，B 仅把 batch 和 input 上限调成 65536；输出
仍为 32768，其余配置同一份冻结 JAR/.so。无 trace、Sanitizer、JFR 或细分采样，
保留现有逐层 wall 计时。

**关键：这个 B 不能保证实际大批次。** `gGpuOutputMaxStates` 限制每个输出描述段；
`gpuSegmentFlushPending` 只是把段放进较大 JNI 容器，没有合并段内部 heap/roots。
下一层仍逐描述段调用 `gpuSegmentProcessInput`；batch 只在该段内部切 kernel。
因此只改这两个上限并未扩大已由 output=32768 产生的段。不能把计时变化解释为
成功增加 GPU 并行度。需要对照实际 grid，随后决定是否做真正段合并或
调整输出容量；两者都须重新验证 heap、输出容量、stable ID 和失败路径。

全部普通样本如下；每个退出码均为 0、13 层计数一致且有 native cleanup 标记。
两组都使用旧生产库，不是 shared fingerprint 优化的对比。

| 配对 / 顺序 | A 进程总秒 | B 进程总秒 | B−A 秒 | 相对变化 |
|---|---:|---:|---:|---:|
| 0 / AB | 140.734237 | 136.545412 | -4.188825 | -2.976% |
| 1 / BA | 138.091103 | 132.829269 | -5.261834 | -3.810% |
| 2 / AB | 138.143160 | 133.228783 | -4.914376 | -3.557% |
| 中位数 | 138.143160 | 133.228783 | | -3.557%（中位数比） |
| 范围 | 138.091103–140.734237 | 132.829269–136.545412 | | |

| 累计层分项中位数 | A 秒 | B 秒 |
|---|---:|---:|
| 层 wall 合计 | 135.715828 | 130.980165 |
| native inclusive | 122.435226 | 120.994694 |
| accepted checks | 14.757763 | 9.641653 |

分项中位数不是同一个样本，不能相加当成中位数分解。三对总时间都下降，是需要
保留的正向观察；native 变化只有约 1.18%，CPU 检查分项变化更大，尚未归因
Java JIT/GC、顺序/布局或其他环境影响。不能将 3.557% 全部记成 kernel 提速。
该参数实验不是“已改善主要瓶颈”的证据；不因三组较快就直接推广大段配置。
全部逐层样本、完成状态及配对差值保存在 `E/bench-summary.json`。

第二次独立 nvprof 运行（B）也退出 0、完成清理：所有 15 次 fused 的 grid、
block、register 数都与 A 相同，第 13 层仍为 256/256/17 blocks。这直接验证了
有效批次没有变大。B fused 累计 120.984692s，A 为 119.488549s，单次对照 B 反而
高约 1.25%；只作机制核查，不宣称 kernel 性能退化。B 进程 135.518912s；
两次 profiler 运行不混入普通样本。完整活动和对照保存在
`E/profile-00-65536/run.log`、`E/profile-batch-comparison.json`。

## 6. 优化优先级与不确定性

1. **先解决产物落差，隔离验证共享结构遍历。** 对 MCno 同候选重放两个 accumulator，
   重新进行 CPU 数值 FP64、完整候选/accepted/ID 差分及性质、fail-stop、Sanitizer。
   测量目标是降低 fused 和端到端时间；不能只部署工作树 `.cu` 或以计数一致验收。
2. **在确认的热函数上减轻寄存器/栈和重复排序成本。** 下一最小机制可以是同一
   candidate 内只求一次语义结构顺序，或一个可隔离调用边界；保持深度上限、
   FP64/digest、检查顺序。需要分层采样比较次数/深度、Next 与 fingerprint 周期
   和实际 spill/occupancy；目前无法在两者之间分配 119.49s。
3. **真实批次/尾段组织。** 必须先确认有效 logical segment/grid 变化，不能只看
   配置值。更大输出或合并段会增加同次生成的 heap 共存，525 MiB 历史峰值不是
   “翻倍批次一定安全”的证明。本轮未将该变化作为可推广优化。
4. **CPU accepted checker 后置。** 保留全部性质；即便消除整个路径也不能解释
   当前 GPU 与 CPU 的大差距。PCIe、CSR、visited 扩容不是当前优先方向。

尚未闭合：14–18 层设备分项；源线程/动作的耗时分布；结构比较/排序的动态
计数；Next 与 fingerprint 的动态分摊；原长跑加载库哈希及 effective stack；
MCno 12/13 层新优化产物的精确差分和 Sanitizer。因此不声称已找到 kernel 内
唯一根因、不声称已实现本配置提速，完整 MultiPaxos GPU 运行仍为 NO-GO。
当前 2^27 固定槽数还小于历史 CPU 完整运行的 distinct 数；两种身份规则不同，
也不能用部分计数接近证明固定容量能完成原模型。性能优化不解除这个容量限制。

## 复现与验收状态

```sh
python tools/profile_multipaxos_mcno.py --out "$E" --stage prepare
python tools/profile_multipaxos_mcno.py --out "$E" --stage profile
python tools/profile_multipaxos_mcno.py --out "$E" --stage bench
python tools/profile_multipaxos_mcno.py --out "$E" --stage profile --profile-batch 65536
python tools/summarize_multipaxos_mcno.py --out "$E"
```

prepare 使用 `E/GpuModelWorkloadProbe.java` 的隔离副本。所有实际 argv、环境、
退出码在各运行目录的 `command.json`/`result.json`；`manifest.json` 记录冻结对象，
`class-hashes.json` 记录实际编译的 helper。`profile-summary.json` 有逐层设备
时间，`original-derived.csv`/JSON 有原始 18 层派生数据。prepare、两次 profile 和
六次 bench 都正常退出 0；层序、工作量、launch 形状的分析断言通过。这里的
PASS 只表示有限测量完成。新优化正确性和 Sanitizer 为 NOT_VALIDATED，不借用
历史库结论。原 18 层的最终进程退出码 UNKNOWN。

这些是实际执行的命令记录；再次运行应使用新证据目录，并先复制本轮冻结的
helper/source 输入、核对 JAR/native 哈希，不覆盖 E 中的既有样本。
