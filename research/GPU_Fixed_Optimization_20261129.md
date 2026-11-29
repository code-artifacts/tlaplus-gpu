# 通用 GPU TLC 固定优化实施与实测

四步均已实现。完整检测的墙钟中位数，Slush Medium 从 **93.17 秒降到 70.18 秒**，Nano Medium 从 **51.75 秒降到 41.58 秒**。相对原始 GPU 分别缩短 **24.7%** 和 **19.7%**。同机 24-worker CPU 的墙钟为 27.93 秒和 3.52 秒，在这两项检测中仍然更快。 [正式结果](/tmp/tlc-fixed-opt.dVvpHsXu/formal-results.json)

## 完整检测结果

每个模型进行三轮独立 JVM 检测，GPU 版本按正序、反序、正序运行。同机 CPU 每种模型运行三次。墙钟包括启动、解析、性质检查和退出。融合时间是 CUDA events 的区间合计。吞吐以生成候选量除以完整墙钟，初始状态单独计。显存列是每次运行按进程采样得到的峰值中位数，采样间隔约 350 ms。

| 模型 | CPU workers | CPU 墙钟 | 原始 GPU 墙钟 | 第 3 步 GPU 墙钟 | CPU 墙钟 ÷ 第 3 步 GPU 墙钟 | GPU 峰值显存，原始 → 第 3 步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slush Medium | 24 | 27.93 s | 93.17 s | 70.18 s | 0.398× | 24,268 → 24,252 MiB |
| Nano Medium | 24 | 3.52 s | 51.75 s | 41.58 s | 0.085× | 15,806 → 15,796 MiB |

候选结果一致。Slush 完成至 BFS 第 90 层，共 65,138,523 个生成状态和 9,886,336 个不同状态。Nano 完成至第 11 层，共 1,120,079 个生成状态和 530,587 个不同状态。所有正式运行都报告无错误。生成状态总数含一个初始状态。30 次 GPU 运行在每一层的 `generated`、`distinct`、`frontier` 均相同。MultiPaxos 的固定深度前缀用于正确性对照，未计入相对 CPU 的加速比。 [36 次原始运行记录](/tmp/tlc-fixed-opt.dVvpHsXu/campaign-parallel.log)

| 模型 | 阶段 | 墙钟中位数（最小～最大） | 融合内核时间 | 候选/秒 | 程序显存峰值 | 相对上一步的配对墙钟节省 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Slush Medium | 原始 | 93.17 s（91.86～93.27） | 82.40 s | 699,163 | 24,268 MiB | — |
| Slush Medium | 1 | 70.53 s（69.93～71.68） | 60.42 s | 923,596 | 24,252 MiB | +23.22%（+23.14%～+24.94%） |
| Slush Medium | 2A | 72.48 s（71.73～72.53） | 62.54 s | 898,693 | 24,252 MiB | -2.77%（-3.72%～-0.07%） |
| Slush Medium | 2B | 71.28 s（70.68～71.63） | 61.19 s | 913,844 | 24,252 MiB | +1.73%（+0.13%～+2.49%） |
| Slush Medium | 3 | 70.18 s（69.93～70.88） | 60.28 s | 928,198 | 24,252 MiB | +1.05%（+0.71%～+1.90%） |
| Nano Medium | 原始 | 51.75 s（51.05～52.25） | 27.51 s | 21,644 | 15,806 MiB | — |
| Nano Medium | 1 | 46.24 s（46.19～47.64） | 22.86 s | 24,223 | 15,796 MiB | +9.52%（+8.82%～+10.65%） |
| Nano Medium | 2A | 45.19 s（45.09～46.34） | 21.49 s | 24,787 | 15,796 MiB | +2.38%（+2.28%～+2.73%） |
| Nano Medium | 2B | 42.08 s（41.08～42.98） | 18.09 s | 26,616 | 15,796 MiB | +6.66%（+4.88%～+11.35%） |
| Nano Medium | 3 | 41.58 s（41.38～41.68） | 17.91 s | 26,937 | 15,796 MiB | +0.95%（-0.73%～+3.27%） |

配对节省为同一轮的 `1 − 新版本墙钟 / 上一步墙钟`，再取三轮中位数。第 1 步在两模型都贡献最大。该步还加入了 `__noinline__`，所以配对增益含生成代码变化。单次禁止内联但沿用原扫描的对照，Slush 为 78.79 秒，Nano 为 49.09 秒，可用来解释来源，不能独立估计两种改动各自的稳定贡献。第 2A 步在 Slush 三轮分别增加 0.07%～3.72% 耗时，Nano 三轮都加快。第 1 步仍是 Slush 的独立低开销对照，2A 继续用于有调用的通用优化，并作为 2B 的前置版本。第 3 步在 Nano 计数版本零命中，正式配对一轮变慢，不能将时间波动归因于复用。Slush 的普通 IR 操作表也未发现普通枚举操作。两模型第 3 步相对原始基线均明显更快。 [仅禁止内联的对照](/tmp/tlc-fixed-opt.dVvpHsXu/noinline-control.log) · [Nano 复用计数](/tmp/tlc-fixed-opt.dVvpHsXu/diagnostic-run.log) · [Slush 编译清单](/tmp/tlc-fixed-opt.dVvpHsXu/metadata-slush-ops.log)

## 编译资源与下一步

| 阶段 | Slush 内核栈帧 | Slush spill store / load | Nano 内核栈帧 | Nano spill store / load |
| --- | ---: | ---: | ---: | ---: |
| 原始 | 62,064 B | 496 / 404 B | 62,704 B | 524 / 424 B |
| 1 | 60,112 B | 336 / 404 B | 62,528 B | 836 / 972 B |
| 2A | 60,112 B | 336 / 404 B | 62,608 B | 1248 / 1272 B |
| 2B | 60,112 B | 336 / 404 B | 62,608 B | 1284 / 1280 B |
| 3 | 60,144 B | 360 / 420 B | 62,608 B | 1248 / 1288 B |

PTXAS 为两个受测内核的所有版本均报告 255 个寄存器。资源报告的 spill 用于比较静态生成代码，实际执行的内存流量需要另测。下一步优先拆解 `GpuTlaCheckedFrontier.stepGpuSegmented` 中 JNI 调用之外的层内成本和融合内核的线程局部内存开销。Nano 第 3 步的融合时间约 17.91 秒，层内但在 JNI 原生窗口之外的时间中位数约 17.12 秒。此区间需要对 Java 路径、GC 和层提交分别计时。Slush 第 3 步有约 60.28 秒仍在融合阶段，下一处 GPU 代码是 `genericResidentStepKernel` 的线程局部资源和指纹递归遍历。 [分段层调度](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:575) · [融合内核](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:6657) · [墙钟分项](/tmp/tlc-fixed-opt.dVvpHsXu/wall-components.json)


## 实现与版本

从 `clean-master` 的工作区快照开始，HEAD 为 `db20d2720bd9376c3024454b01f7d8b3749b713d`。Java/CUDA 实现基于实际工作区，包含本轮开始前既有但未提交的代码。各阶段保留源码、增量补丁、独立 JAR 和库。生产目录里原有的 JAR 和三份 GPU 库未被替换。

- **第 1 步**在 `semanticCompare` 中以两个游标顺序取得键和值。仍然先比较全部键，再重新开始比较值。保留记录转换检查、递归限制、比较方向和置换。为避免编译器多次内联递归比较器，加入 `__noinline__`。深度不变的独立 CUDA 差分保留同状态、同指纹。 [比较器](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1967) · [增量补丁](/tmp/tlc-fixed-opt.dVvpHsXu/step1/increment.patch)
- **第 2A 步**对每条表达式及其内嵌子程序预先分类。表达式长度的低 32 位沿用现有格式，高位携带分类，直接进入已有普通解释器或调用版解释器；缺少元数据的调用者仍能以原格式运行。表达式 VIEW 由独立的原生加载器校验可用操作码，因此直接走普通解释器。 [Java 程序初始化](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:1101) · [设备表达式分派](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:3648) · [增量补丁](/tmp/tlc-fixed-opt.dVvpHsXu/step2a/increment.patch)
- **第 2B 步**保守扫描整条表达式及附带函数体和延迟实参，计算最高可能使用的局部槽位。进入调用、求值延迟实参和返回时只复制所需前缀，原合法槽位范围继续由 `localCount` 检查。未知操作降级为全量复制。 [静态槽位分析](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIR.java:108) · [复制调用帧](/home/ubuntu/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTlaEvalBody.cuh:13) · [增量补丁](/tmp/tlc-fixed-opt.dVvpHsXu/step2b/increment.patch)
- **第 3 步**在普通分支中设置最多两个结果槽位。仅允许由静态白名单证明只读源状态和常量、结果可复用的赋值或过滤进入，并且只在原操作第一次执行后填写槽位。已求值标记独立于返回值，能区分 false、零偏移及未求值。 [普通分支循环](/tmp/tlc-fixed-opt.dVvpHsXu/step3/GPUCheckedTla.cu:6809) · [增量补丁](/tmp/tlc-fixed-opt.dVvpHsXu/step3/increment.patch) · [回归模型](/home/ubuntu/tlaplus-gpu/gpu_generic_tests/GGpuChoiceReuse.tla)

五个性能版本都沿用 `cursor`、`presort`、指纹身份和 visited 插入规则。模型名仅用于实验脚本选负载，无运行时调优。初始 Git 状态及前置二进制哈希单独保存。 [初始 Git 状态](/tmp/tlc-fixed-opt.dVvpHsXu/git-status.txt) · [原有二进制哈希](/tmp/tlc-fixed-opt.dVvpHsXu/preexisting-artifacts.sha256) · [五阶段哈希](/tmp/tlc-fixed-opt.dVvpHsXu/formal-sha256.txt)

## 硬件与复现

本机 NVIDIA L20，49140 MiB，驱动 580.126.20。CUDA 12.8.93，`sm_89`，OpenJDK 17，Java 编译目标 11，AMD EPYC 9K84，24 个物理核和 48 个逻辑核。CPU TLC 取 24 workers，GPU TLC 取 1 个 Java worker。性能使用原有配置完整结束。Slush Medium 使用 `normalized64 + cursor`，Nano Medium 使用 `fp64-digest + cursor` 和原 VIEW。运行之间固定各自的工作堆、哈希表、Batch、Segment、输出容量、种子、FP64 多项式和性质配置。 [设备](/tmp/tlc-fixed-opt.dVvpHsXu/gpu.txt) · [Slush 命令](/tmp/tlc-fixed-opt.dVvpHsXu/runs/slush-baseline-0/command.json)

```bash
build_copy=$(mktemp -d /tmp/tlc-fixed-rebuild.XXXXXXXX)
cp /tmp/tlc-fixed-opt.dVvpHsXu/parallel/step3/{build.command,GPUCheckedTla.cu,GPUCheckedTlaEvalBody.cuh,GPUCheckedFingerprintPresort.cuh} "$build_copy/"
(cd "$build_copy" && bash build.command)

cd /tmp/tlc-fixed-opt.dVvpHsXu
TLC_FIXED_BUILD_SET=parallel python3 benchmark.py nano step3 nano-replicate
python3 matrix.py
```

基线 JAR 用在独立源码复制中执行的 `ant -f customBuild.xml -Dnoclean=true compile dist` 构建。2A、2B、3 的 Java 增量采用 `javac --release 11 -cp <基线 JAR>` 编译后叠加到基线 JAR 的副本。五组 CUDA 正式构建都使用 `nvcc -O3 -arch=sm_89 -std=c++17 --split-compile 8 -Xptxas=-v,--split-compile=8` 和相同 JNI include 参数。正式基线使用本轮从初始源码重编的产物。每次运行以 `/proc/<pid>/maps` 核对实际加载的库，并保存其 SHA-256。串行 PTXAS 基线超过 46 分钟后由同 `-O3` 的并行汇编路线接替，成功基线耗时 13 分 25 秒。 [原始构建命令](/tmp/tlc-fixed-opt.dVvpHsXu/baseline-parallel/build.command) · [基线 Java 构建](/tmp/tlc-fixed-opt.dVvpHsXu/baseline/java-build.log) · [正式驱动](/tmp/tlc-fixed-opt.dVvpHsXu/benchmark.py)

## 正确性

- CUDA 组件对比通过 30,278 个有序组合及 696 个指纹结果，主机通过 30,978 个有序组合及 704 个指纹结果。覆盖两种遍历、混合类型、嵌套记录和函数、重复域键、空值、物理顺序变化、置换和错误结果。主机额外覆盖超过设备固定栈预算的深嵌套用例。 [CUDA 计数日志](/tmp/tlc-fixed-opt.dVvpHsXu/fixture/device-count.log) · [主机差分](/tmp/tlc-fixed-opt.dVvpHsXu/fixture/host.log)
- 同一 118 个真实 MultiPaxos MCno 前缀状态，原始和第 3 步版本在两种遍历模式下均逐值匹配。FP64 + digest 路径的 FP64 与 CPU TLC 核对一致。FP64 + digest 和 normalized64 的两种遍历组合还逐层比对了 MCno 深度 0～6 的 619 个接受状态。 [身份探针](/tmp/tlc-fixed-opt.dVvpHsXu/identity-run.log) · [逐层状态对照](/tmp/tlc-fixed-opt.dVvpHsXu/campaign-parallel.log)
- 五个版本均用 CPU oracle 比较了选择复用用例和递归用例的完整状态集合。递归活性用例的四个顶点、七条规范化边及最终活性结果一致。第 3 步通过 41 个独立 JVM 的 JUnit 测试，其中包含递归、延迟参数、VIEW、对称性和性质失败测试。合并在同一个 JVM 时有 10 个用例受静态状态相互干扰，同样的 10 个失败在原始构建复现。显式死锁用例在 CPU、原始 GPU 和第 3 步 GPU 均报死锁，CPU 为退出码 11，两端 GPU 均报告既有原生死锁消息并以 255 退出。 [死锁对照](/tmp/tlc-fixed-opt.dVvpHsXu/deadlock.log) [独立测试结果](/tmp/tlc-fixed-opt.dVvpHsXu/junit-isolated-step3.log) · [原始构建合并测试结果](/tmp/tlc-fixed-opt.dVvpHsXu/gpu-junit-baseline.log)

## 操作数证据

下列诊断构建单独计数。正式墙钟排除了这些计数器。CUDA C++ 局部夹具的事件计时使用另一份没有计数器的构建。

| 步骤 | 作用 | 对照 |
| --- | --- | --- |
| 1 | 减少比较器槽位重扫 | 16 项等值记录和显式函数分别从 8704 降到 1024 次槽位访问。独立 L20 事件窗口为 20 次启动，每次 128 线程，记录 54.462 → 7.496 ms，函数 128.474 → 16.415 ms，均为五组中位数 |
| 2A | 避免普通表达式使用调用帧 | 完整 Nano 中 154,578,403 次表达式执行从调用解释器转到普通解释器。调用帧复制从 674,748,358 降到 365,591,552 次，复制槽位从 43,183,894,912 降到 23,397,859,328 |
| 2B | 缩小真实调用的复制范围 | 完整 Nano 中复制次数保持 365,591,552，复制槽位从 23,397,859,328 降到 3,722,344,032。每次平均 64.00 → 10.18 个槽位 |
| 3 | 复用与枚举选择无关的赋值 | 小模型的受控赋值求值 36 → 9 次，命中 27 次，完整表达式调用 204 → 177。四层的后继生成计数相同，峰值工作堆 281 → 254 个字。Nano 实测 0 次命中 |

[夹具 CUDA 事件](/tmp/tlc-fixed-opt.dVvpHsXu/fixture/device-time.log) · [计数记录 1 / 2B](/tmp/tlc-fixed-opt.dVvpHsXu/diagnostic-extra.log) · [计数记录 2A / 3](/tmp/tlc-fixed-opt.dVvpHsXu/diagnostic-run.log)
