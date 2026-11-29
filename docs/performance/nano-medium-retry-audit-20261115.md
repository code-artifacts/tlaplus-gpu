# Nano Medium：重试与递归并发审计（2026-11-15）

本轮尚未确定优化后 Medium 的首要耗时来源，也没有接受新的性能候选。当前执行环境不暴露 NVIDIA 设备，宿主查询的自动审批服务又发生故障，因而不能执行新的 GPU 计时、16/32/64-block 实验、sanitizer 或三对完整性能验收。以下明确区分复用的完整执行证据、此次新增的离线分析与尚未测量的部分。

证据目录：`/data/tmp/nano-medium-followup-20261115`。使用了 `tla-performance-profiling`、`tla-call-chain-analysis`、`tla-model-validation` skills。之前的报告及全部 dirty/untracked 工作保留；没有提交 Git，没有覆盖默认 JAR/native，没有修改模型或配置，也没有修改任何生产 Java/CUDA 源码。

## 1. 基线及实际执行环境

HEAD：`db20d2720bd9376c3024454b01f7d8b3749b713d`。

重新逐文件比较当前生产源码与 `candidate-compaction-abort/manifest.json`，691 项全部相同，没有额外或缺失的文件。核对产物实际 SHA-256，而非文件时间。`baseline/comparison.json`、`baseline/status.txt`、`baseline/dirty.patch`、完整 `baseline/source` 固定本轮基线。

| 项目 | 当前验收基线 SHA-256 |
|---|---|
| 独立 JAR | `435b43638adb383914210567f142039e2a4943cf0c965f86be325a5f3f94575a` |
| 独立 semantic native | `77e3ab9f0fefe18dbdc1cb142fc87d19c42479fceee8dcea1b3e7e34b81c3d64` |
| GPUCheckedTla.cu | `2813021a031f4002abfcfa4343f12d17807f7341b312d5b65ca609acc70125cd` |
| 默认 dist JAR（保护项） | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| 根目录 semantic native（保护项） | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |

验收基线 JAR/native 已复制到新证据目录的 `baseline/artifacts`。JAR 内逐 class 摘要保存在 `baseline/class-sha256.json`。原普通性能命令把 `.../20261114/tests` 放在 JAR 前面；本轮检查该目录与 JAR 的 class 路径交集为 **0**，不存在该目录遮蔽生产 class 的情况，见 `baseline/classpath-shadow-audit.json`。模型、cfg 和默认产物均与先前保护摘要一致。

本轮没有新建观测 JAR/native。旧 `diagnostic-java`、`edge-audit-java`、nvprof 的数据仍属于诊断证据，不能作为普通计时样本。

当前沙箱中 `/dev/nvidia*` 不存在，`nvidia-smi` 实际退出 **9**。可以读取 `/proc/driver/nvidia/version` 的 550.54.15 版本信息，CUDA 12.4 工具也存在；这不能证明 CUDA 设备可用。对宿主 GPU 查询请求的自动审批未执行命令，错误为 HTTP 404：审批服务使用的 `gpt-5.6-luna` 不可用。该故障不是关于命令安全性的否定，也不能据此判定宿主 GPU 损坏。

`commands.json`、`environment-*.log` 保存本轮实际执行的环境命令、返回码和输出，`approval-blocker.json` 保存未执行的审批动作及原因。当前新测量不能与历史 P100 时间混合。

## 2. 实际调用链与重试边界

```mermaid
flowchart TD
    J[GpuTlaCheckedFrontier.stepGpuSegmented] --> B[GpuCheckedNativeBackend.genericFrontierRunGpuSegment]
    B --> N[GPUCheckedKernel JNI: genericFrontierRunGpuSegment]
    N --> I[gpuSegmentProcessInput：每个输入 descriptor 一次]
    I --> K[genericResidentStepKernel：Next、递归、GPU 检查、VIEW/FP/digest、visited/ID]
    K --> G[读取 generation control；错误终止]
    G --> E[gpuSegmentCompactEdgeChunk：完整边目标压缩]
    E -->|HEAP/SHARE overflow；块大于 1| E
    E --> A[accepted 输出压缩]
    A -->|HEAP/SHARE overflow；块大于 1| A
    A --> R[构造 JNI 批次并返回]
    R --> C[原 CPU sidecar/accepted 检查；CSR awaitDrained]
    C --> L[genericFrontierCommitLayer]
    L --> P[发布 Java 下一层与深度]
```

对应源码锚点：

| 位置 | 审计结论 |
|---|---|
| `GpuTlaCheckedFrontier.java:542`、`:624` | 主循环；先检查和 drain，再 native commit，再发布 Java frontier |
| `GpuCheckedNativeBackend.java:179` | semantic native 分派 |
| `GPUCheckedTla.cu:10428`、`:10551` | JNI 输入 descriptor 循环，调用 `gpuSegmentProcessInput` |
| `GPUCheckedTla.cu:9914`、`:10120` | 每个 descriptor 的 generation，按不重叠 source 区间启动 Next |
| `GPUCheckedTla.cu:6102`、`:6431` | 性质检查先于 visited 插入；每个 kernel lane 处理一个 source |
| `GPUCheckedTla.cu:9525` | 边压缩失败重试，仅处理已保存的完整目标 roots |
| `GPUCheckedTla.cu:10318` | accepted 压缩失败重试，仅处理已 accepted 的 roots |
| `GPUCheckedTla.cu:10793` | commit 拒绝 generation 状态错误或 overflow |

两个压缩重试循环都只重复 Mark、Measure、exclusive_scan、Assign、Copy、Map，以及控制数据读取。输入区间仅在成功后推进。失败块不发布 payload，不累计成功 sharing stats。每次失败后块大小按 `(candidate + 1) / 2` 减小，单条仍无法容纳则终止。

**这些重试不重新执行 Next、递归 IR、原 GPU 性质检查、canonicalization、VIEW fingerprint/digest 或 visited 插入。** 压缩时重复的是值图遍历和搬运。CPU sidecar 在 JNI 返回之后执行，同样不在压缩重试循环里。Next 内部的分支枚举、递归实参求值次数仍需另外计量，不能把“source 不重试”解释成“每个表达式只求值一次”。

visited 和稳定 ID 在 generation 阶段已经改变；压缩重试不回滚、不再次分配 ID。所有 descriptor、检查与 drain 成功后才提交层。终止错误依赖现有 fail-stop，不能从这些代码推导出失败后可以重跑整层。本轮没有引入回滚或改变提交协议。

## 3. 从有效普通日志还原重试次数

新增离线脚本 `analyze_retry_evidence.py` 使用已验收的普通 Medium 日志；没有插入计数器，没有新增设备或运行时开销。该脚本只用于已经审计的 Nano unified 完整边模式，假设和一致性断言都写在脚本及 JSON 中，不把公式推广到其他布局。

对一个完整层，令：

- `N`：native 输入 descriptor 数。初始为 1，随后来自上一层成功 accepted 输出 descriptor；Java 保留这些 descriptor。
- `A`：全部压缩尝试数；`S`：成功 accepted 块数；`E`：成功完整边块数。
- `H`：该层 `d2hHeaderBytes` 增量；`C`：`d2hCalls` 增量。

审计计数位置得到：

```text
H = 32*N + 16*A
C = N + A + S + 2*E
失败尝试数 = A - S - E
```

每个输入有一个 32-byte generation control；每次压缩尝试有一个 16-byte control；成功 accepted 块有一次 payload D2H，成功完整边块有两次（目标值和边记录）。`segmentHeaders` 只统计成功 accepted 输出，不代表全部传输包。`rawEdges=0` 在这个完整边路径上不能解释成没有边，因为该计数仅在另一条 compact 分支中累加。

另用 H2D 调用数、accepted 增量、frontier、distinct 和完整计数交叉检查全部层。独立复用的 `candidate-large5-profile` nvprof 有 **14** 次 Mark、**12** 次 Pack；计数公式同样得到 14 次尝试、12 次成功、2 次失败。这是有界 Large 五层样本的交叉核验，不是 Large 完整检测结论。

| 已有普通完整运行 | 墙钟 s | 压缩尝试 | accepted 成功块 | 完整边成功块 | 失败后重试 |
|---|---:|---:|---:|---:|---:|
| `5-candidate` | 324.38 | 164 | 41 | 73 | 50 |
| `7-candidate` | 318.61 | 164 | 41 | 73 | 50 |
| `11-candidate` | 324.60 | 164 | 40 | 73 | 51 |

预热 `1-candidate` 单独保留：327.90 秒、166 次尝试、115 次成功、51 次失败。没有把预热算入普通样本统计。

三次正式运行均完整处理 **530,587 个 source**、生成 **1,120,078 条普通后继**，新增 accepted **530,586**；加 Init 后 generated 为 **1,120,079**、distinct **530,587**，深度 **11**、queue **0**。由这些压缩重试导致的 source generation 重做为 **0**（源码审计结论，非设备指令计数）。

逐层账本如下，失败数写三次范围，时间写逐层中位数。逐层中位数不能相加代替某次真实运行。

| 层 | source | generated | accepted | 压缩失败次数范围 | 全层中位数 s |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 2 | 0 | 0.023 |
| 2 | 2 | 20 | 20 | 0 | 0.086 |
| 3 | 20 | 240 | 220 | 0 | 0.189 |
| 4 | 220 | 3,160 | 2,420 | 0 | 0.500 |
| 5 | 2,420 | 19,736 | 15,276 | 0 | 3.212 |
| 6 | 15,276 | 65,984 | 45,504 | 4 | 11.038 |
| 7 | 45,504 | 153,456 | 97,380 | 14 | 35.139 |
| 8 | 97,380 | 245,952 | 135,272 | 14—15 | 67.845 |
| 9 | 135,272 | 292,384 | 141,468 | 12—13 | 92.184 |
| 10 | 141,468 | 246,120 | 93,024 | 5—6 | 93.933 |
| 11 | 93,024 | 93,024 | 0 | 0 | 11.711 |

原日志不能恢复每次尝试的 candidate 数、具体 HEAP/SHARE 原因、尝试容量/需求、成功和失败 kernel 时间或尝试前后 ID 快照。JSON 对这些项目明确写 unknown/null，没有按失败次数估计耗时。

### 计时盲区

当前 `d2hWaitNanos` 不能充当压缩总时间：控制等待计时开始于 `thrust::exclusive_scan` 之后。安装的 CUDA 12.4 `thrust/system/cuda/detail/scan.h:206` 调用 `synchronize_optional(policy)`，普通 `thrust::cuda::par.on(stream)` 的策略需要同步。因此之前排队的 Mark/Measure 等工作可在 scan 返回前就已被等待，未进入后面的控制等待计时。此结论来自本机安装头文件和调用点，不是新 GPU 计时结果。

同样，Next 融合内核包含递归、普通 IR、检查、canonical/VIEW、摘要和 visited。不能用 JNI/native 时间当递归时间，不能把 API 等待时间与 GPU kernel 时间相加，也不能用压缩失败次数判定其为剩余首要瓶颈。

## 4. 8-block 限制和 arena 所有权

`GPUCheckedTla.cu:10121` 对 HasCalls 的单次 launch 源状态数上限为 1,024，threads=128，因此最多 8 blocks。非递归模板不受这个递归上限影响。

`gpuTlaEnsureCallScratch`（`:3389`）分配并发布 arena；resident program 准备（`:5102`）保证至少 1,024 lanes。`GPUCheckedTlaEvalBody.cuh:15` 以 **blockIdx*blockDim+threadIdx** 索引，不使用全局 source ordinal；每个 lane 独占一个 `GpuTlaCallData`。连续 launch 在相同 compute stream 上顺序执行，所以 lane 切片可以跨 launch 重用。CALL/RETURN 没有逐调用 CUDA 分配。

这个上限与实际 arena 容量配套。只去掉 launch 上限会让更多 lane 越过 arena 检查并产生容量错误；不能仅删除保护。metadata/stuttering 的递归模板另有按完整 source descriptor 向上取整分配的调用，其他执行组合的 arena 高水位不能一概说成 1,024。

从冻结源码直接抽取三个结构定义，独立 host C++ 编译验证 `GpuTlaEvalSlot=24 bytes`、`GpuTlaCallData=54,536 bytes`。这是 host ABI 布局预算，不是新的设备内存测量或并发正确性验证。

| blocks × 128 threads | arena lanes | arena MiB | 相对 8 blocks 增量 MiB |
|---|---:|---:|---:|
| 8 | 1,024 | 53.258 | 0 |
| 16 | 2,048 | 106.516 | 53.258 |
| 32 | 4,096 | 213.031 | 159.773 |
| 64 | 8,192 | 426.063 | 372.805 |

旧 launch trace 在 P100（56 SM）上确实记录最多 8 blocks、每 block 128 threads、255 registers/thread；accepted native 的 resource dump 也报告 255 registers。`STACK:UNKNOWN`、`LOCAL:0` 不能证明递归被调函数没有栈或 spill。8-block 对活跃 SM 数构成上限，但不直接给出端到端加速比。

本轮没有修改 launch、arena、batch 或全局容量。16/32/64 blocks 的并发值堆竞争、索引边界、临时区峰值、资源错误及 sanitizer 均 **NOT_VALIDATED**，吞吐和墙钟也未测量。

## 5. 正确性、性能和本轮决定

复用的 Medium 完整正确性证据仍有效，因为生产源码、JAR/native 和模型/cfg 全部吻合。既有 edge audit 退出 0，11 层、1,120,078 条普通边，逐 source 的 CPU TLC 完整后继多重集合无 missing/extra，CPU VIEW fingerprint 与 GPU 相同，530,587 个稳定 ID 与规范化 VIEW 双射、ID 连续。它核对 GPU 实际选取的完整代表，不等于另存两份独立 CPU/GPU CLI 图做逐边文件比较。

既有 CPU/GPU CLI 完整计数均为 1,120,079 / 530,587 / queue 0 / depth 11；原 TypeInvariant、SafetyInvariant、死锁检查无错误。Nano 原 cfg 未声明活性性质，不能宣称验证了 Nano 活性。之前的递归、VIEW、容量、fail-stop、活性小 fixture 和四种 sanitizer 仍属于旧候选的验收，不能借用为 16/32/64-block 新候选通过。

本轮实际新增验证：691 项生产源码、artifact/model/default 摘要核对；Java classpath 遮蔽检查；四个既有完整 Medium 日志账本；一个既有 nvprof 样本交叉核验；host 帧布局编译，均通过。新的 GPU 语义回归、sanitizer、端到端交错运行和非递归退化检查 **未运行**。旧合并 JVM 套件失败、IsInjective 支持限制和旧全库测试编译问题没有在本轮重跑或修复。

当前唯一可引用的普通完整性能仍为之前的三次：**324.38 / 318.61 / 324.60 秒**，中位数 **324.38**、范围 **318.61—324.60**、MAD **0.22**。这些是已验收基线数据，不是此次新收益。CPU 32.84 秒也来自旧交错实验。

**决定：保留当前验收实现；不接受新性能候选。** 新分析排除了“输出压缩重试重新执行递归 Next”这个具体解释，但没有测得压缩重试、递归融合 kernel 与并发限制各自的总耗时份额，不能宣布首要瓶颈已定位，更不能宣称性能问题已解决。

恢复 GPU 访问后，缺少的最小证据是：在独立可关闭 observer 中，按 source descriptor/压缩块/attempt 记录容量、status 和 CUDA events，并计时整个 scan 调用；generation event 单列，payload stream 单列，CPU 检查与层 commit 单列。attempt 区间内分阶段时间只相加一次，host wait 作为嵌套时间单列。先测 observer 开销，再决定是否进行单变量 arena/launch 扫描或分段候选。任何候选仍需原完整 edge/identity oracle、错误/容量/递归回归、四种 sanitizer，以及预先固定 AB/BA/AB 的至少三对普通完整运行。本报告没有把这些待执行项目当作完成的交付。

## 6. 重现本轮离线分析

本轮脚本及日志均在新证据目录。分析只读历史样本，不启动 GPU：

```bash
cd /root/tlaplus-gpu
python3 /data/tmp/nano-medium-followup-20261115/analyze_retry_evidence.py
```

环境和 host 帧布局的一次性冻结脚本为 `freeze_environment_and_layout.py`，已运行，退出 0；内部 `nvidia-smi` 退出 9，host C++ 编译和执行各退出 0，详细 argv 在 `commands.json`。该脚本故意拒绝覆盖已有冻结产物，不能在同目录当作重复 benchmark 执行。

历史完整 GPU 命令、JVM/容量/FP/seed/配置、exit 0 和原始日志位于 `/data/tmp/nano-recursion-20261115/candidate-medium-performance/{5,7,11}-candidate` 的 `command.json`、`run.log`；新账本逐项引用这些文件及其 SHA-256。CPU 与完整 edge audit 的原命令仍由旧 `delivery-index.json` 和本轮 `baseline` 引用。未新增或启动 Large 检测。
