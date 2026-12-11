# L20 上的 Rust 不变量执行计划优化

在仓库根目录执行。两组均启用按源状态调度、一个 TLC worker、legacy64、原槽续探、不变量和死锁检查。

```bash
TLC_GPU_CHECKED_SOURCE_SCHEDULING=1 ./tlc-gpu MCPaxos.tla MCPaxos.cfg
TLC_GPU_CHECKED_SOURCE_SCHEDULING=1 TLC_GPU_RUST_IR=1 ./dist/rust-l20/tlc-gpu MCPaxos.tla MCPaxos.cfg
```

在 L20 的 JDK 17 环境，用 fast-anything 的 nvcc 启动器扫描实际 Java 子进程，然后用 `cuda-trace --original` 获取完整 33 层的 CUDA 时间线。启动器的主机耗时包含等待 JVM 的时间。GPU 上的 `genericResidentStepKernel` 执行 1,278 次，共 151.43 秒，占内核时间的 99.8%。H2D 和 D2H 传输累计分别为 0.217 秒和 0.171 秒。CUDA API 等待与设备执行可重叠。[原始时间线汇总](../../states/fast-rust-mcpaxos.V1M3Hafv/.fast/cuda/original-1796917028577422042-448161/summary.txt)

Rust 在主机加载不变量时识别 `<<x,y>> \in F[k]` 的指令序列，用一个带回退路径的指令替换开头的局部变量加载，保留所有跳转位置。CUDA 只在当前不变量已缓存函数值、键查找成功且集合元素可处理时直接比较二元组分量，省去临时二元组分配和中间指令分派。其余情况执行原指令。规则以编译后的指令和运行时值表示为依据。Rust 库静态链接到 JNI 库，运行发布包只需原 Java/CUDA 环境。

| MCPaxos 全程进程墙钟 | 第一次 | 第二次 |
|---|---:|---:|
| 原发布包 | 162.66 s | 161.83 s |
| Rust 规划开启 | 141.89 s | 139.94 s |
| 同一候选库关闭规划 | 169.30 s | — |

两组各两次的平均耗时减少 21.33 秒（13.15%）。33 层的生成数、不同状态数和待展开数逐层吻合，最终得到 70,696,917 个生成状态、8,220,065 个不同状态、队列为零。此模型的验证范围是逐层计数和实际成员判断的回放。[计时](../../states/fast-rust-mcpaxos.V1M3Hafv/timings.tsv) · [逐层结果](../../states/fast-rust-mcpaxos.V1M3Hafv/candidate-on-1/layers.tsv)

独立验证库在 MCPaxos 前 14 层对每次走专用路径的判断同时调用原始成员检测，发现差异即返回错误。日志保留前 250 条真值和前 250 条假值；该前缀达到 554,692 个不同状态。PairVotes 负例命中两个规划位置，CPU 和 GPU 均报告 Agreement 违反。TwoPhaseRM7 命中零处，完整检测得到 296,448 个不同状态。[设备回放](../../states/fast-rust-mcpaxos.V1M3Hafv/shadow/run.log) · [负例](../../gpu_generic_tests/rust_ir/PairVotes.tla)

## 从源码重建

使用仓库原有的 CUDA/JDK/Ant 工具链和支持 Rust 2021 edition 的宿主机 rustc。本机也可将 `RUSTC` 指向已安装的独立编译器。构建目标使用一个尚不存在的目录。

```bash
TLC_BUILD_RUST_IR=1 ./tools/build_gpu_l20.sh /tmp/tlc-rust-pair-l20
TLC_GPU_CHECKED_SOURCE_SCHEDULING=1 TLC_GPU_RUST_IR=1 /tmp/tlc-rust-pair-l20/tlc-gpu MCPaxos.tla MCPaxos.cfg
```

同一候选库上设 `TLC_GPU_RUST_IR=0` 可关闭规划。构建时另设 `TLC_VERIFY_RUST_IR=1` 可开启设备回放，仅用于验证。小反例可以用同一命令的最后两个参数换成 `gpu_generic_tests/rust_ir/PairVotes.tla gpu_generic_tests/rust_ir/PairVotes.cfg`。
