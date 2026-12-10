# TLC GPU 实验记录

这份索引汇总截至 2026-12-10 的实验材料。归档中的原始命令、日志和哈希清单保留了实测机器上的路径。阅读和引用结果可以直接使用本页的仓库相对链接。复跑时应根据下表设置本机路径，并核对输入与构建的 SHA-256。

## 实验数据

| 实验 | 结果与证据 |
| --- | --- |
| 12 月 10 日 L20 GPU `new-legacy64` | [七对反例、清理审计、计时和复跑命令](new-legacy64-l20.md) |
| 12 月 8 日 TLC GPU 与 WarpSpec GPU | [对照表](warpspec-20261208/comparison.tsv)、[构建状态](warpspec-20261208/build-status.tsv)、[运行状态](warpspec-20261208/run-status.tsv)、[逐模型命令](warpspec-20261208/reproduction-commands.md)、[输入哈希](warpspec-20261208/inputs.sha256) |
| 12 月 4 日 TLC GPU，`visited.resume=true` | [批次结果](tlc-20261204/summary.tsv)、[输入哈希](tlc-20261204/inputs.sha256)、[MCPaxos 命令](tlc-20261204/MCPaxos/command.sh)、[MCno 命令](tlc-20261204/MultiPaxos_MCno/command.sh) |
| 12 月 3 日 TLC GPU，formal legacy64 | [批次结果](tlc-20261203/summary.tsv)、[输入哈希](tlc-20261203/inputs.sha256)、[MCPaxos 命令](tlc-20261203/MCPaxos/command.sh) |
| CPU 完整检测 | [MCPaxos a4](tlc-cpu/MCPaxos-a4.log)、[a4 实际配置](tlc-cpu/MCPaxos-a4-effective.cfg)、[MultiPaxos MCno](tlc-cpu/MultiPaxos-MCno.log)、[TwoPhase RM12 从检查点恢复](tlc-cpu/TwoPhase-RM12-recovered.log) |
| GPU 通用优化 | [实验报告](../../research/GPU_TLC_General_Optimization_20261201.md)、[模型清单](optimization/general-20261201/models.tsv)、[原矩阵](optimization/general-20261201/matrix.log)、[最终矩阵](optimization/general-20261201/final-matrix.log) |
| 大模型分层回归 | [实验报告](../../research/GPU_TLC_Large_Model_Check_20261202.md)、[模型清单](optimization/large-20261202/models.tsv)、[运行审计](optimization/large-20261202/audit.json) |
| Next 线程排列与容量选段 | [实验报告](../performance/Unified_Next_Layout_Capacity_L20.md)、[原始计时](optimization/next-capacity/timings.tsv)、[候选构建哈希](optimization/next-capacity/build.sha256)、[验证日志](optimization/next-capacity/final-checks.log) |

## 样本口径

- WarpSpec v0.2.1 的 GPU 结果取三次缓存 PTX 后的进程墙钟中位数。P11、MCPaxos 和 RM7 的 TLC GPU 时间取 12 月 8 日同机重跑的进程墙钟，样本数分别为 1、1、3。MCPaxosSmall 和 MCno 的 TLC 时间取 12 月 4 日批次的分钟级 `Finished in` 输出，因此比值是近似值。[计时汇总](warpspec-20261208/comparison.tsv)
- MCno 的 WarpSpec 搜索在模型生成阶段结束，搜索统计为空。RM12 的 TLC GPU 批次记录为容量受限。两行均缺少可配对的 GPU 耗时。[MCno 失败 JSON](warpspec-20261208/MultiPaxosMCno/gpu-1.json) · [RM12 批次记录](tlc-20261204/TwoPhaseRM12/run.log)
- MCno 有两份 TLC GPU 完整日志。对照表采用开启 `visited.resume` 的批次结果（2 小时 06 分钟）。早先独立运行的结果为 2 小时 03 分钟。两份都生成 608,476,261 个状态，发现 222,468,367 个不同状态，深度 37。[批次日志](tlc-20261204/MultiPaxos_MCno/run.log) · [独立日志](tlc-20261204/MultiPaxos_MCno-standalone.log)
- RM12 的 20 小时 09 分钟是从检查点恢复后到结束的耗时。大模型分层回归的耗时对应各自的深度上限。B4 的启动入口使用根目录 `MCPaxosB4.cfg` 和 `MCPaxos.tla`，本次归档只收录了其配置和启动入口。[B4 GPU 脚本](../../tools/run_mcpaxos_b4_gpu.sh)

## 实验路径

| 实测路径 | 归档或复跑时的对应位置 |
| --- | --- |
| `/home/ubuntu/tlaplus-gpu` | 当前仓库根目录。模型和配置保持仓库相对路径 |
| `states/warpspec-comparison/20261208.rpuHV9jJ` | 文本证据位于 [warpspec-20261208](warpspec-20261208/)，复跑可另建 PTX 缓存目录 |
| `states/formal-legacy64/20261203-201951.KZoiYkfd` | [tlc-20261203](tlc-20261203/) |
| `states/visited-resume-legacy64/20261204-165339.IRL2MtxL` | [tlc-20261204](tlc-20261204/) |
| `/data/tlc_states` | 本机状态和检查点目录。已归档的 CPU 日志见 [tlc-cpu](tlc-cpu/) |
| `/home/ubuntu/unified-next-capacity.fUtS038S/selected` | 12 月 3 日 GPU 构建及 MCno 独立运行使用的 JAR 和 .so |
| `/home/ubuntu/tlc-visited-resume.oGG1MeGr/build` | 12 月 4 日批次、12 月 8 日 TLC GPU 重跑及 B4 GPU 脚本使用的 JAR 和 .so |
| WarpSpec 的 `outputs/warpspec/bin/warpspec` | 本机 WarpSpec v0.2.1 可执行文件，源码版本为 `4d258878e1e8c99beb6ef4062f9f75faffd1f07f` |

迁移启动命令时，将其中的仓库根目录、`gpu_build`、WarpSpec 可执行文件和缓存路径换成本机对应位置。JAR 与 .so 按当次实验清单成对核对。当前归档包含文本证据，生成的 Rust/PTX、JAR、动态库、状态队列和检查点仍存放在各自的产物目录。较早报告中部分详细诊断链接仍指向实验主机，本索引链接到本次已归档的证据。
