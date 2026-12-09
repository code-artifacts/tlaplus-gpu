# GPU TLC 大模型回归

随仓库归档的[模型清单](../docs/experiments/optimization/large-20261202/models.tsv)和[运行审计](../docs/experiments/optimization/large-20261202/audit.json)可从[实验索引](../docs/experiments/README.md)查阅。

使用同一台 48 GB L20 主机，比较上一轮基线 `Cfinal` 与通用优化版 `next-v2`。SlushLarge 和 KVStore Large 选用仓库原配置，分别在提交第 21 层和第 12 层后结束。CPU 使用仅供测量的层屏障 JAR，保留截断边界的待展开队列。GPU 使用仅供测量的深度截断 JAR。两种 GPU 构建使用同一模型参数和显存配置。SlushLarge 使用 `normalized64 + presort`，KVStore Large 保留对称约简并使用 `fp64-digest + presort`。本轮每个受控组合为单次运行。计时取完整进程墙钟。测试期间另一个单 worker CPU 检测与部分后期 GPU 样本重叠，结果用于观察本次差异。 [模型清单](/home/ubuntu/tlc-large.O7fxlA4K/models.tsv) · [命令、日志和产物审计](/home/ubuntu/tlc-large.O7fxlA4K/audit.json)

## 同深度性能

| 模型和测量范围 | TLC 生成总数 | 不同状态 | 边界 Frontier | CPU 24 worker | CPU 48 worker | 旧 GPU | 新 GPU | 24 worker CPU ÷ 新 GPU | 新 GPU 显存峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SlushLarge，前 21 层 | 46,471,369 | 7,876,728 | 2,539,000 | 19.957 秒 | 20.956 秒 | 107.889 秒 | 142.749 秒 | 0.140× | 22,606 MiB |
| KVStore Large，前 12 层 | 8,440,592 | 1,167,733 | 742,677 | 4.573 秒 | 4.674 秒 | 39.881 秒 | 40.581 秒 | 0.113× | 24,590 MiB |

两组新旧 GPU 的逐层 `generated`、`distinct` 和 `frontier` 一致，CPU 的截断计数与 GPU 一致。表中 TLC 生成总数包括初始状态，GPU 层日志中的累计生成数只计后继。GPU JAR 和原生库的 SHA-256 及 JVM 实际加载路径已核对。固定深度运行用于比较同等展开工作量，完整检测时间和最终性质结果仍待整图探索。 [SlushLarge 测量记录](/home/ubuntu/tlc-large.O7fxlA4K/campaign.log) · [KVStore Large 测量记录](/home/ubuntu/tlc-large.O7fxlA4K/kvstore-and-aba.log)

## SlushLarge 的阶段对照

| GPU 构建 | 进程墙钟 | CUDA 融合事件合计 | 峰值显存 |
|---|---:|---:|---:|
| 旧 GPU | 107.889 秒 | 98.593 秒 | 22,606 MiB |
| 加指纹排序缓存 | 141.547 秒 | 132.505 秒 | 22,606 MiB |
| 再加不变量优化 | 141.138 秒 | 132.347 秒 | 22,542 MiB |
| 最终通用优化版 | 142.749 秒 | 133.752 秒 | 22,606 MiB |

最终版总墙钟增加 34.861 秒，即 32.3%。融合事件合计增加 35.159 秒，墙钟减去融合事件的差值从 9.296 秒变为 8.997 秒。首次主要退化发生在指纹排序缓存构建，阶段对照覆盖该构建的全部内核变化。缓存的独立成本以及 Next、性质、指纹和去重各自的用时仍待分项测量。最终版日志为 `projected=0`、`branches=79 tasksPerSource=0`，该配置没有启用新增的不变量依赖分组和 Next 分支任务。 [旧 GPU 层日志](/home/ubuntu/tlc-large.O7fxlA4K/runs/slushlarge-baseline-prefix-1-confirm-fixed/run.log) · [最终 GPU 层日志](/home/ubuntu/tlc-large.O7fxlA4K/runs/slushlarge-next-v2-prefix-1-confirm-fixed/run.log)

KVStore Large 最终版比旧 GPU 多用 0.700 秒，差幅约 1.8%。峰值显存相同，单次观测不足以确认有稳定的退化。日志同样记录 `projected=0` 和 `tasksPerSource=0`。 [KVStore Large 最终 GPU 日志](/home/ubuntu/tlc-large.O7fxlA4K/runs/kvlarge-next-v2-prefix-1-scout-fixed/run.log)

## 完整运行与兼容性

- SlushMedium 的历史完整回归访问 9,886,336 个不同状态并完成 90 层。24 worker CPU 的历史中位数为 27.822 秒，旧 GPU 中位数为 110.320 秒，新 GPU 单次为 139.077 秒。新旧 GPU 逐层计数一致。 [完整回归记录](/home/ubuntu/tlaplus-gpu/research/GPU_TLC_General_Optimization_20261201.md:109)
- MCPaxos 历史完整检测访问 8,220,065 个不同状态并完成 33 层。原 GPU 中位数为 1,793.417 秒，48 worker CPU 为 95.381 秒。通用优化版现有对照为前 11 层。 [历史完整实验](/home/ubuntu/tlaplus-gpu/research/GPU_TLC_L20_Optimization_20261130.md:9) · [新版前缀回归](/home/ubuntu/tlc-general.jiCsOUD7/regressions.log)
- Nano Large 保留 VIEW 并使用 `fp64-digest`。在 50 秒试跑预算内完成 6 层，记录 445,662 个后继和 322,139 个不同状态。试跑在第 7 层期间被计时程序终止。 [Nano Large 试跑日志](/home/ubuntu/tlc-large.O7fxlA4K/runs/nanolarge-next-v2-prefix-1-scout-fixed/run.log)
- ABA 异步拜占庭协议在旧、新 GPU 构建上均因一个 Action 分支无法确定变量 `nRcvdE` 的有限后继生成域而在编译阶段退出。 [旧版日志](/home/ubuntu/tlc-large.O7fxlA4K/runs/aba-baseline-prefix-1-scout-fixed/run.log) · [新版日志](/home/ubuntu/tlc-large.O7fxlA4K/runs/aba-next-v2-prefix-1-scout-fixed/run.log)

各次测量目录保存完整命令、加载库路径、输出和计时结果。脚本中记录了固定深度、超时与构建设置。 [复现脚本与数据](/home/ubuntu/tlc-large.O7fxlA4K)
