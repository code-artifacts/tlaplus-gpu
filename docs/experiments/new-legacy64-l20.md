# `new-legacy64` 在 L20 上的验收

当前实现给 `new-legacy64` 分配原生编号 4。键计算沿用旧值表示和基本值哈希，替换元组、函数、集合、记录与整状态的合并规则。区间域函数依次加入下界、上界和各项值哈希。新版 visited 每槽包含一个 64 位键和一个 32 位状态 ID，集合的两个累加和只用于哈希计算。原槽续探复用旧路径的 acquire/release 发布协议。

七对见证中的 GPU 新键均与独立 Java 参照及原型匹配。按 A、B、A、B 的顺序插入得到的旧 ID 均为 `[1, 1, 1, 1]`，新 ID 均为 `[1, 2, 1, 2]`。下列键用十六进制表示。

| 见证 | 旧 GPU 共同键 | 新 GPU A / B（等于 Java 参照） |
| --- | --- | --- |
| 四元组 | `c64d92f7ff0eceeb` | `25a95949bb383498` / `06f1a71349a304dc` |
| 单项函数 | `3b7fde8e4dcbb316` | `f970ab4cd6a4fb3f` / `18995dec2a442a11` |
| 单字段记录 | `90999dde5392be01` | `205b96c906be3273` / `5b3e622722b8936f` |
| 两个不同集合 | `9b9070f0e4b18722` | `28e9676a7b0763d4` / `2dbee98d0751901b` |
| 元组与单项函数 | `3f2c85e2cfa5ef2a` | `32780c222500987b` / `650322bda601fb15` |
| 含元组的嵌套记录 | `2bb5e97134eb992e` | `c11f772ff8cc1b2e` / `0f443c76533fc3e9` |
| 四个整数变量 | `36cbf108ca0d4639` | `1b7c2408ede9998b` / `f97bb94417ebb13b` |

七对见证在正常 TLC 入口上均通过对照。CPU 和新版 GPU 都发现 `FirstOnly` 违反，旧模式复现误合并并报告成功。新版 GPU 的检查逐条解码源状态和目标状态，以 TLC 值相等判定核对 `Init` 和 `Next`。单字段记录的 `DOMAIN` 用例现在报告了预期违反，与只比较记录值的附加用例核对同一条转移。[独立构建回归日志](../../states/new-legacy64-clean.VVX5Kej0/final-validation.log) · [单字段记录反例核对](../../states/new-legacy64-clean.VVX5Kej0/final-validation/RecordWitness-new-legacy64/counterexample.log)

独立构建还通过了 27 种值、32/64 位根偏移、容器换序、同槽异键、512 个并发插入和容量失败检查。开关原槽续探分别验证了初态与后继不变量、死锁、已访问目标的动作属性和活性边。RM7 完整状态值对照在 23 个非空层、296,448 个不同状态上吻合，覆盖 CPU 与 `legacy64`、`new-legacy64`、`normalized64` 和 `fp64-digest`。CPU FP64 与 CSR 的 4 项 JUnit 测试通过。表达式编译器的 8 个测试分 JVM 通过，整类同 JVM 运行时 MCPaxos 的 `TypeOK` 解析用例失败。[身份与布局](../../states/new-legacy64-clean.VVX5Kej0/final-validation/identity.log) · [CPU 测试](../../states/new-legacy64-clean.VVX5Kej0/cpu-fp-csr.log) · [编译器隔离测试](../../states/new-legacy64-clean.VVX5Kej0/compiler-tests-isolated.log) · [同 JVM 测试](../../states/new-legacy64-clean.VVX5Kej0/compiler-tests.log)

### 构建和复跑

以下命令需在有 NVIDIA L20 和 CUDA 工具链的环境执行。每次构建及计时使用独立目录。计时保留原模型及配置、单 worker、`-fp 80`、`-seed -4330492216481199137`、`-checkpoint 0` 和每个模型的原容量参数。两组都开启 `visited.resume`。

```bash
cd /home/ubuntu/tlaplus-gpu
run_root=$(mktemp -d "$PWD/states/identity-l20.XXXXXXXX")
bash tools/build_gpu_l20.sh "$run_root/package" && \
  bash tools/run_new_legacy64_validation.sh "$run_root/package/lib" "$run_root/validation" && \
  bash tools/run_new_legacy64_benchmark.sh "$run_root/package/lib" "$run_root/benchmark"
```

正式计时与部署包使用的 JAR、CUDA 库 SHA-256 见 [构建清单](../../states/new-legacy64.KqR16mcx/build/SHA256SUMS)。本轮另从隔离目录运行 Ant 和 CUDA 干净构建，结果见 [构建日志](../../states/new-legacy64-clean.VVX5Kej0/build.log) 和 [构建清单](../../states/new-legacy64-clean.VVX5Kej0/package/SHA256SUMS)。两套构建均针对 `compute_60 → sm_89`。

实际执行命令和动态加载路径记录在每个用例的 `command.sh` 和 `library.log`。本机证据目录为 `states/new-legacy64.KqR16mcx`，其中 `identity-checks` 保存七对键和 TLC 日志，`runs` 保存完整模型与小模型日志。

### 完整检测耗时

同一张 NVIDIA L20 上每种模式交替完成三次。计算采用 TLC 日志的 `Finished in`，变化率为 `(新中位数 / 旧中位数 − 1) × 100%`，正值表示耗时增加。[正式批次日志](../../states/new-legacy64.KqR16mcx/formal.log)

| 模型 | `legacy64` 中位数（最小–最大） | `new-legacy64` 中位数（最小–最大） | 耗时变化 |
| --- | ---: | ---: | ---: |
| TwoPhase P11 | 404 s（402–405） | 405 s（398–406） | +0.25% |
| MCPaxos | 210 s（209–210） | 210 s（209–210） | 0.00% |

12 次运行全部完成，不变量和死锁检查均开启。P11 的 35 层和 MCPaxos 的 33 层中，每层的生成数、不同状态数、待展开数均一致。P11 最终生成 5,371,377,666 个状态，找到 366,993,408 个不同状态。MCPaxos 分别为 70,696,917 和 8,220,065。两模型的最终队列均为零。大模型证据覆盖逐层计数，小模型 RM7 另对照了 CPU 与四种 GPU 身份模式的逐层状态值。

P11 的三次配对差值为 +1、+4、−7 秒，MCPaxos 两种模式的范围相同。本批次未观察到可重复的端到端退化。

### 旧单 FP64 清理

清理清单记录了 123 项删除、27 项替换、21 项更新、1 项补丁过滤和 1 项重打包。旧验证目录清除了冻结源码、可运行构建、编译类和专用入口。更新了外部混合源码和构建副本，重新打包了当前 L20 发布包，保留旧实验结果和规约。复查覆盖了 41,643 个路径、78 个软链接和 292,858 项归档成员。源码中的旧选项文本用于明确报错，测试中的旧参数用于验证拒绝。CPU FP64 和 GPU `fp64-digest` 的共用 FP64 代码仍有调用方。无法展开的第三方压缩包和系统文件详见扫描输出，Git 对象和系统备份按任务范围保留。[逐项清单](../../states/new-legacy64.KqR16mcx/removal-actions.tsv) · [扫描输出](../../states/new-legacy64.KqR16mcx/removal-final.log)

新模式仍以一个 64 位键识别状态。七对见证的结果仅覆盖这些已知误合并，跨表示等值和集合规范化留待后续处理。
