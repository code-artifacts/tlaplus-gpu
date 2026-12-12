# TLC GPU 安全性检测的 EXCEPT 路径复用实验

实验入口固定 JDK 17，并开启本轮规则。传入原规约和原配置即可。冻结发布包与候选使用同一个 JAR。候选 CUDA 库从独立快照构建，基线和现有工作树保留原状。

```bash
cd /home/ubuntu/tlaplus-gpu
d=states/safety-except-20261211
"$d/tlc-gpu" MODEL.tla MODEL.cfg
TLC_GPU_EXCEPT_PATH_REUSE=0 "$d/tlc-gpu" MODEL.tla MODEL.cfg
"./states/unknown-gpu-speed.s1wSQ9ow/candidate/tlc-gpu" MODEL.tla MODEL.cfg
bash "$d/build.sh" "$PWD/$d/rebuild"
TLC_GPU_EXCEPT_PATH_REUSE=1 "$d/rebuild/tlc-gpu" MODEL.tla MODEL.cfg
```

补丁 `except-path-reuse.patch` 相对 `../safety-optimization-20261211/source-before/` 生成。它同时包含仅在诊断宏下编译的计数路径。基线、输入、测试用例和候选校验见 `baseline.sha256`、`inputs.sha256`、`fixtures.sha256`、`candidate.freeze`。实际 JVM 加载路径在 `actual-libraries.txt`。筛选记录与冻结门槛在 `protocol.md`、`screen.tsv` 和 `screen/results.tsv`。

## 证据和实现

用 Fast Anything 的 nvcc 转发启动器抓取真实 Java 进程的 CUDA 轨迹。原始 SQLite 中执行设备内核的进程是 Java。RM7 与 SlushMedium 的主展开内核分别累计 0.119 和 8.583 秒，占设备内核累计时间的 97.2% 和 97.9%。该内核包含多个算子。轨迹中的首次设备内核分别发生在采集启动后 1.398 和 1.478 秒。该间隔也覆盖进程启动、解析及 CUDA 初始化。轨迹路径、Java PID 与传输时间见 `profile-summary.tsv`。

原解释器先执行 `EXCEPT_SAVE_AT`，找到第一个匹配项供 `@` 读取。随后执行 RHS，再由 `EXCEPT_UPDATE` 逐层重找并构造更新后的值。对显式域函数和记录，写回扫描整个域并采用最后一个匹配。对区间域和元组，已有索引计算。

| 诊断模型 | 更新次数，全部单层 | 写回比较，关 / 开 | 复用更新次数 | 避免比较次数 |
|---|---:|---:|---:|---:|
| TwoPhase RM7 | 2,670,976 | 18,696,832 / 8,012,928 | 2,670,976 | 10,683,904 |
| SlushMedium | 107,175,990 | 582,082,026 / 200,489,484 | 104,147,706 | 381,592,542 |

Rust 在上传前验证单步路径和直线 RHS 的栈效果，避开跨指令入口、分支、循环、递归和嵌套路径。CUDA 在该表达式内记录第一个匹配后的扫描位置。写回从后缀继续搜索，后续匹配仍能覆盖前缀中的匹配。不同堆、超出容器容量、区间域和不支持的 IR 保持原求值路径。每次新更新重置暂存位置。优化不分配额外设备缓冲区。普通主展开 kernel 的资源用量仍是每线程 255 个寄存器、32,416 字节栈。详细资源见 `cuda-resources.txt`，动态计数见 `diagnostic-toggle.jsonl`。诊断计数使用设备原子操作，正式计时由独立的无计数构建执行。

## 正确性

`verify-final.txt` 保存 CPU、冻结基线和两个同库开关的比较。RM7 的 296,448 个不同状态逐层按值一致。合成用例包含显式函数、顺序更新多个子句、记录、嵌套记录与函数路径以及元组。CPU 和各 GPU 组得到相同的两个状态和转移，包括终态指向已访问自身且无死锁。初态与后继不变量、已访问目标上的动作性质以及真实死锁均复现。后继不变量和动作性质的 GPU 见证边分别为 1 → 2 和 1 → 0，与 CPU 反例中对应的边一致。

缺键或缺字段时 CPU 按原 TLA+ 语义保留旧值，三组 GPU 都报告已有的 successor staging status=4。GuardGap 也保留已有 CPU/GPU 分歧。以上三项是负向对照，GPU 基线一致不能视为 CPU 语义通过。大型模型逐层核对 generated、distinct、frontier 和最终队列。未对大型模型导出全边集合。

## 复验输出

每个样本目录含命令、完整输出、实际加载库和每层统计。正式墙钟及 TLC 时间分别保存于 `dev-rm7.jsonl`、`dev-slush.jsonl`、`dev-long.jsonl`、`holdouts.jsonl`。显存采样和设备计数独立运行。

**发布判断：不默认启用。** 下表时间为完整进程墙钟中位数，单位秒。A 是冻结基线，B/C 是同一候选库关闭/开启规则。加速比大于 1 表示开启组更快。

| 模型 | A | B | C | A/C | B/C |
|---|---:|---:|---:|---:|---:|
| TwoPhase RM7 | 1.79264 | 1.78929 | 1.79239 | 1.00014 | 0.99827 |
| TwoPhase RM10 | 63.07408 | 63.37285 | 63.09829 | 0.99962 | 1.00435 |
| SlushMedium | 17.03220 | 16.76228 | 16.87642 | 1.00923 | 0.99324 |
| MCPaxos | 141.08196 | 138.88607 | 139.22954 | 1.01330 | 0.99753 |
| Peterson（留出） | 1.60010 | 1.60005 | 1.60066 | 0.99965 | 0.99962 |
| SyncCons（留出） | 1.74424 | 1.74868 | 1.74753 | 0.99812 | 1.00066 |
| DepthFirstTerminate（留出） | 1.55383 | 1.55665 | 1.55694 | 0.99800 | 0.99981 |

111 次正式运行完整结束，各模型的逐层计数和结论一致。三个留出家族的等权几何平均为 A/C 0.99859×、B/C 1.00003×；相对基线最坏中位数变化为慢 0.200%，没有任何家族达到节省 5%。DepthFirstTerminate 的静态命中为零，留在统计中。三个留出家族也全部通过独立的 CPU 逐层状态值对照。具体样本、范围、TLC 时间和配对胜次见 `dev-summary.txt` 与 `holdout-summary.txt`。显存峰值为独立运行中按约 0.1 秒间隔采到的 GPU 总量上界样本，见 `memory.jsonl`；不使用该轮墙钟作性能结论。

同库 Fast Anything 单次诊断对照中，RM7 与 SlushMedium 的主展开内核累计分别少约 0.25 ms 和 36.36 ms。该差值是融合路径净变化，无法单独归因到路径查找。正式墙钟没有显示稳定收益；路径比较省下后，RHS、容器复制、指纹和判重工作仍然存在。候选较冻结基线快而同库开关不快的差异不能归给本轮规则。

## 不变复合变量的哈希诊断

`headroom/` 从冻结基线快照独立构建。在已有的同源状态生命周期内统计重复的非空复合根。在影子模式下，按变量位置缓存和重用原算法的值哈希，并对每个后继双算完整 64 位键。实际 visited 仍使用原键。影子路径使用每源 128 个 64 位缓存项及 128 位掩码，服务于计数和逐键比对。这项额外内存不属于 EXCEPT 候选，也不用于估算正式版开销。

| 模型 | 可复用的复合根哈希次数 | 重复访问的直接子项 | 64 位键双算数 / 差异 |
|---|---:|---:|---:|
| TwoPhase RM7 | 4,358,692 | 17,534,677 | 2,744,705 / 0 |
| SlushMedium | 157,018,957 | 812,449,848 | 65,138,522 / 0 |
| MCPaxos | 107,087,097 | 642,522,582 | 70,696,916 / 0 |

这些数字是下一轮的工作量证据，并非加速比。优先验证更小的每源缓存能否在消除重算的同时避免增加局部内存负担；另行冻结留出集再做正式 A/B。常量键查找尚未进入本轮动态测量或候选实现。

```bash
bash "$d/headroom/build.sh" "$PWD/$d/headroom/rebuilt-counts"
TLC_BUILD_HASH_SHADOW=1 bash "$d/headroom/build.sh" "$PWD/$d/headroom/rebuilt-shadow"
```

```bash
python3 "$d/summarize.py" "$d/holdouts.jsonl"
python3 "$d/summarize.py" "$d"/dev-{rm7,slush,long}.jsonl
python3 "$d/verify.py"
python3 "$d/verify_additional.py"
```
