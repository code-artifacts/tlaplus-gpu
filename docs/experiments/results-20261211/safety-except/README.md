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

Rust 在上传前验证单步路径和直线 RHS 的栈效果，避开跨指令入口、分支、循环、递归和嵌套路径。CUDA 在该表达式内记录第一个匹配的后继槽位。写回从后缀继续搜索，后续匹配仍能覆盖前缀中的匹配。不同堆、超出容器容量、区间域和不支持的 IR 保持原求值路径。每次新更新重置暂存位置。优化不分配额外设备缓冲区。普通主展开 kernel 的资源用量仍是每线程 255 个寄存器、32,416 字节栈。详细资源见 `cuda-resources.txt`，动态计数见 `diagnostic-toggle.jsonl`。诊断计数使用设备原子操作，正式计时由独立的无计数构建执行。

## 正确性

`verify-final.txt` 保存 CPU、冻结基线和两个同库开关的比较。RM7 的 296,448 个不同状态逐层按值一致。合成用例包含显式函数、顺序更新多个子句、记录、嵌套记录与函数路径以及元组。CPU 和各 GPU 组得到相同的两个状态和转移，包括终态指向已访问自身且无死锁。初态与后继不变量、已访问目标上的动作性质以及真实死锁均复现。后继不变量和动作性质的 GPU 见证边分别为 1 → 2 和 1 → 0，与 CPU 反例中对应的边一致。

缺键或缺字段时 CPU 按原 TLA+ 语义保留旧值，三组 GPU 都报告已有的 successor staging status=4。GuardGap 也保留已有 CPU/GPU 分歧。以上三项是负向对照，GPU 基线一致不能视为 CPU 语义通过。大型模型逐层核对 generated、distinct、frontier 和最终队列。未对大型模型导出全边集合。

## 复验输出

每个样本目录含命令、完整输出、实际加载库和每层统计。正式墙钟及 TLC 时间分别保存于 `dev-rm7.jsonl`、`dev-slush.jsonl`、`dev-long.jsonl`、`holdouts.jsonl`。显存采样和设备计数独立运行。

```bash
python3 "$d/summarize.py" "$d/holdouts.jsonl"
python3 "$d/summarize.py" "$d"/dev-{rm7,slush,long}.jsonl
python3 "$d/verify.py"
```
