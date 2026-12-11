# 用 Fast Anything 优化 TLC GPU：实验方案与实施提示词

目标是让未经改写的多个模型在同一个 checked 后端上变快，不是给每个模型配一条专用路径。这里的实测是基线诊断，不是新后端的提速结果。

## 选题依据（单张 L20，当前 Rust 包）

| 模型 | 已有证据 | 用来检验什么 |
|---|---|---|
| MCPaxos | 原式的主展开内核累计 129.21 s，占 GPU 内核时间 99.8%；同包仅改变唯一性谓词写法，未跟踪的完整进程墙钟均值从 141.36 s 到 119.85 s（每组两次） | 在不改规格的前提下，Rust 能否从中间表示识别重复的有限域查询 |
| TwoPhase RM7 | 本轮 Fast Anything 跟踪：主展开内核累计 0.120 s；现有 Rust 规则匹配 0 处，生成 2,744,706，distinct 296,448 | 核对无匹配的开销和启动时间。正式吞吐另跑 P11，不能由 RM7 推断 P11 |
| Dijkstra MC | 本轮 Fast Anything 跟踪：主展开内核累计 2.472 s；Rust 匹配 0 处；活性图阶段日志 1.154 s，trim 和 SCC 在 CPU。生成 282,810，distinct 90,882 | 区分 GPU 展开和活性图处理，同时验证公平性、动作标签和活性结论不变 |
| Slush Medium | 原配置含 TypeInvariant；旧版 Slush Large 的 12 层数据不是当前包的全程数据 | 预先指定为独立模型家族的留出集；先做可完成性检查，冻结候选后才查看其 A/B 性能 |

内核占比的分母是设备内核累计时间，不是进程墙钟。活性图阶段用的是引擎自己的计时，不能与 CUDA 时间盲目相加。RM7、Dijkstra 的新 trace 元数据位于 `states/fast-multimodel-plan.OQx4Ol8Z/{rm7,dijkstra}/trace.json`，其中含原始报告、统计表与程序日志的绝对路径。MCPaxos 的证据位于 `states/rust-headroom.hZ8ofpPe/{timings.tsv,trace/summary.csv}`。

## 可直接复制给 Codex 的实施提示词

```text
请在 /home/ubuntu/tlaplus-gpu 实际实现并验证一项跨模型 TLC GPU 提速，不仅给建议。保留所有已有修改，原发布包、原 .tla/.cfg 不动；新构建、状态和报告放独立目录，不提交、不推送。先交付对照基线，再根据数据选一个改动最小、能复验的候选；不预设一定是哈希、worker 数或量词导致慢。

1. 对照组：以 dist/rust-l20/tlc-gpu 为当前强基线，显式启用 TLC_GPU_CHECKED_SOURCE_SCHEDULING=1、TLC_GPU_RUST_IR=1；同一张 L20、1 worker、同 JDK、同参数、同 fp/seed、checkpoint=0、同 identity/reuse/visited.resume 设置、同容量。先检测 GPU 占用，串行加项目锁，不抢占他人任务。记录源版本（含未提交修改）、.tla/.cfg、参数、实际加载的 JAR/.so 路径及 SHA-256。新规则需独立开关；另测同一候选包关新规则，原有 Rust 优化始终保持开启。

2. 矩阵：开发集 MCPaxos.tla + MCPaxos.cfg；TwoPhase.tla + TwoPhase.cfg（P11），额外用 TwoPhaseRM7.cfg 做启动和无匹配哨兵；experiment/simple/Dijkstra/MC.tla + MC.cfg 作带活性检查的对照。留出集 experiment/middle/Slush/Slush.tla + SlushMedium.cfg。配置路径相对于其模型目录。按原配置保留所有检查和原执行计划要求；记录实际 GPU/CPU 分工。原本不支持或超预算的样本单列，明确边界、错误、预算；受限前缀只能作诊断，绝不混入完整成绩。不要在得知留出结果后更换留出集。

3. 分析：使用 /home/ubuntu/tlc-fast-anything.w5YA0Ole/fa-cli。本机 JDK 17 的 java -jar 不适合直接用其 Java 插件 scan；每个模型建独立实验目录，复用 states/fast-rust-mcpaxos.V1M3Hafv/launch.cu，用 scan -- nvcc -O2 -std=c++17 -arch=sm_89 launch.cu -- <真实启动器绝对路径> <模型绝对路径> <配置绝对路径>，再 cuda-trace --original。确认真实 JVM 子进程、GPU Rust IR 开启、实际库和最终结果；不采用 scan 给启动器 main 的等待时间作为热点。对重要样本用 nsys 交叉核查。将启动、GPU 展开、判重、性质求值、传输和 CPU 活性图分析分开；无法在融合内核内区分时，另做带开关的采样或计数，报告探测扰动。不要把内核占比当墙钟占比、不要把核时与同步等待相加。正式计时关闭 profiler、调试计数和高频轮询。

4. 选择并实现候选：优先寻找至少两个家族中重复出现且代价可观的工作。如存在重复有限域查询，可由 Rust 在 IR 中识别绑定和依赖，CUDA 执行专用操作；缓存限定在已证明有效的状态、绑定和生命周期内。若热点主要是展开或 visited，先测每个生成状态的重复计算、探测、CAS、重试、峰值占用，再选源状态内复用或分段策略。只有 CPU 图阶段在另一个活性模型也占显著比例，才优先试 Rust 的 CSR 遍历。一次只改一项；按 IR、能力、检查要求或资源条件分派，不按模型名或常数名匹配；不把设备数据搬回宿主逐状态处理。不能证明适用时走原路径。

5. 正确性是前置条件。使用小模型的 TLC CPU 作独立参照，以同一 Rust 包旧路径作性能/行为对照。逐层比较生成数、不同状态数和 frontier；小规模对照规范化后的状态值集合、必要的边/标签和有效反例，不跨实现比较运行内 ID。覆盖初态/后继不变量、指向已访问状态的动作性质、真实死锁及活性反例。量词规则另测空域、换序、短路中未定义表达式、跨表示相等、缓存失效和不匹配回退；用设备双算回放或等价性断言验证。检查 states/fast-anything-semantics.u9RwoDsY 中的 GuardGap、PairRows、LegacyWitness 等 CPU/GPU 基线差异：新出现或扩大的差异直接失败；基线已错的场景不能计为正确性通过，受其影响的专用规则不得默认启用。禁止用减少检查、漏状态、丢边或运行时错误换取速度。

6. 验收前锁定样本和门槛。每个可完成模型每组至少 3 次独立进程，交错 AB/BA；短模型增加重复次数，记录冷启动，不用整秒的 Finished in 判断微小差异。主指标为无跟踪全程墙钟中位数，另报范围、TLC Finished in、加速比 T基线/T候选、峰值显存和逐层结果。总体几何平均按预先指定的独立家族等权，不把 RM7 和 P11 算两票，报告完成覆盖率和所有回退。建议发布门槛：至少两个不同家族分别减少 >=5% 且超过重复运行波动；留出集完整通过；任一代表模型出现可复现 >3% 退化则不默认发布。边缘结果增加次数；留出未完成不得宣称全套通过；只有 MCPaxos 获益就报告为针对某类 IR 的局部优化。门槛不是已有结果。

7. 交付补丁、独立构建/回退命令、每模型的热点和阶段占比（注明分母）、完整 A/B 表、逐层语义差异、负例、未完成项、原始 trace/日志路径。明确回答哪几个不同家族实测加快、为何加快、哪些无效或退化，以及是否具备默认启用的证据。没有达到门槛也如实交付，不改基线或放宽验收。
```
