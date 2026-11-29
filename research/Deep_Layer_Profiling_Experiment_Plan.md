# 深层工作负载与测量窗口

日期：2026-11-16。

## 已有数据与无法重放的边界

**日志确认：**`/data/multipaxos-gpu-highmem.v0EtZo/run.log:60–67` 记录16/17/18层候选 5,309,004 / 10,531,386 / 18,554,490，新增状态 1,765,578 / 3,233,760 / 5,328,198。18层 layerWall 为5287.938775534秒。CSV `docs/performance/multipaxos-gpu-first18-20261110.csv` 的前18层累计10232.000735591秒；用户10232.003为近似，不用于虚构额外精度。Native约94.66%是 host包含时间。

**实验确认（文件审计）：**原 run 目录仅有日志及四个0字节 `.st/.fp` 状态文件，没有可重放 roots、heap、frontier、visited 页或 checkpoint。日志计数不能反向恢复状态内容。此前12层 trace 是 normalized64/1024 segment 的另一诊断执行，不是原16–18层快照。

**尚未确认：**深层 Identity/Next/Visited 比例。现有浅层 MCno 或 Nano 测量均不能填补此缺口。

## 三级窗口

1. **合理假设（本阶段可执行）：**现成小型递归复合值模型用于插桩正确性、字段完整性、开关与资源扰动；MCno最多4–8层验证真实模型路径。每进程有硬时限，非空 frontier 只说明有界前缀完成，不能输出完整模型性质成立。
2. **合理假设（后续代理）：**从已有 MCno trace 按 action、Set/Function arity、嵌套深度及每source候选量选中位和尾部 source，保留每个source完整候选多重集。只可称复杂值代理；缺 visited history 时不能复现 hit/new/probe/RESERVED。
3. **尚未确认（真正深层窗口）：**需要15层结束的完整 frontier roots/heap、固定前缀、model/string注册表、IR与常量、identity参数、visited key/digest/ID所有页和nextStableId。层内窗口还需该descriptor边界快照。当前无此输入，不为补齐数据启动数小时完整运行。

## 固定条件与执行安排

**源码确认（约束）：**所有 GPU 执行显式固定 batch32768、frontier.segment32768、accepted1048576、output32768。不调整 heap/hash/capacity/launch。同一GPU1 UUID、同一冻结Java与源快照。正式性能配对必须同一sm_60/O3/C++17及PTXAS等级；SO只在是否包含观测及开关上不同。

**实验确认（实际偏离性能配对条件）：**正常O3构建超时后，成功构建的新增原型使用PTXAS O0。它只用于有界正确性/字段诊断，不能与冻结O3基线计算性能差异；同一diagnostic SO的off/on/off也仅做初步扰动观察，未达到正式低开销校准门槛。实际只执行records/wrappers三层及MCno四层，没有16～18层重跑，没有Batch/容量搜索。

**合理假设（实验安排）：**先JNI加载和tiny smoke，再 baseline/off/on/off 交错；做多轮配对时分别报告进程初始化、首层预热、逐层、JNI窗口、fused event与回收时间。实验令牌指定新目录，每个log记录argv、环境、SHA、device与超时。CPU已有任务记录在环境中，不终止它；短窗抖动大时不计算严格加速比。

**合理假设（采样校准）：**phase0先验证source0；随后可用独立采样phase轮转覆盖其他lane，四个实验参数不变。报告样本source数、候选覆盖数与分布区间，不能按1/128机械扩展精确总量。

**源码确认（解释规则）：**CUDA event为stream区间，可能含提交间隙；周期为选中lane经过的调度周期；计数是执行量；Native wall包含host与同步。不得将三者相加，也不得把on/off诊断的差异当成优化收益。只有真实同负载证据稳定支持某一区域主导，才讨论单点优化。
