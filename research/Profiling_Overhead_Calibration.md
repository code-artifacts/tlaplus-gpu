# 测量扰动校准

日期：2026-11-17。新报告；`E=/data/tmp/tlc-profile-qualification-20261117.2l76hhi1`。完整正式校准由构建与正确性门槛控制，最终状态在末尾和决策报告中列出。

## 事前门槛

**日志确认：**开始完整构建和GPU验证前已保存 `E/qualification-plan.json` 和本阶段资格修正报告。固定四参数32768 / 32768 / 1048576 / 32768；不调heap、visited、launch或模型规模。正式对照为同一冻结源码/工具链/O3的宏0、宏1运行off、count、cycles；每模式独立进程预热一次，三轮交错配对，共最多16个进程，每进程180秒。首descriptor和初始化单列。

**合理假设（预定义验收标准）：**稳定窗口fused CUDA event至少100ms、Native至少1s；基线range/median不超过10%；各模式相对匹配基线的fused与Native中位额外成本均不超过5%，任一pair不超过10%；完整正确性同时通过。没有足够窗口/重复则为无法判定，不扩大模型凑样本。此门槛只授予受测窗口的资格，不是深层泛化证明。

## 实际已有的组件观察

**实验确认：**`E/component-recovery-audit.json` 保存未带Sanitizer/Nsight的单次fixture观测，下面只展示phase0。它们不是预热后的交错配对，不作为正式扰动百分比，也不能替代Native/JNI数据。

| 模式 / descriptor(source数) | 统计copy event ms | host emit ms |
|---|---:|---:|
| count / 1 (32768) | 0.054656 | 112.572621 |
| count / 2 (129) | 0.013760 | 0.671945 |
| count / 3 (1) | 0.007136 | 0.345276 |
| cycles / 1 (32768) | 0.026912 | 54.883021 |
| cycles / 2 (129) | 0.005056 | 0.436987 |
| cycles / 3 (1) | 0.009088 | 0.218843 |

**源码确认：**`/root/tlaplus-gpu/tools/gpu_profile/QualifiedProfileRuntime.cuh`，`reset:73–86`、`enqueue:88–98`、`emit:106–144` 分别记录reset enqueue host纳秒、copy enqueue host纳秒、同stream copy event毫秒、完整样本格式化输出host纳秒。emit的host数值含coverage校验与大量fprintf，但计时终点在最后一行`QUALIFIED_RECOVERY`格式化输出之前，不含该行自身的全部I/O成本。Native wall将包含它；不能把所列host_emit当作全部观测成本。组件没有JNI，Native/JNI wall为`NOT_RUN`。

**实验确认：**完整32768-source窗口有256个采样record，copy为221184 B；device和pinned各预分配442368 B，active flags为512 B静态设备符号。phase127的1-source窗口没有样本但仍copy864 B，按schema明确expected_samples=0。模式off无统计device/pinned分配。复制覆盖按descriptor样本slot，而非一律回收512条。

**合理假设：**约55–113ms的首descriptor host输出提示详细样本序列化可能是可见成本，需要在完整Native账本中验证；该范围来自不同mode单次运行，既不是模式差异的可靠估计，也不是生产深层瓶颈证据。后续如需改成紧凑聚合，应单独冻结新版本重新验收，不能悄悄改变当前已编译header。

**日志确认：**组件PTXAS资源为22 registers、864 B shared、0 stack frame、0 spill（`E/component/build/run.log`）。它仅包含小fixture，不能推导完整融合kernel的寄存器、occupancy、动态栈或spill；完整资源需对应完整O3日志/产物，缺失项不能填零。

## 正确的时间账本

**源码确认：**生产已有`FusedTimer`位于 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`，`gpuSegmentProcessInput:10105–10190`：event包住原融合launch循环，end在deadlock/控制收集/统计copy之前。event按descriptor创建是原有测量实现，所有正式对照必须一致开启并另行披露，不能称所有event都已移到初始化。新统计copy事件独立预分配，不改变此原有路径。

**合理假设（后续正式账本）：**报告fused event、原Native/JNI wall、统计reset/enqueue/emit和copy event、进程/层wall及资源；Native包含kernel、控制、打包、等待和输出，不是kernel秒数。copy event在原fence前，已进入该fence等待与Native；不能与Native相加。lane owner cycles互斥分类，但包含调度/等待/观测且样本有偏，不得换算Kernel wall比例。remainder包含Next/构造/staging等，不能改名为纯Next。

**尚未确认：**正式四模式交错配对、Native/JNI wall、稳定窗口、完整资源使用与低扰动门槛尚无可用通过证据。Nsight和Sanitizer只验证API/正确性，不加入性能配对表。没有执行固定比例放大sample，也没有将历史深层Native占比外推成分项比例。

## 最终判定

**实验确认：**正式完整profile O3构建在1200.027504秒预算后终止，无可加载产物；因此compile-off、runtime-off、count-only、稀疏cycles的正式矩阵、预热和三轮配对均为`NOT_RUN`。没有从组件进程wall减去或比出伪JNI开销，没有把PTXAS时间算进模型检测时间。

**尚未确认：**测量扰动是否≤5%/单对≤10%无法判定，低扰动资格未通过验收流程；不能称测量已经失败于某个已测百分比。当前缺可比较的完整O3产物、对应的全路径正确性及足够稳定窗口样本。组件回收同步问题修正不会自动补齐这些条件。

**源码确认：**当前申请字数按owner记录，申请次数只有样本总数，尚无按owner次数。该字段缺口应在后续独立版本补齐并重新冻结/验收；本轮没有把它写成已完成观测。
