# 测量埋点正确性门槛

日期：2026-11-16。本文件先列验收设计，末尾逐项记录已执行范围；只有标明PASS的有界项目已经验证，不代表整个测量体系通过。

| 检查 | 验证方法 | 判据 / 限制 |
|---|---|---|
| 完整候选多重集 | 对每具体source/action收集所有target值与重复次数；CPU TLC独立枚举 | 覆盖/重复次数精确一致。accepted dump不够 |
| FP64 | 每记录native FP与CPU具体状态/VIEW的FP比较 | 同FP polynomial/变量顺序；不得默用helper的FP80替代历史FP7 |
| digest | 基线/off/on对相同语义值逐条比较数值 | 不用accepted数量代替，不把digest命中当相等证明 |
| accepted | 比较完整值集合、层数及累计计数 | 不只distinct |
| stable ID | 每次执行内state身份↔ID双向唯一、正值、跨层稳定、已发布键完整 | 并发分配具体编号可变；跨运行按状态对应，不要求整数ID顺序相同 |
| duplicate/new | 每历史未见身份只一次new，其余existing；逐source分类对齐 | 插入获胜的重复occurrence可变 |
| 失败分支/异常 | 有效早停、非法IR/不支持值、性质违反、fail-stop | 不能通过改小heap/capacity制造本阶段禁止的参数实验 |
| 性质 | 原模型不变量、deadlock、动作/时序性质（如原配置存在） | 有界前缀不能证明完整模型时序性质 |
| Sanitizer | memcheck/full leak、initcheck、shared使用另做racecheck/synccheck | 工具非零或缺marker不能PASS；零错误不能证明全局发布协议正确 |
| 观测完整性 | selected source ordinal无重复/越界，完成标记、计数和timer关闭行为、容量边界 | 被采source counts不能冒充全量 |
| 资源扰动 | ptxas registers/stack/spill/shared、samebinary off/on、compile0 baseline | off仍可能付共享资源/GPR代价，必须区分 |

以上为**合理假设（验收设计）**，实施时逐项给PASS/FAIL/NOT_RUN，保留原始输出和具体缺失条件。

## 可复用入口及限制

- **源码确认：**`tools/GpuCurrentFrontierOracle.java:119–154` 输出完整accepted值，但明确不能验证previsited候选。适合小模型/off/on初筛。
- **源码确认：**`tools/GpuSharedCandidateOracle.java:94–164` 和 `GpuRepairTraceFp64.java:17–55` 可验证完整候选/CPU FP，但硬编码FP80、部分对称/单segment假设需要单独适配，不能直接跑历史wrapper。
- **源码确认：**`tools/build_shared_trace.py:27–94` 记录roots/heap/FP/digest/ID/inserted，诊断还加全局原子及拷贝，不能用于低扰动性能数据；记录格式缺visited页历史。
- **源码确认：**`tools/GpuSharedFingerprintReplay.cu:94–124` 为Identity fixture数值parity入口，不是完整Next验收。
- **源码确认：**`tools/GpuRecursiveEdgeAudit.java:39–145` 对VIEW模型验证逐source完整后继、CPU VIEW FP和ID双射；不适用于无VIEW MCno直接套用。可在隔离Java overlay使用，作为单独正确性执行而非性能执行。
- **源码确认：**历史 `tools/run_four_model_current.py:28–44` 等wrapper带65536/其他身份或容量参数，禁止原样复跑。

## 发布区间保护

**源码确认（审查边界）：**`GPUCheckedTla.cu` 的 `semanticFindOrInsertFingerprintLayout:5200–5230` 中，从成功CAS认领到正ID publish之间保留原文本；采样观测只在既有if/else之后使用`id`返回值，不添加table读写、同步或identity比较。对shared统计使用独占lane，避免引入block barrier。

**合理假设：**采样改变调度，故RESERVED观测分布及具体ID编号可能变化；正确性验收要求语义/映射不变，性能结果还需低扰动门槛。只通过编译/数量比较不足以发布测量库替换生产。未完成完整候选/FP/digest验收时，产物保留为实验原型。

## 实际执行矩阵

以下结果均为**实验确认**，证据前缀 `/data/tmp/tlc-focused-profile-20261116.WClXSj/`；正常O3新产物没有构建完成，诊断版本为PTXAS O0，不能外推性能。

| 检查 | 状态 | 实际范围与证据 |
|---|---|---|
| 转换锚点/发布区/原launch与allocator表达式/默认关/宏0静态投影 | PASS | `tools/gpu_profile/test_focused_profile.py` 五项；输出保存到 `host-transform-tests.json` |
| accepted完整值：records三层 | PASS | `runs/cpu-records`、`baseline-records`、`diagnostic-{off1,on1,off2}`、`trace-{off,on}`；每层文件hash一致 |
| accepted完整值：wrappers三层 | PASS | `cpu-wrappers` 对 `trace-wrappers-{off,on}` |
| accepted完整值：MCno四层 | PASS | `cpu-mcno4` 对 `baseline-mcno4`、`diagnostic-mcno4`；不等于完整模型通过 |
| 全候选多重集、数值FP80、target-state↔ID双射、new/existing | PASS（有界） | records与wrappers的trace off/on共四次oracle；4候选/4new及7候选/2new/5existing，逐source完整值核对 |
| digest跨off/on逐状态一致 | PASS（有界） | 四次oracle的 `digests.tsv`，两组配对SHA相同；不是独立CPU digest证明 |
| 原配置不变量拒绝 | PASS（预期失败） | `cpu-failure` 和 `diagnostic-failure` 均exit1，异常明确指向不变量；非正常完成 |
| memcheck / full leak | PASS（有界） | `diagnostic-memcheck` exit0、0 errors、0 bytes leaked；另有baseline memcheck |
| initcheck | PASS（有界） | `diagnostic-initcheck` exit0、0 errors |
| racecheck | PASS（有界） | `diagnostic-racecheck` exit0、0 hazards/0 errors/0 warnings |
| synccheck | PASS（有界） | `diagnostic-synccheck` exit0、0 errors |
| 编译宏0的设备运行 | NOT_RUN | O3 compile0在900秒构建预算超时；非空白token静态等同不是运行证明 |
| baseline O3的完整候选/FP/digest trace | NOT_RUN | O3 trace构建超时；目前仅诊断O0 trace |
| VIEW/SYMMETRY/动作/时序性质全trace | NOT_RUN | 当前oracle主动拒绝VIEW/SYMMETRY/时序配置，未提供对应oracle与fixture覆盖 |
| 全部source初始ID、action标签、visited页发布完整性 | NOT_RUN | 当前记录覆盖target映射和逐source所有action的合并多重集，不含这些额外证据 |
| fail-stop/retry/commit/CSR故障矩阵 | NOT_RUN | 不变量拒绝不替代故障矩阵；未通过改变heap/capacity制造故障 |
| 正向GGpuRecursiveValues的CPU/GPU parity | NOT_RUN | `cpu-recursive`仅完成CPU参考，不把反例测试当正向GPU通过 |
| phase轮转/深层窗口/资源差值与低扰动校准 | NOT_RUN | 只有phase0、tiny off/on/off和诊断资源输出；无16～18层可重放输入 |
| 无额外同步影响 | 未通过 | 首次统计cudaMalloc及同步D2H可能隐式串行化；必须重新设计回收路径后再验收 |

**实验确认（已保留的失败记录）：**最初 `runs/cpu`、`baseline` 缺gson，后修复runner依赖；`cpu-valid` 的DynamicCollections在CPU参考失败，不计GPU通过。`diagnostic-memcheck` 与 `trace-wrappers-off` 短暂并行，不使用其时间做扰动比较。所有原始日志不删除、不改写。

**源码确认（结构化复核）：**`/root/tlaplus-gpu/tools/gpu_profile/finalize_focused_profile.py` 核对oracle退出码/marker/digest实文件hash、两组off/on摘要、Sanitizer零错误marker、预期拒绝异常，写 `acceptance-summary.json`；不存在结果就保留NOT_RUN，不能从缺少样本推断零工作。

**尚未确认（最终门槛）：**本轮通过项只支持“有界诊断原型未观察到语义差异”。低开销、无额外同步影响与深层成本归因尚未通过；不替换生产库，不进入Identity/Next/Visited优化。
