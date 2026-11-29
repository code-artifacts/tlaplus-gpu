# 下一阶段性能决策

日期：2026-11-17。证据根目录 `/data/tmp/tlc-profile-qualification-20261117.2l76hhi1`（下文E）。本报告为本阶段新建；历史报告与实验保持只读。

**尚未确认：当前仍不能判定深层Identity、Next/IR、Visited谁主导。决策是继续测量准备，尚不允许进入任何单一机制优化。**本轮实际完成隔离回收修正和有界组件验证，但没有获得完整O3测量工具资格。

## 六项答复

| 问题 | 本轮结论 | 证据与边界 |
|---|---|---|
| 同步路径修正是否通过？ | 源码确认 + 实验确认：组件范围通过；完整TLC集成运行NOT_RUN | init预分配device+pinned；同compute stream排copy、原成功fence后host处理；三窗口API相关ID/stream/完成时间核对通过，未新增统计同步API |
| 同优化等级编译与正确性是否通过？ | 实验确认：完整O3构建超时，整体未通过 | 宏1在1200.027504秒终止，exit255、无SO；宏0/trace及全路径oracle按事前规则NOT_RUN；组件O3和7静态测试/8run通过不替代完整库 |
| 测量扰动达到门槛？ | 尚未确认 | 已预定义中位≤5%/单对≤10%、稳定窗口及重复预算；正式四模式配对NOT_RUN，无可报告的扰动百分比 |
| 有深层代表性输入？ | 实验确认：存在复杂值trace线索；尚未确认：没有当前MCno原深层重放输入 | 原18层run只有日志与空状态文件；另一个对称模型旧trace与当前配置不同，缺visited物理历史 |
| 能判断三个区域主导者？ | 尚未确认，不能 | 缺正式O3全路径正确性、低扰动资格，以及当前来源明确、可重放的深层输入和分项工作量/时间样本 |
| 允许进入单一机制优化？ | 尚未确认，当前门槛未满足 | 不先指定Identity或Visited；继续解决工具资格与输入证明 |

## 本轮证据推进

**实验确认：**重新核对691份源码及生产JAR/SO哈希，与上一轮冻结状态相符；根目录生产仍非当前源码ABI。HEAD `db20d2720bd9376c3024454b01f7d8b3749b713d`、`clean-master`及用户原diff/index保留。当前完整实验不加载旧生产库来替代新工具。生产/隔离哈希表见 `Profiling_Qualification_Fix.md`，机器证据在 `before/manifest.json`。

**源码确认：**仅新增 `/root/tlaplus-gpu/tools/gpu_profile/` 下本轮工具与E内源码副本；`qualify_focused_profile.py transform:152–169` 将统计enqueue放到原fence前；`QualifiedProfileRuntime.cuh initialize:40–71/reset:73–86/enqueue:88–98/emit:106–144` 明确初始化、复用和host读时机。原claim→publish逐字不变，算法、FP/digest、IR、Visited布局与稳定ID语义未改。新增统计device/pinned各442368 B，正式fixed参数及容量不变。

**实验确认：**组件O3、count→cycles及off/phase127覆盖、四项Sanitizer和Nsight顺序验证通过。组件source32768时256样本，copy221184 B；单次host输出55–113ms提示仍需核实日志成本。该值不是深层瓶颈，也不是合格扰动比例。组件不含真实TLA Next/身份/visited表。

**日志确认：**完整编译的cicc在10.048–131.127秒采样出现，PTXAS在141.219–1200.009秒采样出现，观测峰值RSS4,322,332 KiB；这是编译器阶段定位。不能据此归因运行时，更不能证明测量埋点是唯一编译困难：上一轮宏0也未在其预算内完成。没有额外预算重试或O0替代。

**实验确认：**旧对称深层trace共5,108,243,440 B、header合计1,755,256候选；本轮只对15候选/30值做有界结构检查，heap读45,736 B，找到arity17–23的Set和深度5的嵌套。仅说明代理来源可进一步验证，不是当前MCno数据分布，更无visited槽位/页/nextID快照。详情见 `Deep_Workload_Readiness.md`。

## 后续顺序与停止门槛

以下为**合理假设（后续工作计划，未在本轮实施）**，仍保持四个固定参数，不涉及算法优化：

1. 先用本轮编译阶段证据制定明确的新构建预算，定位PTXAS编译成本并保证超时前中间文件保存；不得盲目延长、降到O0或更改算法。若缩小埋点/日志实现，则冻结新版本，不能继续沿用本轮header通过声明。
2. 补齐当前尚缺的按owner分配次数（目前只有按owner字数），冻结新schema/source并重做组件验收；获得同冻结source、同工具链/优化等级/flags的宏0与宏1完整产物，核实实际加载maps/哈希；运行off/count/cycles完整候选、数值FP、digest一致性、ID映射/new-existing、性质拒绝和四项Sanitizer。任一失败停止性能归因。
3. 在有界模型和MCno前缀按事前预热/交错配对预算校准fused event、Native/JNI、统计回收、日志输出及完整kernel资源。小样本/短窗口不达门槛就写无法判定，不扩大模型或参数。
4. 工具合格后再验证少量旧复杂值的CPU重建/重编码代理，明确与MCno差异及缺失的visited历史；若需真正深层归因，后续仅在另行安排的完整运行中采集最小完整层边界快照。本轮不实施采集或启动数小时运行。
5. 仅在当前来源明确的代表性输入上得到可重复证据后，才选择一个机制优化；相应完整值与身份/ID oracle必须继续通过。

## 正确性边界

**源码确认：**观测会改变shared/GPR、warp执行和RESERVED竞争，即使没有额外barrier仍有扰动。remainder包含Next、构造与staging，不能称纯Next；owner lane cycles不能转成kernel wall比例；sample没有按128机械放大。低表负载率或浅层零冲突不排除Visited问题。

**尚未确认：**header跨resident/并发frontier复用和cuda错误恢复未验收；本轮release后的device符号未清空，限于segmented初始化重写的受控生命周期。没有把component Sanitizer推广成发布协议证明。身份命中仍不得直接解释成完整TLA值相等。

## 复核入口

**日志确认：**所有实际命令/预算/退出码/hash均在E。常用复核文件：

- `profile/build/{command,result}.json`、`run.log`、`compiler-processes.json`：失败正式O3构建。
- `host-tests.json`、`component-summary.json`：静态与组件正确性。
- `component/runs/*/{command,result}.json`、`run.log`：原始运行和Sanitizer；组件artifact.json给可执行文件/header哈希。
- `component/api-trace/capture.nsys-rep`、`capture.sqlite`、`component-recovery-audit.json`：copy/fence顺序与原始API。
- `trace-inventory.json`、`deep-proxy-structure.json`：离线深层输入审计。
- `qualification-result.json`：最终门槛、NOT_RUN、工具/报告/证据哈希及保护结果。
- `final-report-integrity.json`：报告最后一次口径澄清后的五报告哈希，覆盖资格结果生成时较早的report_hashes；原资格结果与日志不覆写。

**实验确认：**没有commit/push，没有覆盖生产JAR/SO、历史日志或报告，没有改变四参数/heap/visited/launch，没有终止其他任务。构建预算只终止本次owned进程组；最终保护核对见 `protection.json`。
