# normalized64 实验身份：方案与执行提示词

日期：2026-11-12。本文是待实施方案，不是测试通过记录。
核对起点为 HEAD `db20d2720bd9376c3024454b01f7d8b3749b713d` 加当前未提交的
legacy64 实验修改；执行时必须重新冻结实际工作树，不能只使用 HEAD 表示源码。

## 目标与不变项

将“不同物理表示”转为相同的语义事件序列，再计算一个实验 64 位身份。
本方案不是在集合外添加文本括号以区别区间；集合 `{1,2}` 和区间 `1..2`
必须转为相同事件序列。事件携带类型、长度和结构边界，避免拼接歧义。

新增显式模式 `tlc.gpu.checked.identity=normalized64`。保留默认 `fp64-digest`，
保留原 `legacy64` 实现及其六项表示一致性失败记录，避免把新算法误称为旧算法。

保留分层展开、GPU Next、semantic visited、stable ID 分配与发布、性质检查、
deadlock、JNI/CSR、fail-stop 和层提交接口。顺序仍是
check/drain → native commit → Java frontier/depth 发布。
现有 visited 中存储 `(normalized64, 0)`；不修改表布局、不删除 digest 数组，
也不宣称显存节约。CPU 不接管 visited，不加入运行中切换、回退、扩容或回滚。

首版验收对象为原 `MultiPaxos_MCno.cfg`，其两个不变量和 deadlock 保留。
新模式含 SYMMETRY/VIEW 的配置在初始化明确拒绝；默认模式既有支持不变。
本方案不扩展对称轨道算法，也不把新模式数值解释为 TLC FP64。

## 语义事件规则

下面是概念表示，生产代码不生成文本、AST 或完整规范化副本：

| 输入表示 | 统一事件 |
| --- | --- |
| `{1,2}`、`{2,1}`、`1..2` | `SET, count=2, INT(1), INT(2)` |
| 物理成员有重复的等值集合 | 按语义等价去重后，产生同一 SET 序列 |
| `<<2,3>>`、两种等值函数表示 | `FUNCTION, count=2, INT(1), INT(2), INT(2), INT(3)`，按 domain/value 成对发出 |
| record 与等值字符串 domain 函数 | `FUNCTION, count=n, STRING(key), value, ...` |
| 空区间与空枚举集合 | `SET, count=0` |
| 空 tuple、空 record、空 function | 按 TLC 等值关系验证，统一为 `FUNCTION, count=0` |

必须固定并版本化：state/variable 边界、变量顺序、事件 tag、字节序、整数位宽、
字符串长度及字符编码、ModelValue 标识规则、空值规则、hash 初值/更新/收尾。
字符串、整数、布尔、ModelValue 不能只按相同的打印文本编码。
不能用 heap offset、指针、临时对象 ID 或容器物理 tag 作为语义身份。

SET 使用当前语义比较定义排序并去重；FUNCTION 按语义 domain 排序，保持键和值
关联。遇到非法函数形状、冲突 domain 或不支持的值必须明确失败，不能任意挑选值。
不得仅凭子哈希相同判断元素相等，也不能用子哈希排序代替语义排序。
规则必须递归适用于嵌套集合/函数/记录。

当前 CUDA 的 `semanticSetCardinality`、`semanticSetNext`、
`semanticFunctionPair`、`semanticRecordPair` 和 `semanticCompare` 可作为复用起点。
复用前核查实际支持边界和错误返回，特别是跨表示去重和字符串 domain。
现有默认路径已做类似规整，因此新算法不应声称消除了全部排序/比较成本。

以流式方式把事件直接送入一个完整定义的 64 位 hash accumulator，只遍历一次
最终语义序列。可以复用旧 mix64 原语，但应另写完整算法规范；不能只说“加括号”
或把旧 state hash 当成增量接口。主机 oracle 应独立实现规范，而非调用 native。
保持现有深度/尺寸边界；区间展开、计数和字节计算检查溢出。超过已支持边界
明确 fail-stop，不通过降低嵌套上限或增大栈来取得通过。

预期可能节约的是第二路 digest 更新，以及新 accumulator 相对 FP64 更新的成本。
集合排序、比较、IR、性质检查仍存在。默认实现已经共享结构遍历，因此不能宣称
再消除一次完整结构遍历；实际收益必须通过同候选测量与端到端重复实验确认。

## 一次完整验收的含义

“一次性测试通过后投入使用”指：冻结同一最终源码与二进制，按以下顺序完成整个
验收批次。它包含多次独立进程和至少六对性能样本，不是单次成功运行。
任何代码变更都会生成新产物；受影响的测试须重跑，不能借用旧二进制的通过记录。

1. 主机协议/oracle 与配置拒绝：完整语义事件记录精确比较，类型/边界无歧义；
   未知模式、SYMMETRY/VIEW、不支持后端、重复配置拒绝，运行期间模式冻结。
2. 表示一致性：原 9 对断言全保留，原失败的 6 对必须全 PASS；扩展空容器、
   多层嵌套、负数/边界、Unicode、函数域顺序、集合重复成员和区间边界。
   由 TLC equality 和独立规范化内容同时确认 fixture；不得只比较哈希。
3. 生产设备路径：两种 roots 宽度、Init/Next/source/self-loop/stuttering/
   diagnostic 使用同一新模式；零键不映射、重复键身份稳定，保留强制碰撞误合并测试。
4. MultiPaxos 原 MCno：独立 CPU oracle 与 GPU 逐层运行到当前已支持且资源预检
   通过的 1–12 层；完整候选多重集、动作、具体源/目标、canonical 语义值、
   permutation、accepted 语义集合及运行内 stable ID 对应关系精确比较。
   不要求两次独立运行分配相同 ID 数字；要求各自稳定且一对一对应其身份。
   首版无 SYMMETRY，permutation 应为恒等。trace 的数值 oracle 也须区分模式。
5. 性质、容量与提交失败：GPU/CPU 性质违反含已 visited 目标，accepted/heap/
   frontier/visited 容量，commit 前后故障，FAILED 后 step/drain 拒绝，空终止层，
   真实 GPU 标签异步 CSR 正常及 consumer 故障。默认模式原 FP64 oracle 不变。
6. 最终二进制定向 Compute Sanitizer：memcheck 覆盖嵌套值、生产 Next 和真实 CSR
   正常/失败；initcheck 覆盖 digest/ring 初始化。并发修改发生时再按风险选择
   racecheck/synccheck，明确未测项。清理前 consumer 停止，不能超时当成功。
7. 性能：同一最终 JAR/.so 分别选择默认与 normalized64；固定实际 effective stack、
   visited、所有池、模型、JVM、设备与检查范围。至少六对预定 AB/BA 平衡交错，
   每次独立进程；普通样本关闭 trace、排序、Sanitizer 和详细观测。逐层/进程 wall
   与独立归因实验中的 fused event 分开报告。报告全部样本、中位数、范围、配对
   差值及不确定性，不删慢样本，不把嵌套计时相加。

每阶段失败停止扩大工作负载；先定位最小问题，不降低断言、不更改模型性质，
也不提高诊断/资源上限后直接重试。资源门槛阻断时标为 NOT_VALIDATED。

## 使用决定

- 有任一必需项 FAIL/NOT_VALIDATED：保持实验，不提供生产启用许可。
- 正确性通过但无稳定端到端收益：保持实验，记录未达性能目标。
- 全部必需项 PASS 且有稳定端到端收益：交付指向冻结隔离产物的显式启用脚本，
  仅用于验收范围内的 MCno 有界任务；默认仍为 fp64-digest，生产 JAR/.so 不覆盖。
- 有限验收不解除完整 MultiPaxos NO-GO。完整运行、其他配置或更深值结构另需准入。

单路 64 位身份仍会发生碰撞误合并。表示一致性修复不能消除该风险，测试通过也
不保证从未丢状态。若应用要求维持默认双摘要的碰撞防护，本模式不满足该要求。

## 可直接交给编码代理的提示词

```text
在 /root/tlaplus-gpu 当前工作树实现并验证实验身份模式 normalized64。
请实际修改、隔离构建、测试和测量；保持现有 unified checked 架构不变。

先读适用 AGENTS.md，使用 tla-repo-navigator、tla-performance-profiling、
tla-model-validation，并阅读：
docs/performance/Unified_GPU_Legacy64_Identity_Experiment.md
docs/performance/Unified_GPU_Normalized64_Implementation_Plan.md
以及上述报告的 status.json、原始表示失败记录和当前生产调用路径。
冻结实际 HEAD、dirty diff、新增源码、模型、JAR/.so、依赖、工具与设备哈希。
保留全部 dirty/untracked 工作，不覆盖生产 JAR/.so，不提交 Git。

实现：
1. 新增 tlc.gpu.checked.identity=normalized64；默认 fp64-digest 不变。
   保留 legacy64 原算法和失败断言；未知值拒绝。首版只验收原 MCno 配置，
   SYMMETRY/VIEW 及非 checked-auto/unified 组合初始化拒绝。
2. 先定义版本化、无歧义的二进制语义事件及 64 位增量 hash 规范。
   集合/区间统一，集合语义排序并去重；tuple/record/两种 function 统一为
   按语义 domain 排序的函数键值对。类型、长度、嵌套、空容器和变量边界明确。
   不能按物理 tag、指针或 heap offset 区分等值；不能按子哈希判等或去重。
3. 优先复用现有 semantic set/function/record 读取与比较辅助函数，
   流式单次更新新 hash，不分配完整规范化副本、不新建大型全局 workspace。
   保持支持深度、尺寸和失败传播；检查所有长度/区间/计数算术。
4. 两种 checkedStateFingerprint roots 路径统一分派，digest=0。
   保留 semantic visited/stable ID/page 布局和 digest 分配，不使用旧保留键映射。
   覆盖 Init、Next、源查询、自环、stuttering 和诊断，初始化冻结模式。
5. 不改变 GPU Next、性质/deadlock、CSR 所有权、fail-stop 或层提交接口。
   保持 check/drain → native commit → Java 发布。禁止 CPU FPSet 回退、
   动态扩容、回滚、运行中切换；不改 stack/visited/池容量来制造收益。

按顺序验收，失败停止扩大：
6. 独立主机语义事件/hash oracle；保留原默认 FP64 oracle，原 9 对表示断言
   全部保留且必须通过，再覆盖空/重复/嵌套/Unicode/边界等表示。
   保存完整规范化记录与设备输入，不能只比计数或汇总 hash。
7. 验证零 key、连续重复、运行内 stable ID、两种 roots、配置冻结与拒绝；
   强制碰撞必须记录误合并边界，不能称为语义正确或结构精确。
8. 通过上述门槛后，原 MultiPaxos_MCno 配置执行独立 CPU oracle及 GPU 1–12 层
   完整候选多重集、动作、具体源/目标、canonical/permutation、accepted 语义集
   和运行内 ID 对应关系精确差分。先预检诊断/host/device/磁盘预算，不越级。
9. 默认与新模式执行性质负例、已 visited 目标、accepted/heap/frontier/visited
   容量、commit 前后失败、空终止层和真实异步 GPU 标签 CSR 正常/故障回归；
   FAILED 后 step/drain 拒绝，失败层不发布，清理前使用者退出。
10. 针对最终同一二进制跑必要 memcheck/initcheck；按修改风险选择其他工具。
    不沿用历史产物验收、不以超时当成功、不强制同步掩盖问题。
11. 正确性全部通过后，同一最终 JAR/.so 分别选默认和 normalized64，
    至少六对独立进程预定平衡交错性能实验，固定所有配置，关闭详细观测。
    另开同候选/生产 fused event 归因，报告排序比较与 hash 更新成本和观测扰动。
    报告进程/逐层/kernel 的全部样本、中位数、范围、配对差值及不确定性。
    默认已有共享 FP64/digest 遍历，不得重复归功于消除一遍结构遍历。

最终给出 PASS/FAIL/NOT_VALIDATED、命令、退出码、源码/产物哈希和证据目录。
全部必需门槛通过且端到端收益可靠，才生成指向冻结隔离产物的显式启用脚本；
仅准入已验收 MCno 有界范围，默认不变，不覆盖生产库。否则仅保留实验。
不启动完整 MultiPaxos，不声称一次有限验收消除了 64 位碰撞或保证完整模型正确。
```
