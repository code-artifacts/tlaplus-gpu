# GPU语义指纹游标续扫：实现与有界验证

日期：2026-11-19。本轮在用户中断后停止，不再启动实验。生产JAR/SO未替换，未commit/push。

证据目录：`/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl`，以下记为E。已有修改、暂存区和HEAD的初始记录在`E/before/`；本轮相对当前工作树的独立源码diff在`E/candidate/source.diff`，不能用相对HEAD的全部diff冒充本轮改动。

## 实现

**源码确认：**生产源码仅修改 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu` 中的指纹遍历及直接辅助函数：

| 自由函数、当前行范围 | 行为 |
|---|---|
| `semanticFunctionNext:1877–1917` | 显式域每轮扫描一次，选严格大于上一语义键的最小项；键引用携带原permutation，以选中的物理下标读取对应值 |
| `semanticRecordNext:1919–1950` | 游标保存上一字段token，按原token规则完整扫描一次；字段ID与对应值保持配对，不建排序数组或token缓存 |
| `semanticValueFingerprint:2159–2252` | 单FP及独立digest遍历使用续扫；保留原编码和累加顺序 |
| `semanticValueFingerprintPair:2279–2353` | FP64和digest共享遍历接入独立局部游标，分别保持两个输出 |
| `normalizedValue64:5442–5503` | 记录、显式域函数接入续扫；tuple和区间域仍按ordinal直接定位 |

**源码确认：**每个递归容器重新初始化局部游标，父层变量在递归期间保留。没有按n分配数组，单层增加O(1)线程私有状态，活跃嵌套深度D对应O(D)状态。重复语义键/字段token会耗尽严格递增选择并返回false；缺失token、compare失败、depth失败继续传播。失败返回后的部分哈希没有作为有效输出使用。

**源码确认：**旧`semanticFunctionPair`、`semanticRecordPair`排名接口、`semanticCompare`、`semanticSetNext`、集合基数去重、canonical代表选择及Visited匹配/发布逻辑不变。`E/source-protection.json`确认除三个指纹walker和两个新helper外代码一致，其余已有文件、HEAD和index不变。

**源码确认：**独立单FP仍有调用者：`semanticCanonicalFingerprint`在digest指针为空时调用它；`semanticSnapshotIsolationCached:6096–6110`分别调用单FP及独立digest。因此本轮一并覆盖该walker，而不只优化共享pair。VIEW进入共享pair的调用也可受益，但本轮未做完整VIEW模型回归。

## 正确性与操作计数

**实验确认：**夹具由冻结基线与候选的实际函数提取、放入两个namespace；仅测试副本增加槽位、compare、token计数，生产源码无计数器。没有降低PTXAS优化等级。生成器、夹具及记录位于：

- `/root/tlaplus-gpu/tools/gpu_profile/fingerprint_cursor_experiment.py`
- `/root/tlaplus-gpu/tools/gpu_profile/FingerprintCursorFixture.cu`
- `/root/tlaplus-gpu/tools/gpu_profile/FingerprintCursorAdapter.cuh`
- `E/semantic-fixture.cuh`、`E/revised-fixture/fixture-source/`及各`command.json`、`result.json`、`run.log`

**实验确认：**修订夹具共84组输入。主机完成1008次值输出对比、152次顺序对比；P100完成996次值输出对比、152次顺序对比。成功值分别核对FP64和digest、单FP、独立digest、normalized64，以及canonical pair/单FP；失败输入核对接受/拒绝状态。顺序对比核对每项的物理键引用、虚拟键值、键/值permutation及对应值引用，不只核对最终摘要。

**实验确认：**覆盖乱序、空/单项、24组固定种子置乱、nested record/function/set、model keys及两种置换、重复语义键、重复字段/不同ID的同token、缺失token、非法kind、比较失败、child失败、depth入口及嵌套边界。normalized64与FP64+digest在各自模式内比较，没有要求两模式输出相等。

**实验确认：**固定32项、标量键、无嵌套容器的实际计数如下；完整pair及normalized64的计数均相同，见`E/revised-fixture/fixture-count-run/run.log`中的`WALK_SCAN`。

| 容器 | 基线槽位 | 续扫槽位 | 基线compare | 续扫compare | 基线字段token查询 | 续扫字段token查询 |
|---|---:|---:|---:|---:|---:|---:|
| Record32 | 16896 | 1024 | 0 | 0 | 16896 | 1024 |
| ExplicitFunction32 | 16896 | 1024 | 26784 | 1488 | 0 | 0 |

**源码确认（理论）：**有效n项容器的完整条目选择从`n²(n+1)/2`次槽位访问降为`n²`，即该项操作量O(n³)→O(n²)。这不表示递归语义比较、集合去重、整个指纹或模型检测总成本都成为O(n²)。嵌套key的compare仍可能调用未改动的排名接口。

## 指纹设备耗时

**实验确认：**使用同一O3夹具、关闭所有计数hook、预热后AB/BA/AB三对；每个event包含8次launch，每次128个相同合成值。以下为三个event的中位数，单位ms；不包含Next、Visited、JNI传输或CPU性质检查。

| 合成值与模式 | 基线 | 续扫 | 基线/续扫 |
|---|---:|---:|---:|
| Record32，FP64+digest | 155.985 | 13.353 | 11.68 |
| Record32，normalized64 | 156.337 | 13.423 | 11.65 |
| Function32，FP64+digest | 176.244 | 15.728 | 11.21 |
| Function32，normalized64 | 273.199 | 21.249 | 12.86 |

**尚未确认：**这些是固定32项合成容器的组件设备收益，不能称MCno或深层BFS加速。所有原始样本均保留于`E/revised-fixture/fixture-timing-run/run.log`，汇总于`E/cursor-results.json`。

## 资源、失败与未完成项

**实验确认：**O3夹具的`fingerprintKernel`为255 registers、1456B静态入口栈帧；递归总栈无法静态确定。夹具函数资源为：pair基线/候选栈帧1456/984B、spill stores 556/452B、spill loads 588/452B；normalized64为1392/920B、556/452B、576/452B。它们是夹具编译上下文的数据，不能代替完整TLC融合kernel资源，也不能把spill报告理解为运行中实际传输字节。

**实验确认：**第一轮GPU夹具在130层人工嵌套输入出现illegal memory access，此前常规对比均通过。固定stack为98304B，未扩大。主机130层拒绝测试通过；修订GPU保留了depth=129直接拒绝及depth=128的嵌套错误传播测试，跳过130层实际递归。原失败日志在`E/fixture-count-run/run.log`，不能记为通过。

**合理假设：**130层错误与固定设备栈不足有关，但精确根因未证实。修订夹具NOT_RUN文本中的栈原因是解释标签，不能替代诊断结论。memcheck在120秒预算超时，没有生成有效错误定位；racecheck/initcheck/synccheck本轮`NOT_RUN`，没有沿用历史PASS。

**实验确认：**完整候选SO首次O3构建在1200.116秒超时，未降到O0。之后发现同一基线历史成功构建实际耗时1471.797秒，记录于`/data/tmp/nano-medium-next-20261116/candidate128/manifest.json`。据此另立2100秒补充预算，见`E/calibrated-build-plan.json`；补充构建在用户中断后停止，尚无候选SO，不能宣称完整编译通过。原始超时和补充日志均保留。

**实验确认：**当前MCno CPU前8层已完成，累计候选6978、不同状态3367；两项invariants及deadlock检查在有界范围内未报错。现有O3基线GPU仅完成前7层完整accepted值dump，第8层在保持默认heap容量时出现`status=5, accepted=1785`；失败在基线，不能归因于游标。未调heap补测。证据在`E/model/{cpu-counts,cpu-values,baseline-values}/`。

**尚未确认 / NOT_RUN：**候选MCno运行、同配置端到端配对、前缀逐层候选/不同状态和性质检查的基线-候选一致性、真实MCno值独立指纹阶段测量、完整候选kernel资源及候选显存峰值均未完成。对应driver `/root/tlaplus-gpu/tools/gpu_profile/GpuCursorIdentityProbe.java`已编译准备，但未运行，不能填写实测结果。

**结论：**游标实现及操作量目标已由真实函数的主机/GPU组件测试确认；完整项目构建、模型级验收和端到端性能仍未通过。当前改动保留供继续验证，生产库没有更新。
