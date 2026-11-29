# Unified checked runtime: legacy64 identity experiment

日期：2026-11-11。起点 HEAD：`db20d2720bd9376c3024454b01f7d8b3749b713d`。
证据根目录：`/data/tmp/tlc-legacy64-20261111`；最终产物及正式小型验收位于其 `final` 子目录（下称 E）。

**决定：仅保留显式选择的实验模式，不推广。** 实现、隔离构建和设备实验完成；
旧算法 oracle 通过，但表示一致性门槛 FAIL。9 对 TLC 等值表示中有 6 对得到不同
legacy64 身份。默认模式全部 9 对通过。依照任务的停止规则，未扩大到 MultiPaxos
1–12 层精确差分，也未启动六对性能实验。两项均为 NOT_VALIDATED，不能声称本次
替换获得了性能收益或满足 MultiPaxos 有界验收。

## 起点、保护与构建

适用 AGENTS.md 在仓库及其父目录未发现。采用了 `tla-repo-navigator`、
`tla-performance-profiling` 和 `tla-model-validation` 三个 skill；本任务明确禁止
运行中 fallback，优先于 skill 中通用 fallback 建议。

起点分支为 `clean-master`，不是较早报告中的 e45。起点只有未跟踪的两个根目录
`.so` 和 `tools/__pycache__/`，无已修改的 tracked 源码。没有覆盖生产产物、模型，
没有提交 Git。`E/status.json` 复核所有生产源码与冻结构建输入一致、原模型文件哈希
未变，三个受保护产物的前后哈希相同。

| 对象 | SHA256 |
| --- | --- |
| 原生产 JAR（保留） | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| 原根目录 generic .so（保留） | `4de63f2fb149807a80a85f460f6c6d3328c3c2fab29c27dcbe3fc0453055d0e6` |
| 原根目录 semantic .so（保留） | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| 最终 E/current.jar | `fd730b0b50753679efdddafdba9888f2229e4468b05b737921e3d605d9aa8d85` |
| 最终 E/native/libtlc_gpu_checked_semantic.so | `159e00ffa0077eaadebdd32484929d21cc0aea22be5e02e49fc4f17d1e01eab8` |
| 最终 GPUCheckedTla.cu | `61747dc6afb3d6968064595b2440bf1ccaec9ec98eb4c1b59d19c76e5fbb1003` |
| 新 GpuCheckedIdentity.java | `50d69feefcc0641b05975b97426030c2d3af2277b47be9172aced13185bf1b79` |
| 最终 GpuLegacy64Checks.java | `d1b3730c6a898ae4c38b3d956254b87441c55addf688149a79639798443f7e7e` |

其余逐文件源码、依赖与产物哈希见起点 `baseline.json`、`E/build-manifest.json`、
`E/r3-test-source-hashes.json` 和 `E/delivery-source-hashes.json`。原生产 JAR 的
版本标记不能充当当前源码构建证明。

本次从干净目录编译**全部生产 Java 源码**，1092 个输出 class 与 JAR 中 1092 个
class 逐字节核对一致，没有混入原 JAR class。原 JAR 只提供非 class 资源，另外
补入源码树资源。这不是一次官方完整发行版构建：没有运行 Ant 的完整发行流程，
JAR 用 `-cp` 运行，依赖为显式外部 JAR。正式运行 classpath 为新 test-classes-3、
新 current.jar、JUnit 4.12、Hamcrest 1.3、Gson 2.8.6；未加载旧生产 class overlay。

Java 命令：JDK12 `javac --release 11 -encoding UTF-8 -g`，编译依赖为当前 lib 下
全部 JAR，具体列表及哈希已保存。native：CUDA 12.4
`nvcc -O3 -lineinfo -std=c++17 -Xptxas=-v -shared -Xcompiler -fPIC`，JDK12 JNI
头文件。未另改调用边界或导入后续 noinline 架构。nvcc 默认生成 sm52/PTX，P100
可能执行 JIT；日志完整保留，不能将静态报告当作动态栈上界。最终非 VIEW resident
kernel 的 ptxas 报告为 62864 B frame、255 registers、276 B spill stores、372 B
spill loads；本轮没有将其解释为性能证据。

设备：物理 GPU1 Tesla P100-PCIE-16GB，Pascal CC 6.0，UUID
`GPU-6f261a03-be26-9ada-9586-97a95176ce4d`，driver 550.54.15，CUDA/Compute Sanitizer
12.4。`CUDA_VISIBLE_DEVICES=1`。GPU0 已有 Python 进程约 1910 MiB，不触碰。
`device/run.log` 保存两卡完整信息。正式 oracle 进程的 `/proc/self/maps` 和 Java
CodeSource 确认加载的是上述隔离产物。

## 最小实现及身份边界

新增属性：`tlc.gpu.checked.identity`，默认/显式默认值为 `fp64-digest`；实验值为
`legacy64`，其他值（包括拼写错误和空串）明确拒绝。legacy64 要求
`checked-auto/unified`；legacy-fast、host、含 SYMMETRY 或 VIEW 的配置初始化拒绝。
没有删改 MultiPaxos_MCno.cfg，其 TypeOK、Linearizability、deadlock 配置保留。
MCno 的配置选择通过，但不等于其 GPU 探索已通过。

模式捕获于 execution plan，复制到 descriptor，native 初始化后、任何 Init 装载
前一次性配置。native 检查配置次数、是否已开始装载、permutation count 和 VIEW；
拒绝重新配置。释放时恢复默认。生产内核不读取 Java property；实验中修改 Java
property 后输出仍为原模式，再次 JNI 配置被拒绝。

两个生产入口 `checkedStateFingerprint` 与 `checkedStateFingerprint32` 在 legacy64
分支直接调用未改动的旧 `gpuTlaStateFingerprint` / 32-bit roots 等价函数，并保持
digest 为零。`dSemanticEnabled` 继续为真，find/insert 继续使用 semantic visited
的 key/digest/ID 页和原 stable ID reserved/publish 协议。没有调用旧表的 XOR/保留
键映射：零 primary 是合法 key，不会变成 1，空槽仍由 ID 状态表示。

源码检查确认 Init 装载、GPU Init append、Next target、source lookup、自环及
synthetic stuttering 均经过这两个入口。新增 active-identity 诊断调用相同生产分派，
两种 roots 宽度输出相同。原 `semanticValidationFingerprints` 仍只调用 canonical
数值 oracle；原数值断言一字未改，不能把旧算法输出拿去替代 TLC FP64 期望值。
原 `fingerprintState` 仍是显式旧算法工具，而不是默认 TLC FP64 oracle。

digest 页继续申请、清零和释放，两种模式实测配置均为 1 个 digest page。没有显存
缩减实现或结论。检查、CPU accepted 检查、异步 CSR、native commit 和 Java 发布
的实现未改，顺序仍为 check/drain → native commit → Java frontier/depth 发布。

修改文件：

- 新 `src/tlc2/tool/gpu/GpuCheckedIdentity.java`：属性解析与兼容性拒绝。
- `GpuCheckedExecutionPlan.java`：冻结选择，并在 profile 查询时阻止 legacy-fast 误用。
- `GpuCheckedSemanticDescriptor.java`：保存并打印身份模式。
- `GpuTlaCheckedFrontier.java`：Init 装载前配置 native。
- `GPUCheckedKernel.java`、`GPUCheckedTla.cu`：一次性配置、两个入口分派、实际配置查询和诊断入口。
- 新 `tools/GpuLegacy64Checks.java`：独立 Java 旧哈希 oracle、表示门槛与完整记录。
- 新 `tools/run_legacy64_validation.py`：冻结、全源码 class 构建、隔离执行和证据汇总。

## 正式小型验收

正式记录使用 `r3-` 前缀，`E/r3-test-results.json` 共 41 项：40 PASS、1 FAIL。
初始化拒绝负例以 exit 1 且包含指定错误消息为 PASS；表示门槛 exit 1 是真实 FAIL，
并未改成“预期失败所以验收通过”。测试超时为普通 120 秒、Sanitizer 300 秒，仅用于
检测挂起。正式各项无超时。通用 runner 的 `complete=false` 表示没有 workload
driver 的结束哨兵；这些单元/回归以各自 PASS 哨兵、JUnit 结果和退出码判定。

小型固定配置：JDK12、`-Xms128m -Xmx4g -XX:+UseParallelGC`；stack 请求且实测
effective **98304 B**；visited **8192** 槽；batch/input/output/max states 各 1024；
accepted/share 4096；output heap 1048576 words；extra heap 1048576 words；edge 8192；
gpu-segmented、GC/drain disabled、CPU SCC/trim、GPU labels=auto、direct CSR=true。
容量负例自行降低特定限额并记录 argv。**不是 64 KiB / 2^26 的实验**，也没有把较早
该配置的结论挪用过来。两种模式使用同一 .so/JAR 与上述相同小型资源参数。

| 门槛 | 默认 | legacy64 | 具体证据 / 退出码 |
| --- | --- | --- | --- |
| 未知值、SYMMETRY、VIEW、legacy-fast、host 拒绝 | 适用项保持原行为 | PASS | `r3-config-*`；MCno 0，其余五项 1 |
| 原 TLC 数值 FP64、对称置换、SetToSeq、256 lane pair/ID oracle | PASS | 不替换此 oracle | `r3-default-numeric-fp64` 0，JUnit failures=0 |
| 独立旧算法、两种 roots、重复 Init/连续 ID、冻结模式、空终止 | 不适用旧算法期望 | PASS | `r3-legacy-old-hash-oracle` 0 |
| TLC 同值异表示 9 对 | PASS | **FAIL：6 对** | `r3-*-representations`，0 / 1 |
| 实际 GPU/CPU 动作性质，包括目标已 visited | PASS | PASS | `r3-*-runtime-gpu-action/host-action` 均 0 |
| accepted CPU 检查失败、visited 容量 | PASS | PASS | `r3-*-runtime-accepted/visited` 均 0 |
| accepted 容量、heap 容量 | PASS | PASS | `r3-*-failure-accepted-capacity/heap` 均 0 |
| native commit 前/后注入，FAILED 后 step/drain 拒绝 | PASS | PASS | `r3-*-failure-before/after` 均 0 |
| 空终止层不重复提交 | PASS | PASS | `r3-*-runtime-fair-empty` 均 0 |
| 真实 GPU 标签 → JNI ring → async consumer → host CSR → CPU SCC | PASS | PASS | `r3-*-runtime-fair-live` 均 0 |
| 真实 CSR consumer 故障，consumer 停止且 submitted=completed | PASS | PASS | `r3-*-failure-csr` 均 0 |
| 默认对称初态唯一、host/GPU invariant 违反 | PASS | SYMMETRY 组合明确拒绝 | 三项 `r3-default-unified-*` 均 0 |
| MultiPaxos 完整候选多重集/canonical/accepted/stable ID 差分 1–12 | NOT_VALIDATED | NOT_VALIDATED | 表示门槛失败，未启动 |
| 六对平衡交错性能、fused event 归因 | NOT_VALIDATED | NOT_VALIDATED | 正确性门槛未通过，未启动 |

对 commit-after 注入，实际 Java depth 0、native depth 1；随后 step/drain 均拒绝，
Java depth 不变。没有回滚或恢复。真实 CSR 正常案例记录 liveLabels=gpu、
submitted=completed=2、CPU SCC/tableau final_result=0，与独立 CPU 小图 oracle
一致；含 source lookup、自环和 synthetic stuttering。故障案例确认 consumer 不再
访问 ring 才清理。不能从这个小图推出任意图/并发条件都安全。

### 表示门槛失败的完整结果

Java oracle 独立实现旧编码哈希的无符号移位、整数溢出、混合和 commutative fold，
未链接/调用生产 C++ 来计算期望值。19 个 fixture 含 min/max int、bool、集合顺序、
重复成员、空集合、区间、tuple、两种函数、record、混合嵌套和 16 层嵌套。
两种 roots 宽度逐项匹配；native digest 均为零。每一对另经生产 decoder 解码，
由 TLC state/value equality 证明同值，并用独立内容 normalizer 输出完整记录。

| TLC 等值表示 | 默认身份相等 | legacy64 身份相等 |
| --- | --- | --- |
| `{1,2}` / `{2,1}` | 是 | 是 |
| `{1,2}` / 物理成员 `[1,1,2]` 的集合 | 是 | **否** |
| `{1,2}` / `1..2` | 是 | **否** |
| 空枚举集合 / 空区间 `2..1` | 是 | **否** |
| `<<2,3>>` / interval-domain function | 是 | **否** |
| `<<2,3>>` / explicit-domain function | 是 | **否** |
| explicit-domain function 两种键值对顺序 | 是 | 是 |
| record 两种字段顺序 | 是 | 是 |
| record / 相同字符串 domain 的 function | 是 | **否** |

例如 `{1,2}` 的旧 state key=`c9b50599eac5e7f0`，区间 `1..2` 为
`03ccb436abb17230`，分别分配 ID 6/8；`<<2,3>>` 为 `a2cea3c9935d1187`，
interval-domain function 为 `e1f366b225381896`，分别 ID 11/12。
record=`8fdab4e5e49eb410`，等值 function=`81c4b7a0792851c3`，ID 14/15。
这些是**同值拆分**，不是随机哈希碰撞，也不是 stable ID 发布竞态。原因是旧
算法把 tag、物理 arity 及容器表示写入种子，并未采用默认路径的跨表示语义规整。
按本任务要求，保持旧算法不变，没有修改断言或借机归一化输入来让测试通过。

原始 heap、named roots、每个 fp/digest、ID 及完整规范化值记录分别保存在
`E/{legacy-oracle-records,default-representation-records,legacy-representation-records,
memcheck-oracle-records}/{heap.txt,roots.txt,pairs.txt,ids.txt,normalized.tsv}`。
这些共享 fixture 目录是最终 r3 版本；较早运行日志仍完整保留，不将这些 r3 文件
冒称较早运行的 immutable 输出。每个 r3 表示判断及其 ID 亦在各自 run.log 中。
后续 runner 已改为按运行前缀分开保存 fixture 目录，避免重放时覆盖。

零键/碰撞测试在同一个生产 semantic visited 插入入口注入 `{0,1,0,777,777}`、
digest 全零，返回正 ID，0 与 1 不合并，重复 0 和重复 777 分别共用 ID。零键是
**注入边界测试**，没有声称找到一个合法模型状态自然产生零旧哈希。
将不同的 int-min/int-max 完整状态见证强制指定 key=777，表会误合并；这验证的是
64-bit-only 的已知误合并边界，不是语义正确。没有自然碰撞概率实测或全状态空间
碰撞证明。默认 pair 身份的原强制 primary 碰撞/digest 分离 oracle 仍通过。

同值拆分会造成语义重复状态使用不同 ID、重复调度和图节点膨胀；若它出现在模型
可达状态中，会破坏预期 canonical 集合及活性图的对应关系。另一方向的 64-bit
碰撞会误去重，可能丢失后继/性质反例。小型整数图通过并不能排除上述情况。

## 最终二进制 Sanitizer

全部使用 E/native 中 SHA256=`159e00...eab8` 的同一个最终二进制，不沿用历史库结果。
未强制同步。Compute Sanitizer `--error-exitcode 99`，memcheck 另加
`--leak-check full`，完整 argv 在各目录。

| 运行目录后缀（均加 r3-） | 工具 | exit / 结果 |
| --- | --- | --- |
| memcheck-legacy-hash | memcheck | 0；0 errors，0 bytes leaked |
| memcheck-fp64-digest-async-csr | memcheck | 0；0 errors，0 bytes leaked |
| initcheck-fp64-digest-async-csr | initcheck | 0；0 errors |
| memcheck-legacy64-async-csr | memcheck | 0；0 errors，0 bytes leaked |
| initcheck-legacy64-async-csr | initcheck | 0；0 errors |
| memcheck-legacy-csr-failure | memcheck | 0；0 errors，0 bytes leaked |

没有新增共享内存协议，故本次选择 memcheck/initcheck 覆盖新增身份分派的内存访问、
digest 初始化和真实 ring 正常/故障清理；racecheck/synccheck 为 NOT_VALIDATED。
Sanitizer 零错误不消除已观察到的表示一致性 FAIL。

## 全部失败与测量边界

完整原始命令、环境、退出码、wall time 分别在每个子目录的 `command.json`、
`command.sh`、`result.json`、`run.log`。`E/evidence-hashes.json` 对这些文件及原始
fixture 记录逐项 SHA256；正式结果 `E/status.json` 和 `E/r3-test-results.json`。

- 根证据目录第一次构建（exit 0）早于 effective-limit 查询补充，仅为中间构建，
  未用作正式验证。E 中第二次全源码/native 构建均 exit 0，所有设备结果属于后者。
- `E/javac-tests` exit 1：测试 helper 少列了 `GpuModelWorkloadProbe`；补齐依赖，
  新建干净 class 目录，未复用部分 class；随后三次 helper 编译均 exit 0。
- 首轮无前缀矩阵：原 numeric FP64 oracle exit 1，因额外 CommunityModules.jar 将
  IsInjective 换成 Java override，编译动作被拒绝，尚未进行 FP64 断言。
  两个 `runtime-empty` exit 1，因该 fixture 的标签选择为 CPU，与测试对 GPU-label
  pipeline 的前置断言不符；未发生“空层重复提交”。采用已有 `fair-empty` 测试
  保留同样的空终止断言，并实际启用 GPU-label 异步路径，最终两模式均通过。
  首轮 legacy 表示测试 exit 1，与最终相同的 6 项差异。
- `r2-` 矩阵移除多余 override 后遗漏 full-source JAR 需要的 Gson，所有模型加载
  失败；普通/JUnit 进程 exit 1，Sanitizer 包装 exit 255。未形成设备正确性证据。
  已补显式 Gson 依赖；没有修改模型或断言。
- 正式 `r3-` 矩阵：唯一未通过的验收为 legacy 表示测试 exit 1；五项配置拒绝
  exit 1 是指定负例。其余业务回归及 Sanitizer 均 exit 0。

全部失败轮次保留。最初旧哈希 oracle 进程 116.671 秒，后续 r3 为 1.017 秒，
前者包含首次 CUDA 初始化/可能 JIT，不能把二者相减当作身份模式收益。没有测量
可比较的层时间、fused event 或六对端到端样本，故性能收益 **NOT_VALIDATED**。
历史共享 FP64/digest 遍历的 41.014→25.186 秒等数据属于其他实验，不计入本次。

## 复现

本轮实际使用了以下入口（单个 JVM 的展开命令以 command.json 为准）：

```sh
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111 prepare
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111 build
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final prepare
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final build
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final test
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final test
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final --prefix r2- test
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final --prefix r3- test
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-legacy64-20261111/final --prefix r3- summarize
```

前两次 `test` 分别是 helper 编译失败和首轮矩阵；脚本的进程退出 0 只表示矩阵执行
结束，不能当作各项验收通过，须读取 status/result。当前修正后的 runner 可用新的
空 `/data/tmp/` 目录直接 prepare → final/prepare → final/build → test → summarize
重放，仍应看到 legacy 表示门槛 FAIL。默认属性或 `fp64-digest` 保持原身份；
`legacy64` 只用于显式实验，拒绝组合和资源配置均可复现。

继续的最小决策是先明确允许的值表示契约，或单独授权研究保持表示一致性的廉价
身份计算；这将不再是“直接使用未改动旧哈希”。本轮没有实施这种额外算法改动。
默认模式仅有上述有限回归 PASS；legacy64 尚无 MultiPaxos 有界验收许可，更没有
完整 MultiPaxos 探索许可、结构精确性或优于 CPU 的结论。

## TLC 主入口的外部依赖补充

测试驱动 classpath 不等于 `tlc2.TLC` 主入口所需的完整 classpath。后者在
`TLC.java:329` 初始化 `util.MailSender`，即使没有配置邮件发送地址，也需要解析
JavaMail 类型。只加 Gson 会出现 `NoClassDefFoundError: javax/mail/SendFailedException`，
这发生在模型探索和 GPU 初始化前。隔离 JAR 未内嵌外部依赖，使用主入口时应指定：

```sh
-cp "$artifact_dir/current.jar:/root/tlaplus-gpu/tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar:/root/tlaplus-gpu/tlatools/org.lamport.tlatools/lib/javax.mail/*"
```

Java launcher 会展开这个 classpath 中的 `*`，覆盖 mailapi、activation 和 SMTP
provider 三个 JAR。无需重新编译 CUDA。没有将包含 CommunityModules override 的
整个 lib 目录加入运行路径。

补充证据目录 `/data/tmp/tlc-legacy64-20261111/cli-dependencies` 保存 probe 源码、
命令、日志及依赖哈希。实际对 TLC、MailSender、Gson、SendFailedException、Session、
DataHandler、SMTPTransport 执行类加载及构造器/方法解析，exit 0，全部通过；另执行
`tlc2.TLC -help`，正常输出帮助，exit 1（当前 handleParameters 对帮助返回 false，
main 因而退出 1）。未运行模型、GPU kernel 或发送邮件，不增加此前的正确性和性能
覆盖。用户贴出的 `tlc2.TLC -modelcheck` 命令未设有界停止条件；补齐依赖不会使它
变为有界运行，legacy64 的表示门槛仍为 FAIL。
