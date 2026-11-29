# 定向测量资格修正

日期：2026-11-17。证据根目录：`/data/tmp/tlc-profile-qualification-20261117.2l76hhi1`。标签：源码确认 / 日志确认 / 实验确认 / 合理假设 / 尚未确认。本文件为本阶段新建，不更新历史报告。

## 实施前计划与风险

**源码确认（修改范围）：**生产源码、配置、既有工具及报告不修改。新增工具 `/root/tlaplus-gpu/tools/gpu_profile/qualify_focused_profile.py`、`QualifiedProfileRuntime.cuh`、`QualifiedProfileLifecycle.cu`、`test_qualified_profile.py`。隔离目录冻结当前691份源码及匹配的既有基线JAR；只在新source副本调用已有唯一锚点转换。默认宏0；宏1的环境模式缺省off，独立count/cycles。

| 文件 / 方法 | 拟修改内容 | 统计口径与风险 |
|---|---|---|
| `qualify_focused_profile.py` / snapshot、prepare、build | 保护哈希、隔离转换、可复核构建及预算 | 不以HEAD代替dirty源身份；不覆写旧目录 |
| `QualifiedProfileRuntime.cuh` / initialize、reset、enqueue、emit、release | init分配device+pinned host、同stream D2H、原fence后仅host处理 | 必须证明fence覆盖copy；enqueue失败毒化，禁止复用未完成buffer；清理不在测量窗 |
| 生成header / Scope、Source | count保留owner分类但不读取clock64；cycles稀疏读钟 | 固定lane有选择偏差；shared/GPR和调度扰动需独立验证 |
| `QualifiedProfileLifecycle.cu` / main | 独立O3实GPU生命周期/两次复用/失败参数与cleanup检查 | 只证明回收组件，不替代完整融合路径语义验证 |
| `test_qualified_profile.py` | 原发布区文本、宏0投影、fence顺序、无热路径分配同步 | 静态验证不替代运行/sanitizer |

**源码确认（生产锚点）：**`/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu` 的JNI `genericFrontierInit:7734–8155` 已集中分配；拟在其分配阶段调用initialize并沿原allocation_failed清理。`gpuSegmentProcessInput:9907–10240` 使用原compute stream，控制D2H在10219、原stream fence在10224；观测enqueue放在原fence之前，emit只在成功fence后执行。`freeSemanticRuntime:4679` 为原清理链入口。

**合理假设（错误/生命周期设计）：**host/device统计内存由一次frontier生命周期独占。reset拒绝pending/poisoned/容量越界，D2H与控制copy同compute stream，原fence成功才调用emit；任何enqueue或fence错误保持poisoned/pending，走原fail-stop清理。teardown的cudaFree/cudaFreeHost可能同步，明确在测量窗外，不在异常路径偷偷新增全局barrier。不是多JNI并发共享统计buffer设计，沿用当前单一native全局frontier约束。

**日志确认（历史构建）：**上一轮 `compile.log` 与 `compile-off.log` 已输出PTXAS入口/动态栈警告后终止，均900秒；日志没有逐阶段CPU采样，不能确定唯一卡住的模板或证明是编译器挂起。本轮开启nvcc verbose/keep、PTXAS资源日志、10秒进程阶段采样。

**合理假设（事前预算/停止条件）：**每个完整O3构建1200秒，最多3个（开启、关闭、正确性trace）；开启版失败立即停止后续完整构建及性能归因，不降到O0，不换算法。不修改heap/hash/launch，固定四参数不变。独立生命周期构建120秒、运行60秒；完整GPU进程180秒。若完整配对构建成功，才运行完整语义与校准矩阵。

**合理假设（事前校准判据）：**每模式一次独立进程预热，三轮交错模式off/count/cycles/compile-off与逆序，共最多16个进程。首descriptor/初始化单列；稳定窗口必须fused至少100ms且Native至少1s，否则无法判定，不扩大模型来凑数。基线range/median≤10%；各模式相对匹配基线的fused与Native中位额外成本≤5%，单对≤10%，并通过正确性才可宣称在该窗口低扰动。采样复制/host汇总单列，不相加并发或包含区间。

**尚未确认：**以上是实施前设计，不是通过声明。深层输入、正式O3构建、全路径正确性与低扰动资格须由本轮实际结果判定。

## 本轮重新核实的来源

**实验确认：**`before/{head,branch,dirty,index,status}.txt` 和 `before/manifest.json` 保存本轮开始状态：HEAD `db20d2720bd9376c3024454b01f7d8b3749b713d`、分支`clean-master`；691个当前源码文件与上一轮冻结source逐文件相同。存在用户dirty文件，不能只用HEAD表示源码。根目录JAR/SO哈希仍与上一轮相同；不是默认沿用昨天的结论。

| 对象（路径） | 本轮核实SHA256 |
|---|---|
| 生产 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/dist/tla2tools.jar` | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| 生产 `/root/tlaplus-gpu/libtlc_gpu_checked_semantic.so` | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| 生产 `/root/tlaplus-gpu/libtlc_gpu.so` | `4de63f2fb149807a80a85f460f6c6d3328c3c2fab29c27dcbe3fc0453055d0e6` |
| 隔离 `frozen/current.jar` | `231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e` |
| 隔离 `frozen/native/libtlc_gpu_checked_semantic.so` | `0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085` |

表为**实验确认（本轮文件审计）**。**日志确认：**冻结基线的源码/ABI及shared pair溯源仍可见上一轮只读manifest和实际maps。**尚未确认：**本轮未重新运行完整TLC基线，不能将复制路径当本轮实际加载路径；本轮实际GPU加载的是独立组件可执行文件，尚不是TLC的JNI SO。生产旧产物未覆盖、未加载来冒充当前源码。

## 实际实现和同步证明

**源码确认：**新增 `/root/tlaplus-gpu/tools/gpu_profile/qualify_focused_profile.py`，`transform:152–169` 仅修改证据副本。header `/root/tlaplus-gpu/tools/gpu_profile/QualifiedProfileRuntime.cuh` 的 `initialize:40–71` 在初始化分配device和pinned各442368 B，并创建两个统计copy事件；`reset:73–86` 只有同stream异步清零；`enqueue:88–98` 排入事件与pinned D2H；`emit:106–144` 在原成功fence后查询已完成event并读host，没有device copy或等待API；`release:19–39` 仅在cleanup释放。原原子操作、launch、Next/身份语义不改。

**源码确认：**pending/poisoned阻止未完成统计数据复用；copy/enqueue失败返回原错误链，fence失败不读pinned；原函数早退时不允许再次reset后继续。清理可能同步，明确仅在初始化失败/teardown，不把它藏进稳定窗口。没有新增cudaDeviceSynchronize、block barrier或候选printf。符号写入在初始化使用同步API，未声称初始化无同步。

**实验确认：**三个组件窗口同stream copy和原fence依赖通过Nsight SQLite逐相关ID核对，详见 `component-recovery-audit.json`；7项host转换检查、8次组件运行及四项Sanitizer通过。**尚未确认：**这不是完整JNI执行依赖的实验通过；完整路径目前是源码确认，仍受构建与全值验收门槛控制。

## 计数口径与覆盖限制

以下为**源码确认**，来自冻结生成CU及本轮header，不能以字段名代替实际工作含义。

| 类别 / 方法和行范围（隔离CU） | 已保留观测 | 缺口 |
|---|---|---|
| `checkedStateFingerprint:5461–5482`、`checkedStateFingerprint32:5485–5506` | Identity入口Scope、ID_CALLS | 入口的早退也计calls；不是pair次数 |
| `semanticValueFingerprintPair:2219–2286`、`semanticCompare:1893–1980` | pair tag/depth、结构比较按owner、Set/Function/Record实际循环扫描 | comparator自身递归节点不属于pair-node计数；排序未细分计时 |
| `gpuTlaAllocWords:2495–2507`、`gpuTlaEvalIrDevice/gpuTlaEvalIrCallsDevice:3442–3457`及`GPUCheckedTlaEvalBody.cuh:21–27` | 每次申请calls/words为sample总数；申请字数与IR动态指令另按owner | 包括失败申请，非成功写入；分配次数尚无owner分桶，也非按每种构造器完整分类 |
| `semanticFindFingerprintLayout:5203–5227`、`semanticFindOrInsertFingerprintLayout:5230–5265` | loop次数、RESERVED观察、probe推进、new/existing/miss、成功发布ID数 | 直方图log2，0/1同桶、最后桶开放；非等待时间；全是sample中计数 |
| `genericCheckedStageExplicitEdge:6153`、`genericResidentStepKernel:6482–6670` | 普通物化候选入口和普通branch循环次数、source完成 | relation branch不完整；不是完整候选trace |

**源码确认：**`QualifiedProfileRuntime.cuh emit:113–140` 记录descriptor depth/source_base/sources、phase、expected_samples、source局部ordinal及truncated=false。source完成/缺失按期望数量校验，缺失报错，不静默当0；count模式四个clock64路径均受timing=false保护。sample只覆盖每128线程固定phase，候选覆盖局限于被选source的stage入口；不能机械乘128，phase变化不是随机抽样。完整候选覆盖仍需独立trace oracle。

**源码确认：**owner互斥为Identity/Visited/GPU checks/remainder；IR指令数和申请字数按当前owner归类。checks合并多种检查；remainder含staging及其他未单列工作，不是纯Next。FP_UPDATES/DIGEST_UPDATES只涵盖pair byte与部分字符串路径，尚非完整摘要工作量。原发布区无观测；RESERVED与稳定ID数量可能因调度扰动变化，必须保留值↔ID语义验收。

**尚未确认（未完成项）：**现有`Context::allocation`只有总ALLOC_CALLS、总ALLOC_WORDS和allocWords[owner]，没有allocCalls[owner]；因此任务要求的“分配次数按上下文”仍未完成，不能从字数反推次数。正式构建门槛失败后没有再修改已冻结header；下一版本必须显式增加该分桶、更新schema并重做组件与全路径验收。

**尚未确认：**后续跨resident/并发frontier或错误恢复复用不在此组件资格内；release未清空device symbols的限制详见正确性报告。本轮不新增大规模流水线或快照架构。

## 正式构建结果与停止

**实验确认：**正式宏1构建在1200.027504秒超时，nvcc退出255、日志含`nvcc: Terminated`。证据 `profile/build/{command,result}.json`、`run.log`、`compiler-processes.json`。命令为nvcc12.4.131、`-O3 -lineinfo -std=c++17 -Xptxas=-v -gencode=arch=compute_60,code=sm_60 -shared -Xcompiler -fPIC -DTLC_FOCUSED_PROFILE=1 --verbose --keep`，完整argv包含绝对source/include/output路径。

**日志确认：**10秒采样在10.048–131.127秒看到cicc，在141.219–1200.009秒看到PTXAS；PTXAS观测RSS峰值4,322,332 KiB，接近单核100% CPU。这里是有采样误差的阶段定位，不能精确声称转换耗时141.219秒，不能证明编译器死锁或某一个模板唯一导致超时。日志输出多个动态栈警告，尚无完整资源汇总。

**实验确认：**`profile/native/`没有可加载SO；nvcc收到终止信号后清理了`profile/keep/`中间文件，尽管命令有`--keep`。保留的是冻结输入、完整命令、日志和进程采样，不能给已清理PTX补写哈希。以后若必须保留PTX，需要在终止编译器前额外只读备份，不能声称本轮已有。

**日志确认：**本次正在运行的旧版本wrapper进程最终返回0，但它的结构化`result.json`明确timed_out=true/exit255；没有把wrapper状态当构建成功。本轮已修正新增CLI的退出码传播（`qualify_focused_profile.py:257–274`），未重新构建或改动被冻结的源码/header。后续应以结构化结果和产物存在性同时验收。

**实验确认（执行停止规则）：**未继续宏0/trace完整构建，没有O0降级，没有启动完整MultiPaxos；新完整库的四模式运行、TLC候选/摘要/ID验收及扰动校准全部`NOT_RUN`。同步回收修正通过的是源码审查+独立组件；完整工具尚未获得正式资格。

**实验确认（保护）：**最终`protection.json`核对6135个起始文件；除本任务在snapshot前创建、之后继续编辑的新增orchestrator另列为task_tool_updates外，既有文件无变化。691源码、生产JAR/SO、旧报告、HEAD、分支、用户tracked差异和index均不变；新工具和五报告只作为未提交文件留下。最终哈希与证据索引见`qualification-result.json`，没有commit或push。

**日志确认（报告版本）：**资格结果生成后又澄清了allocCalls按owner尚缺这一报告口径；`qualification-result.json`保留生成时报告哈希，最新五报告哈希及该结果文件哈希以`final-report-integrity.json`为准，没有覆写原证据。
