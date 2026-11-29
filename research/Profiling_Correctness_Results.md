# 测量修正正确性结果

日期：2026-11-17。本阶段新文件；证据根目录 `E=/data/tmp/tlc-profile-qualification-20261117.2l76hhi1`。状态标签：源码确认 / 日志确认 / 实验确认 / 合理假设 / 尚未确认。完整构建门槛最终状态见本文件末尾及 `Next_Stage_Performance_Decision.md`。

## 已实际通过的边界

**实验确认：**`E/host-tests.json` 为7项静态转换测试全部通过。测试源码 `/root/tlaplus-gpu/tools/gpu_profile/test_qualified_profile.py`，`QualificationChecks:8–69`：原claim→publish文本逐字不变、宏0非空白token投影等于原CU、统计copy在原fence前且emit仅在成功fence后、热路径没有新增分配/同步复制、count无执行clock读取、buffer容量/复用检查、锚点漂移拒绝。它们不证明编译后的TLC语义等价。

**实验确认：**独立组件使用CUDA12.4、sm_60、nvcc O3、默认PTXAS优化，没有O0降级。构建1.755826秒，`E/component/build/{command,result}.json`、`run.log` 保留。可执行文件SHA256 `b53a425d00e7b19bd5fd1a67fb147d40ce5808069de4b61480f4b2023744dc41`，生成header SHA256 `3d8696d98b5cb5a014b1436c00da89e121f83ef8e423e0e3764b3478913c28d9`；同一header用于完整profile构建。完整源码集合另见 `E/profile/source-hashes.json`。

**源码确认：**组件 `/root/tlaplus-gpu/tools/gpu_profile/QualifiedProfileLifecycle.cu` 的 `componentFixture:11–19` 是人为构造的计数/owner/visited结果，`main:29–83` 每次执行32768、129、1个source；32768沿原组件设计分成两个16384次launch。此16384只是组件复用测试，生产launch策略没有改变，TLC固定batch仍为32768。此组件没有TLA Next、真实Identity、Visited表或FP/digest逻辑，绝不将它称为完整模型验证。

| 本轮实际运行 | 结果与范围 |
|---|---|
| count phase0 | 三descriptor计数、owner与申请字数通过；256/2/1个sample；所有cycles=0 |
| cycles phase0 | 同样覆盖通过，三个descriptor有正的clock64计数 |
| off phase0 | 无统计device/pinned分配，无统计记录，fixture仍正常完成 |
| count phase127 | 256/1/0个sample；最后无被选lane被正确表示为零sample |
| count phase0 / memcheck | 0 errors；0 bytes leaked |
| cycles phase0 / initcheck | 0 errors |
| cycles phase0 / racecheck | 0 hazards，0 errors / warnings |
| count phase127 / synccheck | 0 errors |

表内结论均为**实验确认**，来自 `E/component/runs/<name>/{command,result}.json`、`run.log` 及 `E/component-summary.json`。每次运行先检查GPU1无其他compute任务；未终止任何其他任务。Sanitizer数字不是性能样本。

**实验确认：**组件实际验证pinned pointer类型、pending时拒绝重复reset、零/越界容量拒绝、非法mode/phase拒绝及重复release。**尚未确认：**没有故障注入实际cudaMalloc失败、D2H错误或设备丢失；这些路径目前只有源码检查，不是GPU故障实验通过。

## 同步依赖的独立证据

**实验确认：**`E/component/api-trace/capture.nsys-rep` 和导出的SQLite记录三次`cudaMemcpyAsync`，每次与fixture kernel在同一stream，copy完成时间均早于相应原`cudaStreamSynchronize`返回。初始化先malloc/hostalloc/event/symbol；三descriptor窗口无分配、阻塞copy或cudaDeviceSynchronize；最后fence后才free/destroy。自动核对 `E/component-recovery-audit.json` 的 `all_three_pass=true`。源码 `/root/tlaplus-gpu/tools/gpu_profile/summarize_qualified_recovery.py`，`summarize:11–65` 保存相关ID、stream和原始API行。该trace受Nsight干扰，只用于顺序证明。

**源码确认：**隔离CU `/data/tmp/tlc-profile-qualification-20261117.2l76hhi1/profile/source/tlc2/tool/gpu/GPUCheckedTla.cu`，`gpuSegmentProcessInput:9959–10300`：统计enqueue在10277、原compute fence在10278、仅成功后emit在10294。原控制copy和统计copy沿同一`gGpuComputeStream`，因此该原fence覆盖二者。生产原始锚点为 `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`，同方法9907–10240。**尚未确认：**完整新库实际加载/执行尚须正式构建后验证；组件API记录不是该JNI函数的执行记录。

## 正确性保护与仍需完成的矩阵

**源码确认：**隔离CU `semanticFindOrInsertFingerprintLayout:5230–5264` 的claim→key/digest写入→threadfence→ID发布区未加入观测；observe只读原局部atomic返回值，在分支之后运行；稳定ID只从原成功插入结果计数。没有增加表读取、CAS或身份比较。`NEW_IDS`统计样本中成功发布的新ID次数，不是独立全量allocator次数；摘要命中仍不是完整值语义相等证明。

**尚未确认：**新完整库需要复用上一轮CPU oracle，检查以下全部项目；在正式产物缺失时均记为`NOT_RUN`，不能借用旧O0库的PASS。

| 项目 | 必须核对的内容 |
|---|---|
| 两个小模型的完整候选 | 按source/action完整值多重集，包含重复候选而非只看distinct |
| FP/digest开关 | CPU数值FP、相同完整值的digest跨off/count/cycles一致，不能以digest替代值oracle |
| ID/new-existing | 完整值↔stable ID双射、插入分类；允许并发编号顺序不同 |
| MCno前4层 | 每层accepted完整值与CPU一致；只运行有界前缀 |
| 性质拒绝 | 不变式/action property/deadlock拒绝路径及错误来源不被观测覆盖 |
| 完整TLC Sanitizer | 新融合库四项检查，不能用fixture四项代替 |

**日志确认（准备阶段失败也保留）：**首次转换因原fence锚点匹配两处被工具拒绝，之后以相邻fusedTimer条件收紧到唯一匹配；首次静态测试有一项错误的“追加注释即锚点漂移”断言，修正测试后7/7通过。这不是GPU算法缺陷。未保存的首次终端输出不伪造为新raw log；本轮最终测试输出位于host-tests.json。

**尚未确认：**release后设备enabled/records符号不被清空；当前受限生命周期在下一次segmented initialize时重写，测试未在release后直接launch。不得宣称支持跨resident路径或并发frontier复用。原fail-stop清理忽略统计release返回值；不具备恢复设备故障后继续测量的资格。

## 最终资格状态

**实验确认：**完整宏1 O3构建1200.027504秒超时（exit255），没有新SO。因此上表全部完整TLC验证为`NOT_RUN`：两个小模型完整候选/FP/digest/ID和new-existing、MCno前4层、性质拒绝、完整库四项Sanitizer。宏0正式构建按停止规则`NOT_RUN`。本轮7项静态测试、8个组件run和API顺序核对通过，不等同完整库通过。上一轮O0的通过记录没有移入本轮PASS清单。

**尚未确认：**同优化等级全路径正确性资格未成立。结论是继续测量准备，不将GPU摘要命中解释为完整语义相等证明，不选择任何身份或visited算法修改。
