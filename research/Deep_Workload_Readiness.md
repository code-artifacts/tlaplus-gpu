# 深层输入准备情况

日期：2026-11-17。证据：`/data/tmp/tlc-profile-qualification-20261117.2l76hhi1/trace-inventory.json` 与 `deep-proxy-structure.json`。本阶段新报告，不改历史文件。

## 当前可用输入

**实验确认（文件审计）：**原18层运行 `/data/multipaxos-gpu-highmem.v0EtZo` 仍只有14,173 B日志及四个0 B的st/fp文件，没有该运行的frontier/heap/visited快照。历史计数不能恢复这些内容。

**实验确认（新增发现，修正输入清单）：**另有旧的带对称性实验 `/data/tmp/tlc-bounded-oracle17-20261106.1GMd0x/level-17/diagnostic-results/layer-comparisons/depth-000017/`。其中五份v1二进制trace共5,108,243,440 B，header合计1,755,256候选、5变量、12个permutations、6个model values。这不是上述MCno原运行。只核实header与文件长度，不重新对5.1GB全部内容做散列或语义验收；原 `exact-comparison.json` 的PASS是历史日志确认，不是本轮重做通过。

**日志确认：**旧 `level-17/differential/command.json` 使用 `MultiPaxos_MC.cfg`、batch65536、frontier131072、accepted4194304、output131072。当前MCno配置不声明SYMMETRY；本轮固定32768/32768/1048576/32768。仅离线阅读这些旧命令，未执行旧wrapper或任何参数对照。旧trace不能直接作为当前Identity或Visited性能基线。

**源码确认：**旧读取器 `/data/tmp/tlc-bounded-oracle17-20261106.1GMd0x/GpuCheckedFirstLayerDetails.java` 的 `readTrace:477–500`、流式读取 `:212–250` 定义11×int64 header、permutation/model表、固定stride候选行与完整生成heap；source/target roots位于row的8之后，另有身份、插入结果和ID。它没有完整visited槽位、分配页和当前nextStableId。单条visited结果不能反推槽位、探测历史和调度竞争。

## 低成本离线结构核实

**源码确认：**新工具 `/root/tlaplus-gpu/tools/gpu_profile/inspect_qualified_inputs.py` 的 `inspect:14–68` 按旧格式做长度/offset/arity/循环/读取预算检查；沿roots只读可达节点，不整份加载heap。解析依据旧读取器 `traversal:147–170` 以及当前CU `gpuTlaTag/gpuTlaArity/gpuTlaAux:1023–1033`。这只检查结构，不是完整值、FP/digest或TLA性质oracle。

**实验确认：**每个旧文件固定选首/中/末候选，共15条、30份source/target结构；仅读取45,736 B heap words。所选值引用访问234–291次、唯一offset145–174个，最大嵌套边深度5（root深度0）；Set arity17–23、Record arity6、Function arity3、Tuple arity3–6。它们说明“有复杂值可用于后续代理”，不说明总体分位数、尾部覆盖或实际Identity排序扫描量。共享引用次数不等于动态semantic walker次数。

**尚未确认：**这15条是否符合当前encoder/IR/字符串注册表与当前MCno的完整语义；未生成新的可执行proxy、未运行GPU replay。首/中/末选择有偏差，不能据此声称深层代表性或成本排名。

## 最小快照格式（仅设计）

下表为**合理假设（后续采集设计）**，未实现新的快照架构。优先选择完整已提交层边界，而非有pending copy/CSR的层内时刻。

| 区域 | 必须保存 | 不保存的后果 |
|---|---|---|
| 文件协议 | magic/version/endian、各段长度与校验和、schema、offset范围 | 无法验证跨版本读取及截断 |
| 身份/执行来源 | dirty源码哈希、JAR/SO/模型/依赖cfg哈希、工具链/flags、GPU、FP polynomial、identity/VIEW/SYMMETRY设置 | 同名模型不等于同一身份策略 |
| 值与表达式 | 全固定prefix、动态heap、变量顺序、roots、原descriptor顺序、IR/常量/expr starts/lens、字符串字符与token/model/permutation注册表 | 无法只凭stableStringId还原字符串、复用原offset或执行Next |
| BFS边界 | depth、current/next ownership、frontier顺序、sourceBase、已提交计数和最后完整层标记 | 将局部段当整层、重复/遗漏source |
| visited | layout ABI、capacity/mask/pageShift、所有已分配key/digest/id页与空槽分布、nextStableId、启用的身份缓存状态 | 不能复现hit/new/probe输入；不能用max ID猜next ID |
| 完成性 | 确认原相关stream/pending任务完成、无RESERVED未发布槽、host/device归属一致 | 保存出半发布键或正在变化的heap |

**合理假设（后续代理顺序）：**工具通过O3/正确性/扰动资格后，再为少量旧source用当前CPU独立重建完整值、逐action生成完整后继，按当前注册表重新编码，标明这是复杂值代理。缺失visited history时只解释Next/Identity工作量，不能用重建空表推断深层Visited。真正深层比较需上述边界快照，但本阶段不启动数小时运行采集。

**尚未确认（重要限制）：**即使有完整边界快照，调度/RESERVED出现次数仍有非确定性；可重复的是起始数据和语义工作，不是逐次竞争时序或具体并发ID编号。仍须配对重复及状态↔ID映射核对。

**结论：实验确认**已有可进一步验证的复杂值来源；**尚未确认**当前无可直接使用的原MCno第16～18层精确重放输入。不得据旧trace的层号或复杂度认定哪个模块主导。
