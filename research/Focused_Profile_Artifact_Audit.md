# 融合内核测量：执行产物审计

日期：2026-11-16。结论标签使用「源码确认 / 日志确认 / 实验确认 / 合理假设 / 尚未确认」。本报告与此前四份审计报告并存，不覆盖它们。

## 当前生产路径与源码不是同一版本

| 对象 | 核实结果 | 证据等级 |
|---|---|---|
| Git | `clean-master`，HEAD `db20d2720bd9376c3024454b01f7d8b3749b713d`，存在用户修改，HEAD 不能单独描述工作区源码 | 源码确认 |
| 生产 JAR | `/root/tlaplus-gpu/tlatools/org.lamport.tlatools/dist/tla2tools.jar`；4,593,465 B；SHA256 `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` | 实验确认：文件审计 |
| 根目录 semantic SO | `/root/tlaplus-gpu/libtlc_gpu_checked_semantic.so`；6,419,152 B；SHA256 `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` | 实验确认：文件审计 |
| 当前 CU | `tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`；SHA256 `92d279f8b3920d10e0f778e0a0a1fb6a10607970c933e9174ed8f8d52e1b19c7` | 源码确认 |
| 当前 evaluator include | 同目录 `GPUCheckedTlaEvalBody.cuh`；SHA256 `8978f08c830f9efdd862a7431f5ae5cade36c062d1a42357c1b67626fbe41538` | 源码确认 |

- **实验确认：**生产 JAR/SO 与 `/data/tmp/tlc-mcno-performance-20261110/frozen/` 内冻结产物相同。生产 JAR Manifest 的版本为 `e45f948`，构建时间 `2026-10-29T04:02:58.638Z`。该 JAR 不含当前 `GpuCheckedIdentity`；旧 SO 不导出当前 `semanticVisitedLayoutVersion` 等 ABI。
- **源码确认：**当前 `GPUCheckedKernel` 静态初始化器，`GPUCheckedKernel.java:15–20`，先 `System.loadLibrary("tlc_gpu_checked_semantic")`，随后执行版本检查；`GpuCheckedNativeBackend.genericFrontierRunGpuSegment`，`GpuCheckedNativeBackend.java:179–191`，选择 semantic JNI。不可混配当前 Java 类与根目录旧 SO。
- **实验确认：**根目录 SO 的 PTX 没有 `semanticValueFingerprintPair`，同一值仍分别调用 `semanticValueFingerprint(..., false/true)`。可复核的同哈希 PTX 存档：`/data/tmp/tlc-mcno-performance-20261110/native-ptx/run.log:96897–96950`。旧 SO 有 sm_52 cubin；原始完整构建命令尚未确认。
- **源码确认：**当前 CU `GpuSemanticFingerprintPair:2171–2196`、`semanticValueFingerprintPair:2198–2265`、`semanticCanonicalFingerprint:2267–2303` 已共享语义顺序遍历。`checkedStateFingerprint:5424–5446` 在 semantic 身份模式、非 legacy64/normalized64 条件下调用；`digest != NULL` 才进入 pair。没有 SYMMETRY 时也仍需集合/函数内部排序。
- **日志确认：**`docs/performance/MultiPaxos_MCno_Performance_Analysis_20261110.md:25–65` 已记录旧/新产物差异。原始长跑启动时未记录 SO 哈希，不能追认长跑必然与今天的根目录文件一致。

## 实际进程、设备和工具链

- **实验确认：**审计快照唯一 Java 为 CPU ABA 恢复进程 PID 44480；`/proc/44480/fd/4` 指向生产 JAR，`maps` 不含 tlc_gpu/libcuda/libcudart；`/data/tlc/aba_asyn_byz/recover.log:1–4` 为 CPU 路径。不能声称有正在执行的 Checked Semantic GPU 进程，更不能说它已启用共享 pair。
- **实验确认：**两张 Tesla P100 设备审计时均空闲；GPU1 UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`。已有 CPU 任务保留，整机不属于空载基准环境。
- **实验确认：**可使用 `/usr/local/cuda-12.4/bin/nvcc` 12.4.131、compute-sanitizer、cuobjdump，以及 `/usr/local/jdk/jdk-12/bin/java,javac,jar`。系统默认 java 为 8，不能依赖 PATH 自动选择。
- **源码确认：**`tools/build_gpu_checked_libraries.sh:19–28` 有 O3/shared/PIC/C++17，但不能用今天的脚本补证旧库编译参数。
- **合理假设：**多份同名 SO、混杂 LD_LIBRARY_PATH 会造成加载混淆；必须以隔离 `java.library.path`、加载映射与哈希核实，不能仅凭启动行的库名判断。

## 本阶段隔离产物政策

- **源码确认（实施约束）：**证据根目录 `/data/tmp/tlc-focused-profile-20261116.WClXSj`；不覆盖生产 JAR/SO，不更改现有 Java/CUDA/模型/配置/脚本。完整源码快照、dirty patch、文件哈希、命令、输出和加载映射保存在该目录。
- **实验确认：**冻结current baseline的691个源文件与当前源码逐文件相同；比较链为本证据目录 `frozen/manifest.json` → `/data/tmp/nano-medium-hotspots-20261116/baseline/manifest.json` → `/data/tmp/nano-heap-performance-20261116/integration/manifest.json`。hotspots `freeze.py:3–11` 核对integration源码/产物后复制；heap的 `build_integration.py:3–12` 只覆盖两份当前Java类并复用CU未变的native。该链可复核，但不等于本轮从零完成了全部O3构建。
- **实验确认：**隔离基线实际加载路径在 `runs/baseline-records/run.log` 的 `FOCUSED_LIBRARY_MAP`；新diagnostic/trace-diagnostic路径在对应 `runs/*/run.log`，不是仅靠启动参数猜测。符号/源链确认冻结基线包含shared pair；记录模型运行使用CHECKED_AUTO_UNIFIED、fp64-digest、permutations=1，确实进入预期后端。不能据此追认历史长跑的库身份。
- **源码确认（固定参数）：**batch=32768、frontier.segment.max.states=32768、gpu.segment.accepted.max.states=1048576、gpu.segment.output.max.states=32768。只增加独立观测开关；不调整 heap、visited、launch cap，不进行 Batch 对照。

## 证据索引

初始状态文本：上述证据目录 `initial-workspace-state.txt`。后续结构化结果与最终判定见 `Focused_GPU_Kernel_Profiling_Report.md`。独立编译只证明冻结源码的新产物，不会使生产旧产物自动更新。

## 实际隔离产物

下表为**实验确认（文件审计）**；路径前缀均为 `/data/tmp/tlc-focused-profile-20261116.WClXSj/`。

| 相对路径 | 大小/B | SHA256 |
|---|---:|---|
| `frozen/current.jar` | 3,543,302 | `231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e` |
| `frozen/native/libtlc_gpu_checked_semantic.so` | 23,085,384 | `0ec6d5390e2163c791022aa0c2a2fe910855b90d9f4ac82a0f7c5e361d168085` |
| `diagnostic/native/libtlc_gpu_checked_semantic.so` | 28,111,960 | `0e22a5990cd07cf19e7693630fac40cf818b92d50e6b568ff0b368205cb3f608` |
| `trace-diagnostic/native/libtlc_gpu_checked_semantic.so` | 28,136,672 | `4d034e0f43c16f61bfff214269c5be31a4a1d089dde4ad57ec30e84a5c44a6a3` |

**实验确认：**新库编译命令在各product的 `command.json`，nvcc O3、lineinfo、C++17、sm_60、PIC/shared，但 **PTXAS O0**。诊断库用时755.831秒、trace诊断库751.461秒，不能把编译时间当TLC运行耗时。正常O3/compile0各900秒超时、inline原型600秒超时，日志保留；生产产物未替换。

**尚未确认：**低扰动性能资格、正常O3新库、真正深层输入复现及第16～18层分项成本均未成立。诊断库正确性结果不补齐这些证据。
