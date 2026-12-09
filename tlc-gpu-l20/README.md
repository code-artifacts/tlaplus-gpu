# TLC checked GPU 单命令入口

在项目根目录，或在发布包解压后的 `tlc-gpu-l20/` 目录，传入原始模型和配置。模型与配置同目录同名时可省略配置参数。

```bash
./tlc-gpu MCPaxos.tla
./tlc-gpu TwoPhase.tla TwoPhaseRM7.cfg
```

相对路径从运行命令的目录解析。每次运行创建独立目录，终端首行给出 `run.log`，同目录的 `library.log` 记录实际加载的 JNI 库。支持 `TMPDIR` 指定日志及状态文件的位置。

本包使用 Linux x86-64、Java 17 和为 NVIDIA L20 编译的 `sm_89` CUDA 库。启动器校验随包 JAR 和库的 SHA-256。GPU 使用 checked-auto、unified、gpu-segmented、legacy64、cursor、候选内不变量复用级别 2 和 visited.resume。TLC 使用一个 worker，按配置选择检查项，保留 TLC 的死锁设置。适用模型沿用该后端的语义支持范围和 64 位指纹身份假设。对于使用 VIEW 或 SYMMETRY 的配置，此 visited 快路径不适用。启动日志中的 `GPU visited: resumable probe enabled` 表示命中快路径。

统一默认 hash 容量为 536870912，与 TwoPhase-P11 的历史实验相同。严格复现原 MCPaxos 的容量时执行 `TLC_GPU_HASH_CAPACITY=268435456 ./tlc-gpu MCPaxos.tla`。其他容量见 `l20.args`。默认可见 GPU 为 0，支持从调用环境指定 `CUDA_VISIBLE_DEVICES`。

## 从仓库源码重新构建

在仓库根目录运行以下命令，指定一个新的输出目录。构建需要 Linux、JDK 17、Ant 和支持 L20 的 CUDA Toolkit。脚本在临时目录编译 Java 和 CUDA，生成可独立运行且包含校验清单的发布包。

```bash
./tools/build_gpu_l20.sh /tmp/tlc-gpu-l20-new
/tmp/tlc-gpu-l20-new/tlc-gpu TwoPhase.tla TwoPhaseRM7.cfg
```

旧 GENERIC 展开入口位于仓库的 `dist/generic-l20/tlc-generic`；安全性实验使用仓库根目录的 `./tlc-gpu`。
