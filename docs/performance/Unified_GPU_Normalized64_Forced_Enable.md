# normalized64 强制启用记录

用户在 2026-11-12 明确要求“现在给我强制启用 normalized64”。据此交付显式
启动入口；此前性能实验“收益未稳定、不建议推广”的结论仍保留，不改写历史证据。

## 启用入口

```sh
cd /root/tlaplus-gpu
python3 tools/run_normalized64_mcno.py
```

默认使用原 MultiPaxos_MCno 配置运行到第 12 层。可指定 `--layers 1` 至
`--layers 12`，输出目录自动创建在 `/data/tmp/tlc-normalized64-forced-runs/`。
使用 `--out` 可以指定另一个全新的 `/data/tmp/` 目录。
`--check-only` 仅核对冻结输入和设备，不启动探索。

这是实际执行 GPU Next 的有界驱动入口，不是无限制生产 TLC 命令。
脚本固定传入 `-Dtlc.gpu.checked.identity=normalized64`，拒绝超过 12 层，
运行后要求身份模式、effective 配置、逐层工作量和 native 清理标记一致。
不接受额外 JVM/模型/池参数，也不从环境继承身份覆盖或诊断开关。

## 加载与配置

- 冻结目录：`/data/tmp/tlc-normalized64-20261112/final-sm60`。
- JAR：`current.jar`，SHA256
  `9a64974d93419285672f1bd073bc1cfe3a7e3d88cfab470d7023457113a536a8`。
- native：`native/libtlc_gpu_checked_semantic.so`，SHA256
  `39eb49c83bc374650662a2dc7d2c1edfbda1c6443d0fb2bbd28aea583025dc6c`。
- 物理 GPU1，P100 UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`。
- `normalized64` / checked-auto / unified / gpu-segmented。
- requested/effective stack 98304 字节；visited 1048576 槽；digest 数组保留。
- JDK12，`-Xms128m -Xmx4g -XX:+UseParallelGC`，FP64 polynomial 80。
- batch65536，input/output segment131072，accepted262144，share262144，
  output heap4194304 words，extra heap33554432 words，edge262144。
- 原 MCno 两个不变量及 deadlock 保留；原配置没有 SYMMETRY/VIEW/时序性质。
- 原生产默认仍为 fp64-digest；生产 JAR/.so 未覆盖，未提交 Git。

启动器固定核对冻结索引、JAR、native、驱动 class 清单、依赖及原模型哈希，
并从已验收的同产物运行记录读取完整 JVM 参数。启动时重定位输出与临时目录，
避免写入冻结证据。每次保存 command.json、command.sh、run.log、result.json。
600 秒超时只判失败，不作为运行成功条件，也不提高资源门槛重试。

## 本次执行

```sh
python3 tools/run_normalized64_mcno.py --check-only
python3 tools/run_normalized64_mcno.py --layers 12 --out /data/tmp/tlc-normalized64-forced-runs/activation-20261112-01
```

核对命令退出 0。实际 12 层运行也退出 0，入口验收 PASS；日志明确记录
`identityMode=normalized64`、`WORKLOAD_EFFECTIVE_CONFIG [2, 98304, 1048576, 1]`、
有界运行完成及 native 清理完成。第 12 层生成157644，接纳67614，累计身份115573；
所有逐层计数与冻结记录一致。实际运行结果见独立目录的 `result.json` 和 `run.log`；
该次运行只验证强制启用入口，不新增性能收益或精确差分结论。
冻结产物的完整 MCno1–12 差分和回归结果见
`Unified_GPU_Normalized64_Experiment.md`。

此入口不解除完整探索 NO-GO，不扩大到 64KiB/2^26 配置，也不消除单路
64 位碰撞误合并边界。用户授权启用实验与性能推广结论分别记录。

## 直接启动 tlc2.TLC 的依赖

隔离 `current.jar` 的所有 Java 类均从源码重建，但没有将外部依赖合并为
fat JAR。`tlc2.TLC.main()` 会加载 `MailSender`，因此即使没有配置发送邮件，
也需要 JavaMail/activation 类。前面的有界驱动未走这个入口，其最小 classpath
不能直接用于 `tlc2.TLC`。无需修改 CUDA、身份实现或重新编译。

```sh
build=/data/tmp/tlc-normalized64-20261112/final-sm60
deps=/root/tlaplus-gpu/tlatools/org.lamport.tlatools/lib
tlc_cp="$build/current.jar:$deps/junit-4.12.jar:$deps/hamcrest-core-1.3.jar:$deps/gson/gson-2.8.6.jar:$deps/javax.mail/mailapi-1.6.3.jar:$deps/javax.mail/smtp-1.6.3.jar:$deps/javax.mail/javax.activation_1.1.0.v201211130549.jar"
```

直接启动命令的 `-cp` 改为 `-cp "$tlc_cp"`。不要将整个 lib 目录的所有 JAR
无区别加入 classpath；其中 CommunityModules 可能引入不同模块解析行为。

复现证据：`/data/tmp/tlc-normalized64-forced-runs/tlc-main-classpath-20261112-01`。
使用冻结 JAR/.so 与原有 `GGpuSharedChecks/GGpuSharedCapacity` 三状态模型：
缺依赖时退出1，报 `NoClassDefFoundError: javax/mail/SendFailedException`；
补齐上述依赖后退出0，正常完成，日志确认 unified/normalized64、5 generated、
3 distinct、frontier0。命令、依赖/产物哈希和日志保存在该目录。
这只验证 TLC 主入口和小模型；没有启动完整 MultiPaxos。

直接执行 `tlc2.TLC -modelcheck` 的 MultiPaxos 命令没有前述驱动的12层限制，
不能将它当作同一个有界入口；需保持12层范围时继续使用本页开头的 Python 脚本。
