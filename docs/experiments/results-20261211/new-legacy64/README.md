# new-legacy64 按 TLC 值去重

## 构建和正确性

`baseline-source/` 保存改动前的 GPU 源码和实际使用的构建脚本。`before.diff` 与 `before.status` 记录工作树原有修改。`baseline/lib` 为从快照重编译的 CUDA 库与原发行 JAR，`after/lib` 为候选构建。各自的 `SHA256SUMS` 记录实际使用的文件。JAR 的 TLC class 对照中，变化仅涉及 CheckedValueEncoder 及其内部类。

从仓库根目录复跑：

```bash
run="$PWD/states/new-legacy64-canonical.qlsOYFut"
bash tools/run_new_legacy64_validation.sh "$run/after/lib" "$run/recheck"
python3 tools/run_new_legacy64_microbenchmark.py "$run/baseline/lib" "$run/after/lib" "$run/micro-recheck"
bash tools/run_new_legacy64_benchmark.sh "$run/baseline/lib" "$run/model-recheck" "$run/after/lib" 2
```

[验证脚本结果](validation-final.log) · [设备键与 ID](validation-final/identity.log) · [CUDA memcheck](sanitizer.log)

## L20 共享设备计时

`paired-small.jsonl` 的 trial 0 是预热。每个模型预热后采样三对，顺序为 AB、BA、AB，记录进程墙钟。其他 CUDA 任务与本轮共享设备。

| 用例 | 修改前中位数 | 修改后中位数 | 变化 | 生成数（前／后） | 展开数（前／后） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 区间与枚举集合交替 | 1.0608 s | 1.0679 s | +0.67% | 3 / 2 | 2 / 1 |
| TwoPhase RM7 | 3.4285 s | 3.5915 s | +4.75% | 2,744,706 / 2,744,706 | 296,448 / 296,448 |

`micro-shared/` 的 Nsight Systems 记录每批 65,536 个状态的指纹内核时间。每个用例先预热 3 批，再取 11 批。两轮 AB、BA 合计每个版本每个用例 22 个计时样本。样本以微秒计，也记录了包含拷贝与分配的 JNI 墙钟。共享 GPU 上的结果用于说明本轮工作量变化。

[微基准中位数](micro-shared/summary.tsv) · [原始微基准样本](micro-shared/samples.tsv) · [小模型墙钟及并发进程](paired-small.jsonl)

## L20 原容量完整模型与内核计时

完整模型使用历史容量配置、同一 L20、一名 worker、同一 seed、invariant 与 deadlock 检查。两版各跑一次 RM7 预热，随后以 AB、BA 顺序完成两对全程计时。表中记录 JVM 进程墙钟的中位数，两轮逐层计数均一致。

| 模型 | 修改前 | 修改后 | 变化 | 生成数 | 不同状态数 | 层数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MCPaxos | 211.885 s | 215.310 s | +1.62% | 70,696,917 | 8,220,065 | 33 |
| TwoPhase P11 | 399.860 s | 433.690 s | +8.46% | 5,371,377,666 | 366,993,408 | 35 |

[完整模型样本](model-benchmark/timings.tsv) · [中位数与层数](model-benchmark/summary.tsv)

完整模型跑完后，在同一 L20 上重复内核计时。首尾 CUDA 进程列表为空。每批 65,536 个状态，每个用例每版 22 个计时样本。

| 用例 | 修改前中位数 | 修改后中位数 | 变化 |
| --- | ---: | ---: | ---: |
| 8 项区间 | 3.600 µs | 5.968 µs | +65.75% |
| 100 万项区间 | 3.712 µs | 5.984 µs | +61.21% |
| 连续整数集合，64 项 | 53.633 µs | 24.800 µs | −53.76% |
| 稀疏整数集合，64 项且全部唯一 | 54.656 µs | 100.304 µs | +83.52% |
| 稀疏整数集合，64 项且 60 项唯一 | 54.368 µs | 105.120 µs | +93.35% |
| 稀疏整数集合，64 项且 8 项唯一 | 54.816 µs | 274.065 µs | +399.97% |
| 含等值元组与函数的嵌套集合 | 166.960 µs | 752.803 µs | +350.89% |

[内核原始样本](micro/samples.tsv) · [内核中位数](micro/summary.tsv)

共享设备上的缩减容量尝试在原配置可独占 GPU 后停止，统计采用原容量完整样本。当前验证覆盖已列出的跨表示用例与模型。任意不同状态的 64 位碰撞概率和极大嵌套集合的最坏耗时仍待量化。
