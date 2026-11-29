# CoffeeCan native runtime sensitivity to external observation

2026-11-25, Asia/Shanghai. Evidence root:
`/data/tmp/coffee-native-slowdown-20261125`.

本轮结论：同一原产物、相同资源参数，关闭持续观测时层耗时22.36–27.40秒；
开启200ms NVIDIA管理轮询或nvprof后约2.91–3.06秒。normalized64同样为
27.99→3.05秒。GPU1计算时只轮询GPU0也能恢复快运行。这确认了明显的
观测扰动，不能将差距直接归因于哈希算法、产物版本或单卡故障。
底层是驱动等待/调度、功耗状态还是其他交互，尚未得到充分证据；不能把
“开启监测会变快”的复现条件当作已经定位了底层根因，也不据此修改生产设置。

## Finding

The current original e45 JAR/library can reproduce both the historical fast
layer time and the recent slow time without changing their bytes, model, JVM,
stack, visited or pool capacities. Continuous NVIDIA management polling or
nvprof tracing suppresses the slow behavior in these controlled process runs.
Polling GPU0 also accompanies fast execution on GPU1. A single-GPU clock-setting
explanation is therefore not established. The exact lower-level mechanism
(driver waiting/scheduling, power state, or another interaction) remains UNKNOWN.

This is evidence of a large observation effect, not an optimization or a
recommended monitoring workaround. It is not proof that the October/November
historical fast runs had a monitoring process. Those logs do not record it.

## Fixed Inputs

CoffeeCan3000Beans original configuration, checked-auto unified, GPU canonical
visited, original model/property placement, CPU SCC and trim. The original
`-deadlock` option disables deadlock checking and is retained in all runs here.
Generated18,000,002; distinct4,504,500; queue0; raw edges13,495,502;
CSR edges9,000,001. All runs must complete the original final properties.

JDK12, Xms4g/Xmx160g/ParallelGC, workers1, FP80,
seed -4330492216481199137, checkpoint0; CUDA stack65536; visited2^24;
batch65536, segment131072, accepted4194304, output131072,
output heap8388608 words, share1048576, extra heap268435456 words,
edge4194304. No8192 generation split. State/tmp/evidence are isolated on /data.
No MultiPaxos run, production artifact replacement, model edit, commit or reset.

| Artifact | SHA256 |
|---|---|
| Production e45 JAR |bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383|
| Production semantic library |e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f|
| Frozen cursor JAR, normalized tests |231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e|
| Frozen cursor semantic library |162d22f25c82a42c28b1bb77df60e7aac96a8c25b2cb92ed2c9636a5f273ebce|

Driver550.54.15, CUDA/nvprof12.4.127, P10016GiB. GPU1 UUID
GPU-6f261a03-be26-9ada-9586-97a95176ce4d; GPU0 UUID
GPU-9435b6fa-0a24-f351-4483-63ff7a95d20d. Original library contains
sm52 cubins and embedded PTX; that fact alone does not establish a JIT cause.

## Controls and Results

All run directories are independent. `command.json` records the exact Java/
nvprof command, environment, input hashes and frozen-artifact hashes.
`device-before.txt` is a one-off preflight snapshot common to the run method;
“unobserved” means no continuous GPU polling during Java execution and no
profiler, not an absence of all preflight queries. “Observed” means nvidia-smi
polls the listed device every200ms in a separate process, reporting utilization,
memory, clocks, temperature, power and active clock-event reasons.
All run logs and failure codes are retained; no selection by elapsed time.

| Run directory | Compute GPU | Continuous polling | nvprof | Process s | Layer s |
|---|---|---|---|---:|---:|
|profile-original|1|GPU1|yes|30.024721|3.064371|
|plain-original|1|GPU1|no|25.756600|2.914289|
|plain-production-path|1|none|no|56.486393|25.671709|
|plain-production-observed|1|GPU1|no|28.207044|3.049109|
|plain-copy-unobserved|1|none|no|56.196997|22.362609|
|profile-no-observer|1|none|yes|33.255996|2.915411|
|plain-gpu0-unobserved|0|none|no|62.543546|27.395708|
|plain-gpu1-observe-gpu0|1|GPU0|no|27.306142|2.979617|
|normalized-unobserved|1|none|no|63.216421|27.991128|
|normalized-observed|1|GPU1|no|25.599366|3.048252|

All eight original-mode rows exit0, complete the same original properties and
have the same final state/edge counts and transfer-byte/call counters. These
checks do not replace full candidate/state differential validation. This task
adds no production code and makes no new semantic correctness claim.
The two normalized rows also exit0 with the same properties, state/edge totals,
transfer bytes/calls and fixed resource parameters. Their identity mode and
already-validated storage layout differ from the original-mode rows; the key
comparison here is observation on/off within each artifact/mode.

The production-path observed/unobserved pair fixes JAR and native load paths;
the copied-artifact observed/unobserved pair uses byte-identical copies and
fixes that loading mode. The first switches between2.91 and25.67s suggested
path or monitoring as alternatives; the subsequent controls separate them.
Concurrent same-device workload is rejected before each run. An unrelated user
Java process briefly appeared on GPU0 during the GPU1 unobserved copy run;
it was recorded read-only and not terminated. CPU contention can affect process
wall, so that row alone is not used to establish a device-level cause.

## Device Timing Scope

nvprof on GPU1 without continuous NVML polling records:

| Device activity | Calls | Total ms |
|---|---:|---:|
|Fused Next/checks/identity/visited|70|1339.330|
|Stuttering labels/edges|36|479.666|
|Source metadata/labels|36|90.277|
|Initial fingerprint/visited|35|53.550|
|Other kernels|1092|72.864|
|H2D device copies|270|45.845|
|D2H device copies|223|23.864|
|D2D copies|107|1.572|

These timings describe the fast profiled execution. They must not be assigned
to the slow unprofiled processes. API durations overlap device activity and
must not be added to those device sums. The profiler itself is an intervention.
Activity totals and names/counts are retained in each profile's activity-summary.json.
Counts include initialization/control transfers outside historical transfer counters.

Observed GPU1 active samples span1189–1328MHz SM,715MHz memory,44–46C.
No thermal or power-brake slowdown appears in those samples. Idle events occur.
Those samples cannot establish clocks/throttling in an unobserved slow process:
polling itself changes the measured behavior. Clock throttling is not declared
as the root cause, and no clock/power/persistence setting is changed.

## What Is and Is Not Established

- PASS: the slow behavior exists on both P100s with the current original identity.
- PASS: current e45 bytes also reproduce about3s layers under observation.
- PASS: using copied versus production artifact paths does not explain it.
- PASS: nvprof without an NVML poller also produces the fast behavior.
- PASS: polling GPU0 while computing on GPU1 also produces fast behavior.
- PASS: normalized64 also shows27.99s unobserved versus3.05s observed layers.
- UNKNOWN: the hardware/driver mechanism causing the observation dependence.
- UNKNOWN: whether historical24s runs had concurrent management/profiling activity.
- NOT_VALIDATED: unprofiled slow-process CUDA kernel durations and wait breakdown.
- NOT_VALIDATED: any reliable fingerprint-mode end-to-end speedup from this diagnostic.

The next minimal experiment must capture slow-process host waits and device
execution while measuring that observer's disturbance, or use a minimal CUDA
reproducer to separate context scheduling, management queries and power state.
Continuous nvidia-smi is a diagnostic control, not a production fix or a valid
way to hide the unobserved regression.

## Reproduction

```bash
cd /root/tlaplus-gpu
python3 -B tools/gpu_profile/coffee_native_slowdown_probe.py \
  --out /data/tmp/NEW-coffee-unobserved --plain --production-paths --no-observer
python3 -B tools/gpu_profile/coffee_native_slowdown_probe.py \
  --out /data/tmp/NEW-coffee-observed --plain --production-paths
python3 -B tools/gpu_profile/coffee_native_slowdown_probe.py \
  --out /data/tmp/NEW-coffee-profile --no-observer
```

Do not overlap runs on the selected device. All have a240s hang timeout; a
timeout is a failure. Model completeness, property conclusions and exit0 are
required separately from the timeout.
