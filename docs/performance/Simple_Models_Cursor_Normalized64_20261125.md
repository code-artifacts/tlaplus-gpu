# Simple models: cursor + normalized64, state storage on /data

Date: 2026-11-25 (Asia/Shanghai). No MultiPaxos exploration is part of this task.

本轮实测结论：**尚未建立稳定提速证据**。对照为“游标续扫 + 默认
FP64/digest”，实验组为“游标续扫 + normalized64”，两组都把状态、
CSR、临时文件和证据放在 `/data`，各六对独立进程 AB/BA 交错。
Dijkstra 全程中位数24.381→22.495秒（-7.74%），CoffeeCan3000
115.314→113.539秒（-1.54%）；两项配对不确定区间都包含零。
完整 accepted 状态和原性质检查通过，但不能据此证明无哈希碰撞。
KVStore 原配置含 SYMMETRY，normalized64 明确拒绝；额外小夹具
GpuRecursionProfile 在默认和 normalized64 两种 GPU 模式都未通过。

本轮使用11月19日的冻结全入口 O3 游标产物；11月20日较新的库是受限入口
产物，Dijkstra 首层缺入口失败，未纳入测速。因此结果不能视为对当前全部
presort 源码的验收，也没有单独证明迁移 `/data` 或游标改动本身的收益。

## Question and Controls

Compare A = GPU cursor + fp64-digest with B = GPU cursor + normalized64.
Both use the same isolated JAR/library, original model/configuration, GPU1,
JDK12, `-Xms512m -Xmx32g -XX:+UseParallelGC`, one worker, FP polynomial80,
seed -4330492216481199137, checkpoint0, 96KiB requested CUDA stack,
2^24 fixed visited slots, and all original invariants, action properties,
deadlock and liveness checks. CPU runs are correctness references with full
accepted-state output; their times are not CPU/GPU speedup samples.

All `-metadir`, `java.io.tmpdir`, TMPDIR, CSR, raw values and sorting files are
under `/data/tmp`. Both comparison arms use the same filesystem. This does not
measure the benefit of moving from another disk, and does not implement a disk
backing store for GPU visited/frontier. The observed filesystem has about11TiB
free, 26% used; the supplied 1% utilization is not the current measurement.

Six independent AB/BA pairs per admitted model; all samples retained. Performance
runs have state dumps, trace, Sanitizer, JFR and device sample counters disabled.
The existing lightweight per-layer Java wall report remains on in both arms.
The runner samples process-tree RSS and output bytes every2s. No GPU polling or
stack attachment is performed during performance samples. Process wall includes
startup, initialization, all BFS layers, final temporal checks and cleanup.
The layer sum excludes initialization and final SCC. Native-inclusive is not
reported as pure kernel time.

Before timing, CPU/A/B complete accepted-state layer files are externally sorted
without deduplication and compared byte-for-byte with `cmp`; totals must equal
the final distinct count. This is full accepted-state validation, not a claim of
pre-visited candidate/action multiset or cross-process numeric stable-ID equality.
Original final property conclusions are required in all three runs.

## Artifacts and Scope

HEAD: db20d2720bd9376c3024454b01f7d8b3749b713d, with pre-existing dirty/untracked
work preserved. Production JAR/.so and models are not replaced or edited.

The newer 20261120 isolated library is a restricted-entry build. Its Dijkstra
screen reached initialization, then failed at the first layer with status1500
(1000 + CUDA500, missing entry). No layer was published. It is excluded from
all performance claims. The screen runner itself also had an old-ps parsing
error, so that Java process's actual exit code was not captured.

The independent full-entry cohort uses the frozen O3/sm60 cursor artifact from
`/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl`, with matching Java classes:

| Item | SHA256 |
|---|---|
| JAR | 231ea50206769546ee542762de71d79808bd88ad3e4ef8bbecfae62d6f97881e |
| semantic .so | 162d22f25c82a42c28b1bb77df60e7aac96a8c25b2cb92ed2c9636a5f273ebce |
| frozen CUDA source | f87693195e6642cdf9fea4bd0d0abdcb75bc374a2630c72cf236ddac8e9f103f |

This is the complete cursor build, not the newest presort/restricted-entry build.
Cursor is compiled into its fingerprint walks; the later traversal property is
not required to activate it. No claim is made that this tests all later presort
source changes. The current working-tree CUDA hash at task start was
481d06e728309d2bb3babb70c45a7b956896306290d929ace0c30cc624e8fa3a.

## Evidence Cohorts

- `/data/tmp/tlc-simple-cursor-normalized-20261125`: preparation failed on old Git
  lacking `branch --show-current`; no valid sample.
- `/data/tmp/tlc-simple-cursor-normalized-20261125-r1`: restricted-entry screen;
  first-layer missing-entry failure, not a timing sample.
- `/data/tmp/tlc-simple-cursor-normalized-20261125-full`: full-entry Dijkstra,
  GpuRecursionProfile and original KVStore rejection. Initial CPU exact command
  mistakenly requested identity=cpu and exited75; retained, corrected in exact-r2.
- `/data/tmp/tlc-simple-cursor-normalized-20261125-coffee8192`: same full-entry
  artifacts and capacities, with existing source-generation partition capped at8192.

CoffeeCan3000 first used the common unpartitioned setup: all4,504,500 Init states
loaded, but Next failed with status5 (heap exhaustion), exit255, depth0 committed.
No rate is computed from that failed run. The independent8192 cohort lowers
per-launch source work, without increasing heap, quotas or other pools, removing
successors, or changing any property. A/B use identical partitioning.

The first normalized8192 production screen completed:18,000,002 generated,
4,504,500 distinct, one expansion layer and empty frontier. A stack inspection
was requested after it had already exited; the diagnostic command logs report
that failure. Screen timings are excluded from paired samples.

## Results

Full accepted-state comparison passed for Dijkstra (54 files,90,882 records)
and CoffeeCan3000 (one Init file,4,504,500 records). CPU/A/B all complete the
original model with the same generated/distinct counts, empty queue and final
property success. CoffeeCan successors are all already in its complete Init set.

| Model | A process median s | B process median s | Change | Current interpretation |
|---|---:|---:|---:|---|
| Dijkstra |24.381281|22.495350|-7.735%|INCONCLUSIVE; paired uncertainty includes zero|
| CoffeeCan3000,8192 source partition |115.314279|113.538942|-1.540%|INCONCLUSIVE; paired uncertainty includes zero|
| KVStore original SYMMETRY |N/A|N/A|N/A|NOT_COMPARABLE: normalized64 initialization rejects|
| GpuRecursionProfile original |N/A|N/A|N/A|Default GPU exact run fails input-batch-shape guard|

Dijkstra layer medians are12.845730/12.533458s (-2.431%). A process range is
23.638366–26.988177s; B20.709615–26.273063s. Five pairs improve, one regresses.
Paired process relative changes, B/A-1, are -9.206%,+10.159%,-5.669%,-18.264%,
-8.216%,-9.233%. The deterministic descriptive paired bootstrap interval
(5th/95th percentiles) is -13.240%..+0.971%; layer interval is
-6.089%..+7.385%. This is an uncertainty summary for six pairs, not a universal
confidence guarantee. The result is not rejected just because ranges overlap.
Generated/process-second rates from medians are11,599.47/12,571.93, a descriptive
+8.384% rate change, with the same unresolved end-to-end uncertainty.

All12 Dijkstra performance processes exit0. Raw samples and648 per-layer records
are retained in `Dijkstra-samples.json`, `Dijkstra-times.csv` and
`Dijkstra-layers.csv` in the full-entry cohort. `Dijkstra-summary.json` contains
the complete arrays and paired uncertainty calculation. No slow sample is removed.

GpuRecursionProfile is an auxiliary one-state fixture (`Next == UNCHANGED x`),
not a representative throughput workload. Its CPU exact run completes (2 generated,
1 distinct), while both default and normalized64 GPU exit255 at depth0 with
`invalid generic GPU segmented input batch shape`. No throughput sample is accepted.
The isolated contract probe exits0 and records `ops=0,expr_words=0`; the native
entry explicitly rejects `exprProgramLen<=0`, explaining this constant/UNCHANGED
case. No model/property edit or production workaround is introduced.

Coffee layer medians are88.720037/86.052883s (-3.006%). Process ranges are
A108.915217–120.250287s and B108.488721–121.134441s. Four pairs improve, two
regress. Paired process changes are +4.689%,-7.974%,-3.559%,+5.660%,-3.258%,
-1.590%; descriptive paired interval is -5.616%..+4.689%. Layer paired interval
is -5.518%..+2.202%. Generated/process-second rates are156,095.17/158,535.93,
a descriptive+1.564% rate change; reliable improvement is not established.
All12 Coffee performance processes exit0 with18,000,002 generated,4,504,500
distinct, one expansion layer, empty frontier, original property success.
Complete samples and12 layer records are in `CoffeeCan-samples.json`,
`CoffeeCan-times.csv`, `CoffeeCan-layers.csv` and `CoffeeCan-summary.json`.

### All Performance Samples

AB means default then normalized; BA means normalized then default. Values are
process seconds / summed layer seconds. No screen, exact or failed run enters
these arrays.

| Model | Pair/order | A | B |
|---|---|---|---|
| Dijkstra |0 AB|24.038815 /12.740695|21.825748 /12.119318|
| Dijkstra |1 BA|23.850029 /12.369395|26.273063 /14.408927|
| Dijkstra |2 AB|23.638366 /12.455175|22.298368 /12.636164|
| Dijkstra |3 BA|25.337213 /13.152237|20.709615 /12.926164|
| Dijkstra |4 AB|24.723748 /12.950765|22.692332 /12.381298|
| Dijkstra |5 BA|26.988177 /13.479701|24.496236 /12.430753|
| CoffeeCan |0 AB|115.709343 /88.593385|121.134441 /91.300611|
| CoffeeCan |1 BA|117.889183 /89.990727|108.488721 /83.301593|
| CoffeeCan |2 AB|114.919215 /88.846689|110.828772 /87.294235|
| CoffeeCan |3 BA|108.915217 /84.201418|115.079648 /86.055604|
| CoffeeCan |4 AB|120.250287 /91.075855|116.331947 /86.050163|
| CoffeeCan |5 BA|113.807259 /85.174144|111.998235 /85.544664|

### Stage Boundaries and Interpretation

| Median stage s | Dijkstra A/B | Coffee A/B |
|---|---|---|
| Native inclusive layer calls |12.802020 /12.488414|88.715654 /86.048884|
| Final CPU CSR/SCC |2.479046 /1.881051|7.465497 /7.416246|
| Other process wall (per-run residual median) |9.349861 /7.802499|19.947825 /20.335239|

Medians of components do not sum to the median process time. Native inclusive
contains packing, allocation, transfer, kernels and waits. No fused-event run
was added, so pure-kernel savings and detailed attribution remain NOT_VALIDATED.
The two current A/B arms both use cursor: this tests normalized64's incremental
effect on that architecture, not cursor's isolated benefit versus the older
rank-replay implementation. Normalized64 also uses its already-implemented
no-digest layout (2^24 slots save128MiB of page arrays); this is a mode-level
comparison, not a computation-only storage-controlled experiment.

Dijkstra has small fixed-domain functions, Coffee one two-field integer record.
These have less structural-ordering work than the larger nested MultiPaxos values.
This is source/workload context, not proof that any one instruction caused the
observed timing. Coffee's full initial set already contains every reachable state,
so accepted frontier growth is zero despite13,495,502 generated successors.
The final total includes4,504,500 initial states. No CPU speedup is computed from
the diagnostic CPU run. No all-model or full-MultiPaxos claim is made.

### Resource and Integrity Checks

Performance sampled tree RSS maxima: Dijkstra A1,113,407,488/B1,084,194,816bytes;
Coffee A4,539,023,360/B4,550,557,696bytes. Sampled peak run-file sizes:
Dijkstra about256.1MiB, Coffee about578MiB. Sampling is every2s and may miss
short peaks. Exact validation additionally retains raw and sorted records;
external sort `-S128M` is a configuration target, not a measured RSS upper bound.
No configured disk/RSS quota was reached. Large files are on `/data`; successful
TLC normally removes its state scratch files, while evidence logs and exact
records are retained. GPU1 reports0MiB after each measured process exits.

`protection.json` in both successful cohorts passes: current dirty source, HEAD,
index, all original model/dependency hashes, production JAR/.so and isolated
artifact hashes are unchanged. Only a new measurement script and this report
were added to the repository. No new CUDA binary is built or promoted here;
no new Sanitizer claim is made. The earlier full-entry artifact's historical
Sanitizer scope is documented in the cursor continuation report.

All38 production command attempts in the two full-entry cohorts are indexed in
`run-index.csv` and `all-runs.json`, including diagnostic failures. The independent
contract-only probe and earlier preparation/restricted-entry failures are retained
separately. Each full-entry cohort also contains the actual frozen artifact source
and `artifact-source-hashes.json`, distinct from its current-working-tree snapshot.
The final protection results are PASS; GPU1 has no compute processes afterward.

Decision: **retain as an experiment; no reliable cross-model speedup established**.
The smallest performance follow-up is more preregistered paired samples and
separate startup/Init/identity/CSR timing, keeping the same inputs and artifacts.
KVStore requires a separately validated normalized symmetry implementation before
this mode can run its original config; removing SYMMETRY is not a valid shortcut.

## Reproduction

Runner: `tools/gpu_profile/simple_cursor_normalized_benchmark.py`.
Each run retains argv/environment, command.sh, run.log, result.json and resource
observations. Manifests retain production/dependency/model/current-source hashes.
Use a new evidence directory for a new experiment; existing evidence is immutable.

```bash
cd /root/tlaplus-gpu
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py prepare \
  --out /data/tmp/NEW-simple-cursor-normalized --full-cursor
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py gates \
  --out /data/tmp/NEW-simple-cursor-normalized --model Dijkstra
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py bench \
  --out /data/tmp/NEW-simple-cursor-normalized --model Dijkstra
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py summary \
  --out /data/tmp/NEW-simple-cursor-normalized --model Dijkstra
```

Coffee uses a separate `prepare --generation-limit 8192` cohort. KVStore retains
SYMMETRY and is explicitly rejected by normalized64; it is not silently changed.

The actual successful evidence commands used the paths listed above:

```bash
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py gates \
  --out /data/tmp/tlc-simple-cursor-normalized-20261125-full \
  --model Dijkstra --label exact-r2
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py bench \
  --out /data/tmp/tlc-simple-cursor-normalized-20261125-full --model Dijkstra
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py gates \
  --out /data/tmp/tlc-simple-cursor-normalized-20261125-coffee8192 --model CoffeeCan
python3 -B tools/gpu_profile/simple_cursor_normalized_benchmark.py bench \
  --out /data/tmp/tlc-simple-cursor-normalized-20261125-coffee8192 --model CoffeeCan
```

`run.log` and `result.json` are the authoritative output and Java exit codes.
`replay-clean-env.sh` makes the environment cleanup explicit for shell replay;
always change output directories before a new run so retained evidence is not
overwritten. The runner now returns a nonzero wrapper exit for failed `run`
commands as well as recording the Java exit. Early wrappers recorded errors in
JSON while returning0; they were never treated as successful TLC completions.
