# Unified performance work, 2026-10-21

The working tree remains based on HEAD `b0a809a`. The installed JAR build label
is `b0a809a-unified-perf`; this is not a new commit. No model predicates,
invariants, symmetry declarations or temporal properties have been removed.
No model-specific predicate implementation or hotspot mapping was added.

## Implemented changes

1. Unified `live.scc=auto` now selects the existing CPU SCC/tableau algorithm
   on the canonical-ID CSR. The old single-thread GPU Tarjan kernel remains
   selectable with `-Dtlc.gpu.checked.live.scc=gpu`. Explicit compatibility
   `semantic.backend=gpu` retains its previous placement.
2. `live.trim=auto|cpu|gpu` separates trimming from SCC selection. Auto follows
   SCC placement. `live.scc=cpu` plus `live.trim=gpu` enables the hybrid path;
   it still requires `live.gpu.trim=true`. CPU SCC does not create another
   visited table, regenerate Next or repeat state/action labels.
3. Compact GPU segments reuse source fingerprint and stable ID metadata for
   all outgoing edges and stuttering. Metadata is produced before consumers
   on the same CUDA stream, and each double buffer has its own control block.
   Noncompact paths retain their original identity lookup. Target identity
   still uses the single canonical visited table.
4. Unified CPU invariants with proved pure dependency projections decode only
   those variables for cache lookup. A miss or an uncacheable invariant causes
   full decoding and normal TLC evaluation. Violations retain the full state
   and level. This is the same generic dependency analysis for every model.
5. `-Dtlc.gpu.checked.performance.report=true` reports per-layer synchronous
   native-call wall time, accepted-output check time, CSR drain wait and total
   layer time. Native wall time includes transfers, execution and JNI output
   work; it is not a CUDA kernel timer. Invariant reports include full decode
   and projection counts. Liveness reports actual trim and SCC placement.

These changes do not implement persistent GPU execution, CPU-check/GPU-Next
overlap, parallel GPU SCC, or GPU Init enumeration. Per-segment fixed costs,
target canonicalization, separate FP/digest traversals and initial-state work
remain. The additional timers allow those costs to be attributed before
further implementation. Symmetry with liveness retains TLC's existing limits.

## Frozen comparison artifacts

`/root/tlaplus-gpu/dist/gpu-unified-baseline-20261021/old` contains the actual
pre-merge JAR and semantic library extracted from
`/tmp/tlaplus-unified-checked.3aT8AG/before.tar`, plus the unchanged host library.
The frozen host source matches the current, unmodified host source byte for
byte. `unified-before` preserves the JAR and semantic library used before this
performance change. Benchmark commands load each library from its own folder.
Explicit host/gpu switches on the new JAR are not used as substitutes for
these old-artifact baselines.

| Frozen artifact | SHA-256 |
| --- | --- |
| Old JAR | `4e5172a3d328f770c1e7db568cce253c5cde4e70a239c16685f1a5a174f15ccc` |
| Old host library | `cacd33c035ad086dfb71a2c5278ef329999fddfa4304bcf12361ca830a6a2a4b` |
| Old semantic library | `19e32bb2cd43941f36e8b18960ed39dcdd1c623666d6cf4d0c021da4e65dd1b6` |

## Reproduce the comparison

Run from `/root/tlaplus-gpu` on a host with a working NVIDIA device:

```sh
CUDA_VISIBLE_DEVICES=1 python3 tools/benchmark_gpu_unified.py \
  --output /data/tmp/unified-original-$(date +%Y%m%d-%H%M%S) \
  --resources original --repeats 3 --timings
```

The default models are CoffeeCan3000Beans, Dijkstra MC, and KVStore MCKVsnap.
Default modes are CPU, old host, old gpu-semantic, unified-before and new
unified. Every run uses a fresh JVM and metadir. All modes use JDK 12,
`-Xms4g -Xmx160g -XX:+UseParallelGC`, one worker, FP 80, seed
`-4330492216481199137`, disabled deadlock checks and checkpoint interval zero.
The original cfg files, including invariants, symmetry and liveness, are used
unchanged. The original GPU resource parameters are shared across GPU modes
within each model. Init/exploration/final liveness are all included in wall time.
Repeated mode order rotates; no layer dumps are enabled in timing runs.
The default timeout is 600 seconds per run, adjustable with `--timeout`.

To isolate resource sizing as a separate experiment, run the same command
with `--resources compact` and a different output folder. This reduces heap,
accepted staging, output heap and share capacity, and caps excessive visited
capacity for the smaller models. All GPU modes again share those capacities.
Do not attribute the difference between original and compact runs solely to
code changes. Capacity failures are failed runs, never silently resized or
restarted through CPU Next.

Each output includes `command.json`, executable command text, hashes of JAR,
native library and model/config files, `run.log`, wall and process resource
measurements, `summary.tsv`, `results.json`, `agreement.json` and GPU preflight
evidence. Timeout, unavailable GPU, wrong backend and incomplete checking are
not successful samples. Median timings include completed runs only; always
inspect the completion count and cross-backend final-state counters.
Equal final counts are necessary but do not prove equal reachable states.

Use `--validate-layers --repeats 1` in a separate correctness run. For each
model, compare its `cpu/run-01`, `host/run-01`, `gpu/run-01`, and
`unified/run-01` directories with `tools/compare_gpu_semantic_layers.py`.
These dump-enabled runs must not be compared with timing runs. The comparison
keeps the original symmetry/liveness settings, including their existing limits.

## Local validation and measurements

The CUDA and JAR builds succeeded. Java tests cover SCC placement, the generic
encoded invariant cache, full-state violation reporting, fairness/tableau,
actual small-model CSR checking, graph storage and check ownership. GPU
execution correctness and speedups require a device; native loading alone
does not validate the new CUDA source-identity cache.

The current sandbox has no `/dev/nvidia*`, and CUDA preflight cannot initialize
a device (`cudaGetDeviceCount` returns 100 and zero devices). A read-only attempt outside the sandbox was not executed because
the automatic approval service returned a model-routing HTTP 404. Therefore
this environment cannot supply completed GPU baselines or a measured speedup.
CPU baseline attempts also fail before Init: the unchanged old JAR constructs
an RMI-exported FPSet, and local listening sockets are prohibited here
(`java.rmi.server.ExportException`, `java.net.SocketException: Operation not
permitted`). No FPSet replacement, JAR patch, skipped liveness check or
smaller model was used to turn that failure into a nominal CPU timing.

Execution evidence is in
`/data/tmp/unified-baseline-20261021-verified/summary.tsv` and the adjacent
per-model logs/command manifests. One attempt per model/mode was made with
original resources. The script exits 1 because none completed:

| Models | CPU | Old host / old semantic / unified-before / unified |
| --- | --- | --- |
| Dijkstra, KVStore, CoffeeCan3000Beans | `environment-blocked` | `gpu-unavailable` |

Validation completed independently of those full-model baselines:

- 86 Java regression tests passed in separate JVMs, including the two actual
  small-model liveness integrations and generic invariant projection checks.
  A combined-JVM trial initially hit TLC's global-symbol-table contamination;
  isolated runs all passed. These are not full-model timing measurements.
- Three native-library loading tests passed (unified, host, gpu); they require
  no CUDA execution and do not validate the new device cache.
- Five benchmark-runner tests passed, including incomplete/wrong-backend runs,
  environment blockers, frozen-artifact selection and equal command settings.
- Full JDK 12/Java 11-target compilation, semantic CUDA compilation and
  `git diff --check` passed. Existing compiler warnings remain.

Installed SHA-256:

```text
tla2tools.jar
ee3dc7c7ab5fdee3aa69c8367de6946b106d62f108758f94a2f5886c1e73a587
libtlc_gpu_checked_semantic.so
dfd395978e08bd01d53806d39d5a8d0ed18b25de348e6524d377fb30d18e1a1d
```

Build and isolated test logs are in `/tmp/tlaplus-unified-perf-20261021`.
GPU execution regression, dump-based layer equivalence, completed CPU/GPU
baselines and measured improvements remain unverified until execution on
the unrestricted GPU host. The local blocked attempts are retained explicitly.
