# e45 shared fingerprint: repair and acceptance

2026-11-09. Architecture HEAD: `e45f948822a1b2523b769775a7bbeda6159b2722`.
Evidence root (E): `/data/tmp/tlc-shared-repair-20261109.PJIJ3I`.
Prior experiment: [Unified_GPU_Shared_Fingerprint_Experiment.md](Unified_GPU_Shared_Fingerprint_Experiment.md).

**Decision: PROMOTE_E45_CANDIDATE_WITH_COMMON_REPAIRS.** Recommend the shared
walk with the common correctness repairs for this e45 architecture. Required
finite gates pass and the balanced ordinary series improves the 12-layer
process median by **39.07%**. No production artifact is replaced. Full
MultiPaxos GPU exploration remains **NO-GO**; no claim of beating CPU or
completing that model is made.

## Scope and provenance

This experiment retains the e45 layered unified runtime, GPU pair identity
`(FP64,digest)`, stable IDs, original properties, CPU CSR/SCC and layer interfaces.
The MultiPaxos configuration still selects twelve permutations, GPU invariant
ordinal 1, host invariant ordinal 0, and deadlock checking. There is no temporal
property in that original MultiPaxos configuration. No full exploration or
layer 13 is run. Pair collisions remain a known merging boundary; this is not
structural exactness or a new identity mode.

Four native artifacts separate attribution from optimization:

| Artifact | Source and purpose |
| --- | --- |
| `frozen` | CUDA extracted directly from `git show HEAD:.../GPUCheckedTla.cu`, rebuilt for baseline failure reproduction |
| `old-shared` | Immutable copy of the previous experiment's candidate, checked against its SHA256 |
| `fixed` | e45 plus numerical FP64, initialization, fail-stop/commit repairs, using separate fingerprint traversals |
| `shared` | Exactly the same repairs plus shared structural traversal for both fingerprint accumulators |

The final A/B source difference is mechanically checked: removing only the
pair helper and restoring the two calls from `shared` yields `fixed` byte for
byte. The frozen failures use the unchanged baseline JAR. Both repaired
variants use the same four runtime classes rebuilt from current Java sources
and the same rebuilt test/driver classes. The unchanged baseline JAR supplies
all remaining dependencies. This is **not a complete Java source build**.
Early repaired runs retained a lower-priority previous test-class directory;
all classes it contains were already shadowed by their freshly compiled
counterparts. The final compile and subsequent runs remove that directory
entirely. Class/source/dependency hashes are preserved in `java-hashes-*.json`.

Device: GPU1 Tesla P100-PCIE-16GB, compute capability 6.0,
UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`, driver 550.54.15.
CUDA 12.4 nvcc, Compute Sanitizer and Pascal-compatible nvprof are used.
GPU0's pre-existing Python process is not modified or used.

Both repaired builds use `-O3 -lineinfo -std=c++17 -Xptxas=-v -shared
-Xcompiler -fPIC`, JDK12 JNI headers and the same default architecture
(ptxas reports sm52; execution on P100 may JIT PTX). No later noinline boundary,
bounded compare workspace or compact-ref architecture is imported.
The static fused frame is 62848 bytes, 255 registers, 276-byte spill stores
and 372-byte spill loads in both builds. These static reports do not prove
dynamic local-memory cost or a universal stack bound.

All Java workload processes explicitly request **98304-byte stack and 1048576
visited slots**, matching this e45 experiment. They do not use the later
64 KiB/2^26 configuration. No effective-limit query was added to ordinary
runtime processes, so the command's request is not called a new effective
limit measurement. JVM: JDK12, `-Xms128m -Xmx4g -XX:+UseParallelGC`.
All exact argv and environment are in each child's `command.json`.

Common explicit capacities: batch 65536; logical segment/max states 131072;
accepted/share/edge 262144; output states 131072; output heap 4194304 words;
extra working heap 33554432 words. Mode is `checked-auto/unified/gpu-segmented`,
with GC and automatic drain disabled. GPU labels/direct liveness uses CPU
SCC/trim where applicable. Test-only capacity cases explicitly lower their
own limits and never change benchmark limits.

## Attribution of the four historical failures

Each reproduction uses a fresh process and the exact original assertion or
sanitizer workload; none is converted to success because ordinary counts match.

| Gate | Fresh frozen e45 exit | Previous shared exit | Attribution and cause |
| --- | ---: | ---: | --- |
| `GpuCheckedSemanticDeviceTest.deviceCanonicalizationAndSetToSeqMatchTlc` | 1 | 1 | Baseline defect. ModelValue primary FP64 hashes its printed string rather than TLC's interned token. Expected 2457525780375892888; actual 1813854844507388163 |
| Real GPU action violation, followed by `step` | 1 | 1 | Baseline defect. FAILED is reported but another layer executes; depth 1 becomes 2 before rejection |
| `GGpuFairnessLabelsSmall`, empty layer followed by another `step` | 1 | 1 | Baseline defect. Empty terminal call commits again |
| Original KVStore, two layers under initcheck | 99 | 99 | Baseline defects. Frozen reports 68 errors (digest atomic old-value reads plus CSR copies); old shared already initializes digest pages but still reports four CSR-copy errors |

Commands, exact messages and timings: `repro-*` children and
`results-reproduce.json`. These controls support baseline attribution for the
four concrete failures, not a claim that every possible candidate regression
has been excluded.

## Repairs and ownership

`GPUCheckedTla.cu` now extends ModelValue's primary FP64 with tag 21 and its
TLC token integer. Digest continues using its previous name-based stream.
Both the original helper and shared helper implement this correction. The
buggy numeric primary output changes intentionally to satisfy the existing
oracle; the pair deduplication rule, secondary stream, permutation ordering,
ID allocation and successful value representation do not change. There is
no cross-process ID-number promise and no new TLC-FP64-only identity mode.

Visited digest pages are zeroed before atomic publication can read their old
contents. A producer-owned CSR ring slot is zeroed on the compute stream
before source metadata is written. After the final CSR layout is known, its
target-ID/label area and offsets are initialized, including copied padding.
Both repairs propagate CUDA errors. The old uninitialized copies are therefore
fixed at their actual buffer source, rather than by ignoring initcheck.

The native ring remains producer-owned until Java callback admission. A
callback that throws before admission leaves release to native's existing
exception branch. Successful admission transfers the packet to the consumer;
there is no throwing work after enqueue. The consumer releases every admitted
packet in `finally`. After a business failure it drains queued packets only
for release, rejects further admission and wakes waiting producers. Admission,
failure and close use the same monitor; bounded queue waits release it.
`submitted` counts admitted packets and `completed` counts terminal release
attempts, not successful property checks. Close joins the consumer before
native teardown; cleanup errors are suppressed on the first business error.
These are normal JNI/Java lifecycle guarantees, not arbitrary direct-JNI use
or arbitrary-scheduling proofs.

`GpuCheckedSemanticRuntime` preserves the first FAILED reason. Both frontier
entries reject FAILED before native work. The auto step and GPU-segmented step
return zero on an already empty frontier without another commit.
Before native commit, all accepted checks, CSR drain, count validation and
the next empty-deque allocation complete. JNI verifies status/overflow before
publishing native depth. Java frontier/depth publishes only after JNI returns.
An error aborts Java's provisional next queue and joins CSR consumers.

Controlled tests inject native failures before and after publication. The
after-publication case intentionally leaves native depth ahead of Java, then
enters FAILED and refuses continuation. There is no rollback, recovery or
Java/native atomic-transaction claim. Provisional visited/CSR mutations remain.

## Correctness results

| Gate | Status / exit | Evidence and finite scope |
| --- | --- | --- |
| Frozen/old-shared four-failure controls | Expected FAIL: 1/1/1/99 each | `repro-*` |
| Original numerical FP64/SetToSeq/contending visited JUnit | PASS / 0, both repaired builds | `regress-fp64-{fixed,shared}` |
| Existing unified mixed checks/symmetric Init/CPU labels/SCC/host actions/stuttering | PASS / 0, five methods each build | `regress-{fixed,shared}-*` |
| Actual GPU and host action violations with visited targets; accepted host check; visited capacity | PASS / 0, both builds | `regress-{gpu-action,host-action,accepted,visited}-*`; asserts FAILED and rejects both step/drain |
| Empty terminal idempotence; actual GPU labels -> async CSR -> final CPU SCC/tableau | PASS / 0, both builds | `regress-{fair-empty,fair-live}-*`; final result agrees with independent CPU graph |
| Six deterministic ownership interleavings | PASS / 0 | `ownership-proof`; latch-driven processing/full-queue failures, producer interruption, close/admission and failure-before-offer; exactly one release; worker assertion failures propagate to main |
| CSR header regression | PASS / 0, five tests | `header-regression` |
| Runtime lifecycle/classification regression | PASS / 0, three tests | `runtime-unit`; FAILED cannot activate or fall back |
| Real JNI commit before/after, CSR consumer, accepted staging and heap exhaustion | PASS / 0, both builds | `failure-fixed-*`, `failure-shared-*-stats`; no Java failed-layer publication, no next step/drain, real consumer stopped/released |
| MultiPaxos full candidate multiset 1-12 | PASS / 0 | `exact`, 169.581 s; CPU evaluator for every source/action/concrete target; duplicates, canonical permutation, accepted-once and persistent/injective positive IDs |
| Preserved native pair/ID/segment integrity | PASS / 0 | `trace-integrity.json`; twelve complete segments, no extra/missing records |
| Independent numerical TLC FP64 on every native target | PASS / 0 | `trace-numeric-fp64-configured`; 44044 targets, uses preserved native result, never replaces it with CPU output |
| CPU/GPU normalized full candidate files | PASS | `exact-byte-comparison.json`; all twelve files compared byte for byte, then hashed |
| Ordinary shared accepted values vs fresh independent CPU | PASS / 0 both processes/model | `accepted-exact-comparison.json`: MultiPaxos/Dijkstra 0-12, KVStore 0-8 |
| CoffeeCan3000 targeted slice | PASS / 0, four pairs | `coffee-*`; 32 real Init states/four steps; exact accepted values, actual properties/CSR; full Init and final temporal decision NOT_VALIDATED |
| Host production-helper parity and depth boundary, UBSan | PASS / 0 | `host-pair-test`; separate streams, Unicode, mixed/nested values; not independent TLC or device proof |
| Evidence-tool unit tests and whitespace | PASS / 0 | `evidence-unit-tests`, `diff-check` |

The full diagnostic gate checks **44044 candidate occurrences**, ending with
19301 visited identities and 11280 accepted in layer 12. No equality claim is
based solely on these counts or a summary hash. Native FP64/digest/permutation,
roots/heaps and IDs remain in `exact-traces`; full normalized records remain
in `exact-output`. The historical diagnostic completion text still names the
old separate numerical failure; the new independent trace oracle and original
JUnit explicitly recheck that issue and pass. The label is not an assertion.

The trace still has 131072 records and 512 MiB snapshot caps. Layer 13 remains
NOT_VALIDATED; no deletion of those guards or attempt to run it occurred.

## Artifact-specific sanitizer

All following rows use this run's `shared` library, not the previous candidate:

| Workload | Tool | Exit / result |
| --- | --- | --- |
| Original MultiPaxos eight layers | memcheck with full leak check | 0; 292.112 s; zero errors, zero bytes leaked |
| Actual GPU-label async CSR and CPU final SCC | memcheck with full leak check | 0; zero errors/leaks |
| Actual GPU-label CSR consumer injection and terminal FAILED | memcheck with full leak check | 0; zero errors/leaks |
| Original MultiPaxos two layers | initcheck | 0; zero errors |
| Original KVStore two layers, fixed and shared separately | initcheck | 0 / 0; zero errors |
| Original MultiPaxos one layer | racecheck | 0; zero reported hazards |
| Original MultiPaxos one layer | synccheck | 0; zero errors |

These tools have finite workload and detector scope. They do not prove
arbitrary inter-block scheduling, arbitrary nesting or a full-model property.

## Ordinary paired performance

Predeclared order: AB / BA / AB / BA, A=`fixed`, B=`shared`. Each sample is a
fresh process, same device/configuration/JVM and timing boundary, no trace,
sorting, sanitizer, JFR, detailed layer timing or in-run resource sampling.
Simple whole-step wall timing remains in the driver. Acceptance runs precede
performance; CUDA's existing JIT disk cache is not cleared. First-use JIT-heavy
regression processes are retained separately, not silently removed from an
ordinary benchmark series. No failed or slow performance sample is discarded.

| Pair/order | Fixed process s | Shared process s | Saved s | Reduction |
| --- | ---: | ---: | ---: | ---: |
| 0 / AB | 41.967472 | 25.587346 | 16.380127 | 39.031% |
| 1 / BA | 41.010586 | 24.972212 | 16.038374 | 39.108% |
| 2 / AB | 41.316232 | 24.840617 | 16.475615 | 39.877% |
| 3 / BA | 41.012179 | 25.191125 | 15.821054 | 38.576% |
| Median | 41.164205 | 25.081668 | | 39.069% by median ratio |
| Range | 41.010586-41.967472 | 24.840617-25.587346 | | |
| Median absolute deviation | .152823 | .175254 | | |

Layer 12 wall median falls from 10.516100 to 5.934679 s. Its 4680 sources,
26303 candidate occurrences, 11280 accepted and 19301 cumulative identities
are identical across all eight ordinary samples. Median step throughput is
2501.3 versus 4432.1 candidates/s. This count check corroborates each timing
sample; the separate exact record/state comparisons establish correctness.

`summary-repair.json` retains every per-layer sample and throughput, range,
MAD and paired differences; `layers-MultiPaxos.csv` supplies the compact table.
Before/after device snapshots record temperature, clocks, power and processes.
They do not reconstruct in-run clock/thermal ranges or exclude every transient
competitor. Balanced pairing and the consistent 38.6-39.9% differences provide
evidence for this finite workload; four pairs are not a universal distribution.

Both A/B contain the same correctness repairs. The measured difference is
therefore attributed to sharing the structural walk/order while retaining
both streams, not to digest initialization, commit guards, CSR repair or the
ModelValue correction. This does not fully disentangle compiler/JIT layout
consequences from the eliminated duplicate comparison work. No new separate
Next, symmetry, compare or visited wall-time percentages are invented.

## Separate fused attribution

Another predeclared AB/BA/AB/BA series uses nvprof GPU activities and existing
Java timers. It is not pooled with ordinary timings. Each process exits 0,
has the same layer counts and exactly twelve fused launches. Activity time,
inclusive native wall and layer wall are nested and must not be added.

| Profile pair | Fixed process s | Shared process s | Fixed fused sum s | Shared fused sum s | Fused saved s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 40.606158 | 25.820648 | 38.215331 | 23.019841 | 15.195490 |
| 1 | 41.010079 | 25.224879 | 38.397027 | 22.751954 | 15.645073 |
| 2 | 40.908931 | 25.274392 | 38.335602 | 22.617331 | 15.718271 |
| 3 | 40.914576 | 26.592403 | 38.237142 | 23.086371 | 15.150771 |
| Median | 40.911754 | 25.547520 | 38.286372 | 22.885898 | |
| Fused range | | | 38.215331-38.397027 | 22.617331-23.086371 | |

Fused median decreases 40.22%, by 15.400 s, comparable to the separate
ordinary process saving of 16.083 s. Different processes cannot be subtracted
to produce an exact phase decomposition. Median inclusive native sums are
38.337155/22.928444 s; accepted host checks .781491/.790767 s; layer sums
39.133870/23.705214 s. H2D/D2H activity medians are .000623/.001413 s for
fixed and .000620/.001413 s for shared. Transfer/CSR acceleration or omitted
properties do not explain the saving. Original MultiPaxos has no temporal CSR.

Layer 12 fused median falls 10.196642->5.691257 s on the same 37x128 grid.
All per-layer intervals, native/check/CSR waits, grids and samples are in
`summary-repair.json` and `layers-MultiPaxos.csv`. There is no clock64 sample
buffer or dropped-sample inference here. Profile process medians differ from
ordinary by -.252 s (fixed) and +.466 s (shared); these are separate noisy
series, not a paired estimate of fixed-sign profiling overhead.

## Other-model regression results

Only affected-code bounded checks were repeated. All eight ordinary
processes/model exit 0. Arrays list pair index 0-3.

| Workload | Fixed process samples s | Shared process samples s | Median fixed/shared s |
| --- | --- | --- | --- |
| Dijkstra12 | 3.473927,3.534360,3.474603,3.575450 | 3.323189,3.375859,3.422826,3.172343 | 3.504482 /3.349524 |
| KVStore8 | 3.884189,3.475718,3.924042,3.475026 | 3.426805,3.577275,3.579461,3.626920 | 3.679953 /3.578368 |
| Coffee3000 32-Init/four-step slice | 1.319472,.766448,1.068252,.766601 | 1.017978,1.023913,.916987,.771609 | .917426 /.967482 |

Dijkstra median improves 4.42%, all pairs faster. Final-layer median is
268.682/227.425 ms. Its accepted values agree with CPU through layer 12.
This is targeted e45 A/B evidence, not a repeated complete-run speedup claim.

KVStore median improves 2.76%, but pairs 1/3 process times regress by
.101557 s (2.92%) and .151893 s (4.37%). Those samples remain. In the same
runs measured step sums improve 2.392884->2.320304 s and
2.403184->2.275832 s. Non-step residual rises 1.082834->1.256971 s and
1.071843->1.351087 s, locating the net regressions outside the measured steps.
Parse/init/teardown, printing and scheduling are not individually measured;
the exact residual cause remains UNKNOWN. Every layer's median improves, but
stable whole-process KV improvement is NOT_VALIDATED. KV8 accepted values and
both KV2 initcheck controls pass with GPU labels/CSR enabled.

Coffee's ordinary four-step sums are 25.761121,19.598813,22.884120,17.341042 ms
for fixed and 24.823707,25.115366,19.022064,17.139420 ms for shared. Median
increases 21.241467->21.922886 ms (+.681419 ms,3.21%); process median increases
5.46%. This driver also runs the same independent CPU oracle before GPU work,
so process time is not pure GPU throughput. These variations are retained.

A follow-up four-pair Coffee profiling series isolates that variation.
Four-step fused samples are 6.370236,5.768385,5.784638,5.776192 ms for fixed
and 5.546722,5.560128,5.552865,5.558975 ms for shared. All pairs improve;
median is 5.780415->5.555920 ms (-3.88%). The Init metadata kernel is recorded
separately, not counted as a fifth Next layer. Profile layer-sum median moves
27.425884->23.230179 ms, while CSR-wait samples range 2.279-9.254 ms (fixed)
and 4.682-8.497 ms (shared), exceeding the ordinary .681 ms difference.
Opposite ordinary/profile wall directions do not establish a stable Coffee
wall-time change. No fused regression is observed in this slice; complete
4504500-Init Coffee acceptance and a universal non-regression claim remain
NOT_VALIDATED. Its known full-run speedup was not remeasured.

## Hashes and limits

| Input/artifact | SHA256 |
| --- | --- |
| Unchanged production JAR | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| Unchanged production semantic library | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| Frozen HEAD CUDA | `2f193e50c38acf52631901865cc1452421c06c40915d88e905f141b02a5c2f3c` |
| Fresh frozen native | `70218f236d8606e9a4e1b83d9d68bcfe8d2d96ef33aec7d2ae21ca6dc501cf61` |
| Previous shared native | `c1891a37dd471f93ad4a1592f3b343821669ff732ca28905e4f164c747ed661d` |
| Fixed-only CUDA | `dd791d842faf052ce6497a70d08d99c92779b15522ff5e4a126e50a49b70289f` |
| Fixed-only native | `130a9d2136a37af8b0b4744dd5fe6df16e8ecb5f2e469ffe5174a598491bf57a` |
| Shared CUDA, matches working source | `2fc30d0f5daf641f36e2ebec38ee0077e2f3bc75b845969c6b81a4d0695926e9` |
| Shared ordinary native | `93a7b2bbefc2b7df2ecf22d48d4312ab5b9ee1fe57bd1b916a4b30161c9f9f13` |

The diagnostic library, all rebuilt Java classes/current sources, dependency
JARs, fixtures, reports and tools are hashed in `final-provenance.json` and
build manifests. Sanitizer conclusions belong to the new ordinary library.
Promotion is a code recommendation with common repairs, not deployment.
Layer 13/full exploration, arbitrary stack/concurrency safety and recovery are
NOT_VALIDATED. CPU FPSet fallback, dynamic growth, rollback and weakened
properties are not introduced. Remaining MultiPaxos fused cost is still about
22.9 s on this prefix; the entire CPU/GPU gap is not solved.

## Reproduction

The authoritative command/exit/log index is `E/command-index.json`; every
nonzero attempt is retained in `failed-attempts.json`, including baseline
failures and test-harness mistakes. Aggregate `results-regress.json` was reused
by the second artifact; immutable per-child results are authoritative.
Retained harness mistakes include a missing Java import, an offline reader
without the unified descriptor properties, and an initial post-commit test
that confused Java committed stats with native publication. The final tests
separately assert both depths; none of these was repaired by weakening a
production assertion. The final GPU1 snapshot is 2 MiB with no compute process;
this is a cleanup observation, not a full-model leak proof.

```sh
python tools/run_shared_repair.py --out E --stage freeze
python tools/run_shared_repair.py --out E --stage reproduce
python tools/run_shared_repair.py --out E --stage build
python tools/run_shared_repair.py --out E --stage compile --tag=-clean-cp
python tools/run_shared_repair.py --out E --stage compile --tag=-ownership-proof
python tools/run_shared_repair.py --out E --stage regress --artifact fixed
python tools/run_shared_repair.py --out E --stage regress --artifact shared
python tools/run_shared_repair.py --out E --stage failures --artifact fixed
python tools/run_shared_repair.py --out E --stage failures --artifact shared --tag=-stats
python tools/build_shared_trace.py --out E --source-name shared
python tools/run_shared_repair.py --out E --stage exact
python tools/check_shared_trace.py E/exact-traces --layers 12 --output E/trace-integrity.json
python tools/run_shared_repair.py --out E --stage accepted --model MultiPaxos --depth 12
python tools/run_shared_repair.py --out E --stage accepted --model Dijkstra --depth 12
python tools/run_shared_repair.py --out E --stage accepted --model KVStore --depth 8
python tools/run_shared_repair.py --out E --stage coffee --rounds 4
python tools/run_shared_repair.py --out E --stage coffee-profile --rounds 4
python tools/run_shared_repair.py --out E --stage bench --model MultiPaxos --depth 12 --rounds 4
python tools/run_shared_repair.py --out E --stage profile --model MultiPaxos --depth 12 --rounds 4
python tools/run_shared_repair.py --out E --stage bench --model Dijkstra --depth 12 --rounds 4 --tag=-Dijkstra
python tools/run_shared_repair.py --out E --stage bench --model KVStore --depth 8 --rounds 4 --tag=-KVStore
python tools/summarize_shared_repair.py --out E
```

Use an empty evidence directory for a fresh experiment. Build/freeze ordering
requires the saved prior artifacts; the actual immutable inputs and their
hashes are retained here. Extra original commands for sanitizer, host/JNI
tests and the configured offline FP64 reader are in the child index, including
test-hook environments. The pre-repair historical medians 41.014/25.186 s are
not pooled into the new repaired-artifact timing samples.

## Modified files

- `GPUCheckedTla.cu`: numerical ModelValue FP64 repair, visited/CSR byte initialization, guarded native commit/test hooks, existing shared pair helper.
- `GpuCheckedAutoFrontier.java`: terminal empty fast return, FAILED guard, Error-inclusive fail-stop cleanup.
- `GpuCheckedSemanticRuntime.java`: preserve first reason, reject FAILED.
- `GpuTlaCheckedFrontier.java`: commit/publication ordering, terminal guard, CSR abort/join.
- `GpuCsrEdgePipeline.java`: synchronized admission/failure/close and callback ownership; deterministic test seams.
- `tools/GpuSharedFingerprint.cuh`: same ModelValue correction in the isolated helper template.
- `tools/build_shared_trace.py`, `tools/test_shared_host.py`: select this experiment's shared source without overwriting other artifacts.
- `tools/run_shared_repair.py`, `tools/summarize_shared_repair.py`: separate fixed/shared builds, immutable child evidence and exact/paired analysis.
- `tools/GpuRepair{Ownership,Failures,CoffeeSlice,TraceFp64}.java`, `gpu_generic_tests/GGpuRepairCapacity.{tla,cfg}`: focused interleavings, real JNI/negative cases, unchanged Coffee configuration slice and independent numerical trace oracle.

Existing dirty/untracked inputs, twenty protected artifacts/model files,
production JAR/library and HEAD are checked against the starting manifest.
Nothing is committed or installed over production. The original model's
properties are not weakened. Full MultiPaxos GPU exploration remains NO-GO.
