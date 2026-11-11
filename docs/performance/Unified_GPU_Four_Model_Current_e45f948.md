# Four-model investigation of the current e45f948 runtime

Date: 2026-11-08. Evidence: `/data/tmp/tlc-four-model-e45f948.p4M4fp`.
Machine-readable outcome: `status.json` in that directory.

## Findings and decision

The claim that all three other original models accelerate on the same unified
runtime is **NOT ESTABLISHED**. The historical 2026-10-21 benchmark completed
no valid samples. In new current-runtime experiments Dijkstra is slower on GPU,
KVStore has lower raw GPU time but fails a correctness gate, and CoffeeCan3000
does not fit the bounded harness's Init quota. No accepted four-model speedup
comparison follows from these results.

MultiPaxos's dominant measured region is the fused device kernel: 38.169220 s
of a 40.438221 s profiled process, about 94.4%. Transfers and accepted compaction
are orders of magnitude smaller. Source parallelism alone is insufficient to
explain the difference: MultiPaxos remains much more expensive than Dijkstra
with the same total block count, and than KVStore with similar source/grid size.
Its larger, deeper function/record/set values and repeated structural ordering
are supported optimization targets. **Which individual algorithm dominates
the entire fused kernel remains INCONCLUSIVE.**

There is an important new acceptance blocker on this checkout. First-layer
memcheck passes, but two-layer initcheck fails for Dijkstra, KVStore and
MultiPaxos. An isolated canonical replay and an existing production JNI oracle
also fail FP64 equality with TLC. Complete accepted mathematical state-value
comparisons pass their finite prefixes; this does not clear those failures.
Raw timing samples are retained as diagnostic observations, not accepted
model-checking acceleration claims. No production optimization is promoted.

## Checkout and artifact separation

The current branch is `clean-master`, HEAD
`e45f948822a1b2523b769775a7bbeda6159b2722`, after the user-requested rollback.
The pre-rollback tree is preserved in
`/data/tmp/tlaplus-rollback-e45f948.Yw7m2z/repository-before.tar`.
No applicable `AGENTS.md` was found. The repository navigator, performance
profiling and model validation skills were used.

The current CUDA source is older than the previously validated experiments:
`semanticCompare` is recursive here, and `gpuTlaNextNestedCandidate` lacks the
later `__noinline__` boundary. Later bounded-workspace, 64 KiB and fail-stop
acceptance cannot be inherited by this checkout. This report does not propose
recursion removal as an unimplemented optimization in the later runtime.

| Current input/artifact | SHA256 |
| --- | --- |
| `tlatools/org.lamport.tlatools/dist/tla2tools.jar` | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| Existing `libtlc_gpu_checked_semantic.so` | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| Current `GPUCheckedTla.cu` | `2f193e50c38acf52631901865cc1452421c06c40915d88e905f141b02a5c2f3c` |
| Isolated current-source resource-report library | `ba94cb7f2118abc323089a325fb6d55fcc724095e6808094a077d0e9f06e062b` |

Ordinary measurements explicitly load the existing repository JAR/library.
The library had been rebuilt with the official semantic build script during
the preceding missing-library repair; that repair's load evidence is in
`/data/tmp/tlc-e45f948-native-load.zBBUy1`. Neither file was overwritten here.
The JAR manifest reports e45f948 and an October build date; metadata alone is
not evidence of a complete clean build from today's entire Java source tree.
Only the new helper/test classes are compiled into clean external directories,
with `-implicit:none -sourcepath ''`; no runtime Java classes or overlay JAR
are generated. Actual source, class and input hashes are retained.

The isolated resource-report library is built from unchanged production source
with `-Xptxas=-v`. Its hash differs; it is used for static compiler evidence,
not substituted into ordinary measurements, and does not inherit their device
acceptance. The read-only replay executable is a separate instrumented copy;
its original source, diff, compiler output and hashes are saved under
`canonical-current{,-debug}/`.

## Historical premise audit

`docs/gpu-unified-performance-20261021.md` and the actual
`/data/tmp/unified-baseline-20261021-{verified,original}` records provide no
successful three-model GPU timing series. `verified/summary.tsv`, commands,
results and logs remain available. CPU failed before Init because the RMI
listener was prohibited; host, old GPU semantic, unified-before and unified
requests were not executed because the GPU was unavailable. None is a speedup.
The commands used `-Xms4g -Xmx160g`, one worker, FP80, seed
`-4330492216481199137`, CLI `-deadlock` (which disables deadlock checking), and
included full exploration/final temporal decision. Those scopes differ here.

Historical old JAR hash:
`4e5172a3d328f770c1e7db568cce253c5cde4e70a239c16685f1a5a174f15ccc`;
old host library:
`cacd33c035ad086dfb71a2c5278ef329999fddfa4304bcf12361ca830a6a2a4b`;
old semantic library:
`19e32bb2cd43941f36e8b18960ed39dcdd1c623666d6cf4d0c021da4e65dd1b6`.
These are distinct from legacy execution and from today's checked-auto unified
path. No successful legacy or host result in the searched reports/manifests
establishes same-runtime acceleration of the requested four configurations.

The later, pre-rollback study remains at `/data/tmp/tlc-four-model-20261108`.
Its report/tools were extracted, without restoring them over this checkout, to
`prior/tlaplus-gpu/` in the new evidence root. Its frozen native hash is
`d46885b84be2ac543b056cd8e799c2c2ad41c60612e8ae7041dc4bfdb9809152`.
The previous source hash is
`837dabafbf1d6f7a6a5f0d004d905241d7e18f200833d9ebf78d06fb2ff8f72d`.
Rechecking its 1366-entry provenance manifest finds 1356 matches, nine absent
repository report/tool paths and one adapted helper mismatch after rollback;
the saved `/data` evidence/artifacts match. See
`historical-provenance-audit.json` for the complete exception list.

Historical Dijkstra12 CPU/GPU medians were 2.722669/4.684921 s, MultiPaxos12
4.228283/37.107595 s. KVStore failed Next2 at 64 KiB; CoffeeCan Init exceeded
4096. These results are explicitly historical, not today's binary results.
The previously validated approximately 25% `__noinline__` benefit and finding
that symmetry is insufficient to explain the gap are retained historical
facts, not rediscovered hypotheses or changes implemented in this task.

## Controlled current configuration and timing scope

Physical GPU1 is a Tesla P100-PCIE-16GB, CC6.0, UUID
`GPU-6f261a03-be26-9ada-9586-97a95176ce4d`, driver 550.54.15/CUDA12.4.
`CUDA_VISIBLE_DEVICES=1` maps it to CUDA device0. GPU0's existing Python process
and approximately 1910 MiB allocation were left alone. Environment snapshots
show GPU1 returning to its approximately 117 MiB idle occupancy. Current
ordinary runs have no continuous telemetry: their per-run clock/power/
temperature ranges and utilization are UNKNOWN. Final idle observations must
not be used to reconstruct them. Historical observer telemetry is separate.

All processes use JDK12, `-Xms128m -Xmx4g -XX:+UseParallelGC`, FP80, serial CPU
exploration, original model/config and deadlock=true. Explicit common GPU
settings: checked-auto/unified, gpu-segmented, no drain/GC, batch65536,
segment/max states131072, accepted/edge/share262144, output131072,
output heap4194304 words, work extra33554432 words, visited1048576 slots,
stack98304 bytes, direct liveness labels, CPU SCC/trim. Full argv/environment
are in every child `command.json` and `command.sh`, and in `manifest.json`.

These are deliberately common finite-prefix capacities. They are not the
historical 2^26/64 KiB capacity-admission experiment or a full-run permission.
The older recursive runtime requests **96 KiB**, not the later validated
64 KiB. The replay queries effective stack98304. The existing ordinary library
has no added effective-limit observer; its command request is not represented
as a newly measured ordinary-process effective limit.

This is a bounded driver comparison, not production TLC speedup. CPU uses
TLC FP64 plus TreeSet membership, GPU uses native `(FP64,digest)` and stable IDs.
Both retain initial checks, compiled invariants per candidate, host invariants
per newly accepted state, action checks, deadlock and original temporal graph
ingestion where applicable. A finite temporal prefix makes no final liveness
decision. The driver describes IR before either path; GPU also compiles its
frontier descriptor. This extra setup is included in process time. Independent
AB/BA/AB processes, 300 s timeout, no warmup/outlier deletion, no diagnostic
trace/sort/sanitizer/JFR/detailed timing/resource tracing in ordinary samples.

## Four-model comparison

Raw times below are retained despite failed gates; they are not accepted
speedup claims. All requested configs are unchanged.

| Original model/config | Checks and actual unified path | Finite workload / final layer | CPU / GPU process median s | Acceptance |
| --- | --- | --- | ---: | --- |
| Dijkstra `MC.cfg` | 39 actions; one GPU invariant; one permutation; GPU labels/CSR; deadlock | 12 layers; sources429, generated1344, accepted546, cumulative2181 | 2.272594 / 3.582543 | Full accepted-value comparison PASS; initcheck FAIL |
| KVStore `MCKVsnap.cfg` | 13 actions; TypeOK GPU, SnapshotIsolation CPU; six permutations; GPU labels/CSR; deadlock | 8 layers; sources3888, generated9882, accepted5022, cumulative13462 | 7.784294 / 4.377896 | Full accepted-value comparison PASS; initcheck FAIL |
| CoffeeCan `CoffeeCan3000Beans.cfg` | Four actions; GPU TypeInvariant and two action properties; one permutation; original temporal labels/CSR | Original Init rejects state4097 at diagnostic collection quota | No valid pair | NOT_COMPARABLE in this harness |
| MultiPaxos `MultiPaxos_MC.cfg` | Four actions; Linearizability GPU, TypeOK CPU; 12 permutations; no temporal/CSR; deadlock | 12 layers; sources4680, generated26303, accepted11280, cumulative19301 | 4.676621 / 40.966041 | Full accepted-value comparison PASS; initcheck FAIL |

There is no proof here that KVStore symmetry preserves its temporal properties.
Compile acceptance and bounded ingestion do not provide that proof. CoffeeCan
has a model-derived 4504500 possible initial states, not a measured completed
Init; neither the production runtime nor its full frontier capacity was tested
by the 4096-state diagnostic rejection. Its separate 32-Init/four-CPU-step
fixture is explicitly an isolation sample, never original-config BFS evidence.

Every valid timing sample (seconds):

| Model | Pair/order | CPU | GPU |
| --- | --- | ---: | ---: |
| Dijkstra | 1 CPU/GPU | 2.422536 | 3.876445 |
| Dijkstra | 2 GPU/CPU | 2.172164 | 3.582543 |
| Dijkstra | 3 CPU/GPU | 2.272594 | 3.533451 |
| KVStore | 1 CPU/GPU | 6.934777 | 4.639560 |
| KVStore | 2 GPU/CPU | 7.784294 | 4.377896 |
| KVStore | 3 CPU/GPU | 8.288298 | 4.226835 |
| MultiPaxos | 1 CPU/GPU | 3.473271 | 40.608464 |
| MultiPaxos | 2 GPU/CPU | 4.676621 | 41.273813 |
| MultiPaxos | 3 CPU/GPU | 4.731042 | 40.966041 |

All per-layer times, source/generated/accepted/distinct counts, generated/s,
minima, medians and ranges are in `analysis-current.json` and `bench-results.json`.
No failed sample was removed from the command index. CPU variability is visible;
three pairs provide descriptive results, not a confidence interval.

## Workload structure and geometry

At the final measured layer, Dijkstra candidates/source have mean3.133,
median3, p90/p99/max4; KVStore mean2.542, median2, p90=3, p99/max10;
MultiPaxos mean5.620, median5, p90=9, p99=12, max14. Full per-source/action
histograms are in `fixtures-*/output/sources.tsv`. These are candidate-count
tails, not measured GPU per-thread execution-time tails.

Independent encoded candidate bytes/depth are Dijkstra730/3,
KVStore2268.743/4, MultiPaxos5021.982/6. MultiPaxos final-layer candidates average
about nine function and 52 record values, versus Dijkstra four functions and
no records. CoffeeCan isolation inputs are one record/two integers, 60 bytes,
depth2. Full type counts and per-layer widths are in `profile.tsv`. These byte
counts include 8-byte heap words and 4-byte roots, not shared transfer traffic,
VRAM size or measured memory transactions.

IR table lengths (branch/op/expression/constant words) are respectively
Dijkstra102/522/12942/3212, KVStore80/642/5324/1945,
CoffeeCan76/36/1630/192 and MultiPaxos92/1317/27680/6939. They are not dynamic
instructions. Dynamic opcode counts, rejected branches, iterations, allocation
calls/words and per-source GPU latency remain UNKNOWN. The fixture's
`next_cpu_ns` includes encoding/shape measurement and is not pure evaluator time.

Actual nvprof traces show 128-thread blocks and 255 registers/thread for the
same fused kernel across models. Dijkstra has two descriptor launches/layer,
the others one. At layer8 Dijkstra executes two one-block launches, MultiPaxos
one two-block launch: summed fused times0.227797/3.366722 s, generated429/693.
Thus equal block count does not remove the difference. At KVStore8 versus
MultiPaxos12 the grids are31/37 blocks, sources3888/4680, fused0.209747/10.058450 s.
Neither is a controlled same-input ablation; both rule out source-count scarcity
as the sole explanation, not occupancy or load imbalance as contributors.

The current-source compiler report is for sm_52, not a dynamic sm_60 measurement:
fused frame62848 bytes, 255 registers, spill stores/loads276/372 bytes;
recursive compare frame720 or736 bytes depending call context, and value
fingerprint frame520 bytes. P100 may JIT embedded PTX. These static figures do
not prove model-specific dynamic spills or explain all latency. nvprof and
Compute Sanitizer were actually used successfully on P100; unsupported Pascal
Nsight Compute was not forced.

## Normalized device cost table

The following are observed fused **interval costs**, not isolated algorithmic
CPU/GPU speed ratios. Logical byte denominators are independently encoded
candidate payloads. Durations use each nvprof CSV's own unit row: Dijkstra/KV
are ms, MultiPaxos s; confusing these introduces a 1000x error.

| Model / final layer | Fused ms | us/source | us/candidate | ns/logical candidate byte | Grid blocks |
| --- | ---: | ---: | ---: | ---: | --- |
| Dijkstra /12 | 250.743 | 584.482 | 186.565 | 255.568 | 2+3 |
| KVStore /8 | 209.747 | 53.947 | 21.225 | 9.355 | 31 |
| CoffeeCan original | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | Init quota |
| MultiPaxos /12 | 10058.450 | 2149.241 | 382.407 | 76.147 | 37 |

| Current component / complete measured prefix | Dijkstra12 s | KVStore8 s | MultiPaxos12 s |
| --- | ---: | ---: | ---: |
| Fused Next/invariants/canonical/visited | 2.012293 | 1.862749 | 38.169220 |
| Accepted output/compaction kernels, excluding generation counters/input indices | 0.001049 | 0.001234 | 0.005401 |
| H2D device activity | 0.000161 | 0.000316 | 0.000618 |
| D2H device activity | 0.000249 | 0.000567 | 0.001385 |
| Separate Next/IR, compare, selection, FP64, digest, visited probe | UNKNOWN | UNKNOWN | UNKNOWN |
| Separate native commit / host wait | UNKNOWN | UNKNOWN | UNKNOWN |

Transfers are device activities, not host waits or complete JNI marshalling.
Inclusive JNI, nested clocks and CUDA activities are not added together.
MultiPaxos's profiled layer12 reports JNI10077.845 ms, CPU accepted checks409.530 ms,
layer10487.445 ms, fused10058.450 ms; no CSR is active. Accepted compression or
PCIe device transfer cannot explain the tens-of-seconds observed gap here.

A separate single-process CPU diagnostic (not ordinary timing medians) sums
evaluator Next/FP64+visited/invariants/labels-graph seconds to
Dijkstra0.043479/0.008557/0.028000/1.027499,
KVStore0.156963/0.191129/3.455108/1.436800,
MultiPaxos0.905642/1.159104/0.378620/0. These expose a real confounder:
KVStore CPU property evaluation and Dijkstra temporal ingestion are important,
while MultiPaxos has no temporal graph cost to accelerate. Same property names
do not imply identical work distribution between implementations.

## Canonical/compare attribution and its current limit

Actual source chain in `tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu`:
`genericResidentStepKernel -> gpuTlaNextNestedCandidate ->
checkedStateFingerprint -> semanticCanonicalFingerprint -> permutation selection
with semanticCompare -> separate semanticValueFingerprint FP64/digest walks ->
semanticFindOrInsertFingerprint`.
Within each walk, set cardinality/dedup and next-element selection rescan values;
function/record pair selection repeatedly selects sorted domains/field names.
Their nested comparisons are part of both walks. CPU Set/FcnRcd/Record
fingerprinting normalizes objects and can reuse ordering; CPU has no GPU digest.

Relevant current lines: set selection1649, set cardinality1689, function pair1723,
record pair1794, recursive compare1830, value fingerprint2027,
canonical selection2110, visited5695. CPU ModelValue fingerprint361,
UniqueString fingerprint251, Record fingerprint691, TLCStateMut fingerprint171.
The future ordering optimization must preserve distinct FP64/digest serialization,
permutation selection, errors and all stable-ID/commit/check semantics.

The new read-only observer preserves concrete candidate source/action/target
labels in `samples.tsv`, selects up to16 per action/layer and repeats all selected
inputs to512 on128x4 geometry. Full and identity-only modes are isolated; neither
feeds visited or model exploration. It instruments compare count/depth and
nested selection/FP64/digest cycles in an external copy. The first current
Dijkstra input fails the independent TLC FP64 assertion:

```text
id=3ca23689e8e8cb4ad6149d51f31e2308068095981f54548ad7b4c88952923d43
depth=1 mode=full valid=1
gpu_fp=057fc8e10a8f1c67 expected=0650c69916654253
digest=c1dbb272d2a7b3e2
```

The first attempt and a fresh diagnostic-message build both exit1; no current
replay timing is accepted. `GpuCheckedSemanticDeviceTest`, compiled from the
existing test sources and using the production JNI library, independently fails
its first canonical assertion (expected2457525780375892888,
actual1813854844507388163). That fixture requests the older semantic placement,
not unified BFS; it exercises the shared production canonical helper. It cannot
validate unified exploration, but confirms this is not solely a replay-hook issue.

Source shows a concrete incompatibility: current ModelValue serialization writes
tag21 then `semanticFpString` (tag3, length, characters); CPU writes tag21 then
`UniqueString.fingerPrint`, which extends the intern token. This is a byte-stream
difference before any collision question. It does not itself prove a lost state
in the compared prefixes, nor mean pair identity is structurally exact. No
oracle assertion was weakened, no alternate CPU recomputation substituted for
native output, and no production identity behavior changed to obtain a pass.

Historical same-candidate evidence can inform the next experiment, but cannot
fill today's UNKNOWN fields. The later validated fixed512 replay found:

| Historical later runtime / fixture | us/candidate | ns/logical byte | Median compare calls | FP64 / digest compare calls |
| --- | ---: | ---: | ---: | ---: |
| Dijkstra12 | 4.043 | 5.536 | 136 | 68 /68 |
| KVStore8 canonical-only | 60.371 | 26.497 | 272 | 130 /130 |
| CoffeeCan isolation4 | 0.122 | 2.035 | 0 | 0 /0 |
| MultiPaxos12 | 506.809 | 101.417 | 1039 | 514 /514 |

Those replay observation overheads were10.62/3.82/2.12/3.79%, respectively.
Sparse historical fused sampling covered only selected lanes; comparison cycles
were sampled, many were unclassified. Neither those thread-cycle fractions nor
this isolated replay table can be scaled into current fused wall fractions.
Today's observer perturbation is NOT_VALIDATED because its oracle failed.

## Correctness, retained failures and acceptance boundary

The new CPU evaluator and actual GPU frontier dump every accepted state in
layers0..12 (Dijkstra/MultiPaxos),0..8 (KVStore). Equality normalizes full
mathematical values, including tuple/function/record equivalence and
interval/set equivalence, and all symmetry representatives; full sorted records
are compared byte-for-byte, not counts or a summary hash. All layers pass:
Dijkstra981498 bytes, KVStore19028849, MultiPaxos124196736. Initial attempts that
compared raw interval-function versus explicit-function encodings are preserved
as failed oracle development attempts, not silently claimed runtime defects.
Three host equivalence/inequality/framing tests pass.

Current full previsited candidate/action multiplicity, canonical/permutation
trace and persistent stable-ID trace remain NOT_VALIDATED: the older binary
lacks the later complete diagnostic interface. Accepted-state equality does
not substitute for them. No final temporal conclusion is made on bounded graphs.

Current first-layer memchecks exit0 for all three executed models, zero reported
errors/leaks. Current two-layer initchecks exit99: Dijkstra39, KVStore68,
MultiPaxos6 errors. Logs show uninitialized 8-byte global reads in initial/fused
visited paths. Source allocates digest pages without memset at5349, then uses
atomicExch on that storage at5712; atomic exchange includes a read of the old
value even when ignored by source. This is a concrete source suspect, not
PC-level proof of every reported read in the non-lineinfo measured library.
The failure is not cleared by memcheck, passing state dumps or process exit.

Every setup/validation failure is indexed: ambiguous helper `Set` compile,
earlier prefix-cache initialization assumptions, raw encoding mismatch,
CoffeeCan Init quota, initcheck failures, replay FP failures and production JNI
oracle failure. No sample is discarded post hoc. No racecheck or synccheck
claim is made for today's artifacts. No new production CUDA candidate exists.

## Answers and smallest next experiment

1. **Other three accelerated in the same runtime/check scope?** No valid evidence
   establishes this. Dijkstra is slower too; KVStore has only unaccepted raw
   lower time; CoffeeCan has no original-config pair. Historical other-backend
   anecdotes and failed 2026-10-21 requests cannot explain unified behavior.
2. **MultiPaxos's extra cost?** Device fused value/Next execution is confirmed.
   Larger/deeper values, heavier per-source candidate tails and repeated
   structural ordering are supported mechanisms, not a measured exact division
   between IR, comparisons, FP64, digest and visited. The largest subcomponent
   verdict remains **INCONCLUSIVE**.
3. **How much of the process gap?** The median raw difference is36.289420 s;
   the difference between median layer sums is35.920957 s, about99.0% of it.
   The independently profiled38.169220 s fused sum localizes the region; it is
   not36 seconds of proven removable ordering work. No reliable numeric share
   of the gap is assignable to symmetry, digest or comparison alone today.
4. **Next minimal optimization?** First restore a correctness-accepted current
   baseline: isolate digest-page initialization and reconcile the existing
   canonical FP64 oracle without changing identity by stealth. Reapplying the
   previously validated nested-candidate noinline boundary is a separate known
   candidate for this older tree, not a new discovery. For further optimization,
   test a read-only dual-accumulator fingerprint walk that selects structural
   order once while preserving both byte streams exactly; compare to both
   existing helpers and TLC before touching its production call site. This has
   a concrete duplicate-work mechanism, but no predicted speedup is claimed.

The minimum missing attribution experiment is a correctness-passing replay on
an explicitly selected artifact, followed by a shared-order single-factor
variant and representative source-stratified dynamic IR/compare/allocation
counters. Then require exact candidate/action/state/ID differences, properties,
CSR/fail-stop regressions, artifact-specific sanitizer and balanced ordinary
A/B timings. Do not infer that eliminating symmetry closes the gap.

## Reproduction and files

Use a fresh `/data/tmp` directory; runners refuse existing child evidence paths.
They record actual argv/cwd/environment/timeout, exit code and spawn-to-reap wall.
The following stage commands were executed; individual complete invocations,
including tags for corrected helper attempts, are in `command-index.json`.

```sh
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage prepare
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage probe
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage smoke
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage bench --models Dijkstra KVStore MultiPaxos
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage fixtures
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage cpu-phases --models Dijkstra KVStore MultiPaxos
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage accepted --tag accepted-values-final --models Dijkstra KVStore MultiPaxos
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage memcheck --models Dijkstra KVStore MultiPaxos
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage initcheck --depth 2 --models Dijkstra KVStore MultiPaxos
python3 tools/run_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --stage nvprof --models Dijkstra KVStore MultiPaxos
python3 tools/build_current_canonical_replay.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp
python3 tools/run_current_canonical_replay.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --models Dijkstra
python3 tools/build_current_canonical_replay.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --tag canonical-current-debug
python3 tools/run_current_canonical_replay.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp --binary-root canonical-current-debug --tag canonical-debug --models Dijkstra
python3 tools/summarize_four_model_current.py --out /data/tmp/tlc-four-model-e45f948.p4M4fp
```

The isolated native resource compile and existing device JUnit invocation are
preserved in `nvcc-current-native-resources/command.{json,sh}` and
`existing-device-oracle/command.{json,sh}`. Compilation succeeds; the latter
test exits1. `command-index.json` includes failures and successful compilation,
without calling compile success device acceptance. `final-tool-hashes.json`
and `final-artifact-hashes.json` identify the final helper/classes/executables.
Helper evolution is explicit: baseline probe sources are unchanged from the
initial manifest; diagnostic oracle/runner changes are not retroactively
represented as having been present in earlier processes.

Added files are this report, three bounded/profile fixture Java helpers,
the accepted-state oracle and its host tests, a read-only CUDA replay,
build/replay/experiment/summary Python tools, and evidence parser tests.
No production Java/CUDA, original TLA+/cfg, JAR or repository `.so` changed.
`protected-input-verification.json` checks the original hashes. Final format,
unit tests, Git status and `git diff --check` results are in `status.json`.
No commit, unrestricted MultiPaxos exploration, identity change, capacity
expansion, recovery claim, or production speedup claim is made.
