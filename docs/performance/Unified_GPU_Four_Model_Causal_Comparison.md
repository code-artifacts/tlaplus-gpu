# Four-model comparison and same-candidate causal experiment

Date: 2026-11-08. Current checkout: `clean-master`,
`e45f948822a1b2523b769775a7bbeda6159b2722`.
New evidence: `/data/tmp/tlc-four-model-causal.hrZOfd`.
Rechecked earlier current-binary evidence: `/data/tmp/tlc-four-model-e45f948.p4M4fp`.

## Decision

**The premise is not established:** there is no accepted evidence that all
three other original configurations accelerate on the same unified runtime.
Fresh balanced bounded measurements again find Dijkstra slower, KVStore lower
in raw time, and MultiPaxos substantially slower. Original CoffeeCan3000 Init
exceeds the diagnostic harness quota, so it supplies no end-to-end pair.
Existing current-binary initcheck failures prevent accepting these raw times
as verified model-checking speedups.

MultiPaxos's extra wall time is primarily in layer computation, specifically
the fused device region. A new controlled experiment confirms that **processing
each candidate's nested structure is substantially more expensive**, even at
the same candidate count and grid. In a fixed512 replay, MultiPaxos canonical
FP64+digest takes203.028 ms versus Dijkstra1.841 ms. Omitting only the second,
digest walk reduces MultiPaxos's isolated canonical event by44.06%, with its
FP64 unchanged. This is evidence of an additional required traversal and
repeated ordering, not a production optimization or44% fused-kernel saving.

**The exact largest subcomponent of the production fused kernel remains
INCONCLUSIVE.** These results identify a measurable, falsifiable next code
experiment: share structural ordering between the two fingerprint accumulators.
They do not establish that ordering alone explains the whole CPU/GPU gap.

## Artifact and runtime boundary

The navigator, profiling and model-validation skills were read. No applicable
ancestor/repository `AGENTS.md` was found. Existing dirty/untracked files were
preserved. Production Java/CUDA, models/configs, JAR and repository libraries
were not changed; no Git commit or full MultiPaxos exploration occurred.

The user-requested rollback matters: this current CUDA source has recursive
`semanticCompare`, and lacks the later `gpuTlaNextNestedCandidate __noinline__`
boundary. The previously accepted bounded-workspace/64 KiB/noinline artifact
is a different historical binary. Its approximately25% noinline improvement
and finding that symmetry is insufficient to explain the12-layer gap are
retained, not rerun as new hypotheses. No result extends past layer12;
layer13 exact diagnostic admission remains NOT_VALIDATED.

| Input/artifact actually used | SHA256 |
| --- | --- |
| Existing current JAR | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| Existing current semantic library | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| Current production `GPUCheckedTla.cu` | `2f193e50c38acf52631901865cc1452421c06c40915d88e905f141b02a5c2f3c` |
| New isolated read-only replay executable | `647fd2c9351714333c072fd802fca3f50ddfd0164f6a37b8fe8e986ab6bcde6c` |

`reuse-audit.json` rechecks20 protected production/model inputs,25 saved class/
artifact files and16 fixture files. It also repeats exact byte comparisons of
all previously saved CPU/GPU accepted mathematical state records, with fresh
hashes, rather than assuming the previous PASS. All remain identical. This is
rechecked existing evidence, not a new complete Java build. Ordinary runs load
only the prior isolated helper classes plus the unchanged existing JAR/native
library, using their exact recorded search paths. No overlay runtime JAR is used.
The new replay is compiled into the new evidence directory from a saved copy
of current source plus count-checked observation hooks; it is not a new runtime
`.so`. Original source, diff, build command, ptxas report and harness are saved
under `digest-factor/` and `nvcc-digest-factor/`.

Physical GPU1: Tesla P100-PCIE-16GB, CC6.0,16 GiB,
UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`, driver550.54.15, CUDA12.4.
GPU0's existing Python process was left alone. Ordinary JVM settings are
JDK12, `-Xms128m -Xmx4g -XX:+UseParallelGC`, FP80, one CPU exploration thread.
GPU settings are the same finite diagnostic configuration as the rechecked
baseline: checked-auto/unified, gpu-segmented, batch65536, max/segment131072,
accepted/edge/share262144, output131072, output heap4194304 words,
work extra33554432 words, visited1048576 slots, requested stack98304 bytes,
drain/GC=false, direct labels with CPU SCC/trim. Exact commands retain all
properties, native search paths and the selected GPU. No implicit96-to64 KiB
relabeling occurs: current replay actually queries effective98304; ordinary
processes retain their explicit96 KiB request without a new effective-limit probe.

nvprof12.4 and Compute Sanitizer were actually used on P100. No incompatible
Pascal Nsight Compute collection was attempted. These finite capacities are not
the historical2^26/64 KiB full-run admission configuration or a new admission.

## Historical premise audit

The actual `/data/tmp/unified-baseline-20261021-verified/summary.tsv` and
`docs/gpu-unified-performance-20261021.md` contain no completed speedup samples:

| Historical request/backend | Completion for Dijkstra, KVStore, CoffeeCan3000 | Comparability |
| --- | --- | --- |
| CPU TLC | Each0/1; RMI environment failure before Init | No timing baseline |
| checked-auto host semantic | Each0/1; GPU unavailable, not executed | Not unified execution evidence |
| old GPU semantic | Each0/1; GPU unavailable, not executed | Not current unified |
| unified-before / unified | Each0/1; GPU unavailable, not executed | No successful samples |
| Legacy/safety anecdotes | No successful same-input/same-check series found in the searched reports/manifests | Not accepted unified comparisons |

Original commands/logs/artifact hashes are in the `verified` and `original`
directories. Their scope includes full exploration/final temporal decisions,
`-Xms4g -Xmx160g`, and CLI-disabled deadlock (`-deadlock`); it differs here.
Old JAR hash is `4e5172a3d328f770c1e7db568cce253c5cde4e70a239c16685f1a5a174f15ccc`,
old host/semantic hashes are respectively
`cacd33c035ad086dfb71a2c5278ef329999fddfa4304bcf12361ca830a6a2a4b` and
`19e32bb2cd43941f36e8b18960ed39dcdd1c623666d6cf4d0c021da4e65dd1b6`.
They cannot establish acceleration of today's artifact.

The separate pre-rollback study `/data/tmp/tlc-four-model-20261108` used native
hash `d46885b84be2ac543b056cd8e799c2c2ad41c60612e8ae7041dc4bfdb9809152`:
Dijkstra12 CPU/GPU2.722669/4.684921 s; MultiPaxos12 4.228283/37.107595 s;
KVStore Next2 failed at64 KiB; CoffeeCan Init quota failed. Its existing sparse
timers and fixed-grid replay remain historical evidence. They are not combined
with current timings. Prior provenance verification found1356/1366 hashes still
matching, with nine repository report/tools absent and one adapted helper after
rollback; saved `/data` artifacts were intact. The complete list is in the
earlier evidence root's `historical-provenance-audit.json`.

## Current four-model comparability and timing

Both bounded drivers preserve original Init/Next, original invariant/action
checks, symmetry and deadlock. Compiled invariants are checked per candidate,
host invariants per accepted state. Original temporal labels/graph ingestion
are retained when present, but **neither bounded driver decides final liveness
on an incomplete graph**. CPU membership uses TLC FP64/TreeSet; GPU authority
is `(FP64,digest)` with native stable IDs. Matching finite natural-state sets
does not make pair identity structurally exact or numerically FP64-compatible.

| Original input/config | Actual checked-auto unified/check split | Completed bounded scope | Raw CPU/GPU median s | Acceptance/comparability |
| --- | --- | --- | ---: | --- |
| Dijkstra `MC.cfg` |39 actions; one GPU invariant; one permutation; GPU labels/CSR; deadlock |12 layers; final sources429/candidates1344/accepted546/distinct2181 |2.348920 /4.001725 |Same bounded check scope; accepted-state exact PASS; current initcheck FAIL |
| KVStore `MCKVsnap.cfg` |13 actions; TypeOK GPU, SnapshotIsolation CPU; six permutations; GPU labels/CSR; deadlock |8 layers; final3888/9882/5022/13462 |7.936025 /4.076109 |Same bounded check scope; exact accepted PASS; current initcheck FAIL |
| CoffeeCan `CoffeeCan3000Beans.cfg` |Four actions; GPU TypeInvariant/two action properties; one permutation; temporal labels/CSR |Original Init rejects4097th at harness4096 quota |No pair |NOT_COMPARABLE in this harness; no backend/config substitution |
| MultiPaxos `MultiPaxos_MC.cfg` |Four actions; Linearizability GPU, TypeOK CPU;12 permutations; no temporal/CSR; deadlock |12 layers; final4680/26303/11280/19301 |4.730786 /41.265576 |Same bounded check scope; exact accepted PASS; current initcheck FAIL |

No proof of temporal-property preservation under KVStore symmetry is supplied
by descriptor acceptance. CoffeeCan's model-derived4504500 initial states were
not all enumerated/measured. The4096 quota is a harness restriction, not proof
that the production backend cannot support the model. Its32-real-Init/four-step
CPU fixture is used only for explicitly labeled cost isolation.

Fresh ordinary processes disable candidate traces, sorting, sanitizer, JFR,
detailed timing and resource telemetry. Each includes parsing/IR description,
startup, layer work and cleanup. Four pairs use CPU/GPU, GPU/CPU, CPU/GPU,
GPU/CPU: both starting orders occur twice. The fourth pair was added explicitly
to complete order balance, after the first three; no sample was removed and no
statistical significance is inferred. Timeouts are300 s and detect hangs only.

| Model | Pair/order | CPU s | GPU s |
| --- | --- | ---: | ---: |
| Dijkstra |1 CPU/GPU |2.224884 |4.026506 |
| Dijkstra |2 GPU/CPU |2.472955 |4.378011 |
| Dijkstra |3 CPU/GPU |2.773657 |3.976943 |
| Dijkstra |4 GPU/CPU |2.124027 |3.677049 |
| KVStore |1 CPU/GPU |7.834741 |4.224157 |
| KVStore |2 GPU/CPU |8.037309 |3.975141 |
| KVStore |3 CPU/GPU |8.238700 |4.026261 |
| KVStore |4 GPU/CPU |7.432214 |4.125958 |
| MultiPaxos |1 CPU/GPU |4.676897 |41.258430 |
| MultiPaxos |2 GPU/CPU |5.183591 |41.272722 |
| MultiPaxos |3 CPU/GPU |4.782254 |42.033409 |
| MultiPaxos |4 GPU/CPU |4.679318 |40.769355 |

CPU/GPU ranges are Dijkstra2.124027-2.773657/3.677049-4.378011,
KVStore7.432214-8.238700/3.975141-4.224157,
MultiPaxos4.676897-5.183591/40.769355-42.033409 s. All24 exit0 with bounded
completion and native cleanup markers. The prior18 ordinary samples remain
separate in the earlier report/index; they are not silently pooled or discarded.
These are custom bounded-driver observations, not production TLC speedup ratios.

## Per-layer workload and normalized costs

`analysis.json` contains all36 workload layers (including four CoffeeCan
isolation layers), full per-source nearest-rank p95, action count arrays,
state-type counts, encoded widths/depth, per-source/candidate/byte fused costs,
all fresh ordinary samples and earlier profiled host/device components.
`layers.csv` provides a compact table. `sources.tsv` retains every source's
candidate/action distribution; `samples.tsv` retains concrete source/action/
target strings, not merely changing frontier positions.

Representative final-layer workload:

| Model/layer |Candidates/source median /p95 /max |Candidate bytes /value depth |State structure |Final action candidate counts |
| --- | --- | --- | --- | --- |
| Dijkstra12 |3 /4 /4 |730 /3 |Four functions, no records on average |39-action full array in analysis |
| KVStore8 |2 /3 /10 |2268.743 /4 |Functions, nested sets/records/tuples |0,69,357,647,0,1133,1921,609,1458,2119,1448,121,0 |
| CoffeeCan sample4 |3 /3 /3 |60 /2 |One record/two integers |25,27,26,0; sample only |
| MultiPaxos12 |5 /10 /14 |5021.982 /6 |About nine functions and52 records/candidate, plus sets/tuples |8104,8635,9564,0 |

These independent encoded bytes include8-byte heap words and4-byte roots;
they are not shared transfer bytes, VRAM allocations or memory transactions.
Next/IR table lengths (branch/op/expression/constant words) are
Dijkstra102/522/12942/3212, KVStore80/642/5324/1945,
CoffeeCan76/36/1630/192, MultiPaxos92/1317/27680/6939. **Dynamic** IR
instructions, rejected branches, iterations and allocated words/candidate remain
UNKNOWN; static lengths are not relabeled as dynamic execution counts.

The actual profiled fused intervals below are rechecked current-binary data,
not fresh ordinary timings with a profiler added. Each duration uses its CSV
unit row (Dijkstra/KV ms, MultiPaxos s). All share128-thread blocks; Dijkstra
has two descriptor launches/layer. The profiler's host wait is not transfer time.

| Current profiled final layer |Fused ms |us/source |us/candidate |ns/logical byte |Grid blocks |Fused/profiled layer wall |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Dijkstra12 |250.743 |584.482 |186.565 |255.568 |2+3 |92.2% |
| KVStore8 |209.747 |53.947 |21.225 |9.355 |31 |54.6% |
| CoffeeCan original |UNKNOWN |UNKNOWN |UNKNOWN |UNKNOWN |Init quota |UNKNOWN |
| MultiPaxos12 |10058.450 |2149.241 |382.407 |76.147 |37 |95.9% |

Per-byte rates at different grid sizes are not intrinsic per-byte algorithm
costs. At layer8 Dijkstra and MultiPaxos each execute two blocks total, yet
fused intervals are0.227797/3.366722 s for429/693 candidates. KVStore8 and
MultiPaxos12 have similar31/37-block geometry and3888/4680 sources, but
0.209747/10.058450 s fused time. These observations exclude parallel task count
as the **sole** explanation, without proving occupancy or imbalance irrelevant.
Candidate-count tails are not GPU source execution-time tails.

| Rechecked complete profiled prefix component |Dijkstra12 s |KVStore8 s |MultiPaxos12 s |
| --- | ---: | ---: | ---: |
|Fused Next/invariants/canonical/visited |2.012293 |1.862749 |38.169220 |
|Accepted output/compaction kernels |0.001049 |0.001234 |0.005401 |
|H2D device activity |0.000161 |0.000316 |0.000618 |
|D2H device activity |0.000249 |0.000567 |0.001385 |
|Separate IR/invariant/visited device wall |UNKNOWN |UNKNOWN |UNKNOWN |
|Separate commit/CSR consumer CPU time |UNKNOWN |UNKNOWN |No CSR; commit UNKNOWN |

Host final-layer JNI/accepted-check/drain-wait ms are respectively
Dijkstra271.197/0.001/0.685, KVStore245.520/138.648/0.002,
MultiPaxos10077.845/409.530/0.000258. JNI is inclusive; drain wait is not total
consumer execution. Components and nested clocks must not be added to fused
time to invent an end-to-end total. No detailed timings run in ordinary samples.

The earlier separate CPU diagnostic sums Next/FP64+membership/invariant/
labels-graph seconds to Dijkstra0.043479/0.008557/0.028000/1.027499,
KVStore0.156963/0.191129/3.455108/1.436800,
MultiPaxos0.905642/1.159104/0.378620/0. KVStore's expensive SnapshotIsolation
CPU checks and the production GPU path's dependency-aware invariant cache are
a real backend-work difference even while preserving the property. Dijkstra
has temporal ingestion cost; MultiPaxos does not. Neither difference should be
misattributed to a faster implementation of GPU Next alone.

Static current-source sm_52 compilation reports fused255 registers,
frame62848 bytes, spill stores/loads276/372 bytes; recursive compare frame720
or736 bytes and fingerprint frame520 bytes. The actual P100 may JIT PTX.
These are spill/local-memory clues, not dynamic model-specific traffic evidence.
No claim that a particular array, stack limit or spill count is the bottleneck
follows from this report.

## New single-factor experiment

The read-only executable reuses the production encoding, permutation selection,
structural comparison and fingerprint helper in an isolated translation unit.
One kernel receives the same concrete candidate roots and full permutation
table. It calls `semanticCanonicalFingerprint` with either both output pointers
or a null optional digest pointer. Thus **only the required second walk is
omitted for cost isolation**; symmetry remains enabled in both modes. There is
no Next, visited insertion, stable-ID allocation, graph ingestion or commit.
FP-only results never enter model exploration.

Input strata are the existing original-config CPU evaluator candidate records,
up to16 concrete candidates per action/layer. Every selected occurrence is
retained, including duplicates, then repeated round-robin to512 on a fixed4x128
grid. Final original selections are492/160/48/48 for Dijkstra/KV/Coffee/Multi.
Repetition can affect caches; CPU-evaluated encodings may differ physically
from GPU-generated heaps. This is not a probability sample or full-grid timing.

For each model, three independent pairs run observer-off/on, on/off, off/on.
Inside each process four pair/FP-only repetitions use AB,BA,AB,BA; all events,
including the first, are retained. Instrumentation is optional at runtime;
off/on use the identical executable. Counters cover every compare invocation
in all512 selected lanes, including recursive calls, with no dropped selected
samples. They cover neither all natural candidates nor production Next/visited.
Counts cannot be compared as if identical to the later bounded-workspace
wrapper's counts. Per-lane cycles and nested phase clocks are not grid wall.

|Current read-only final fixture |Pair event ms |FP-only event ms |Paired event reduction |us/candidate |ns/logical byte |Observer overhead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|Dijkstra12 |1.841200 |0.941504 |48.83% |3.596 |4.924 |+10.80% |
|KVStore8 |20.834100 |18.043550 |13.38% |40.692 |17.860 |+10.96% |
|CoffeeCan sample4 |0.063776 |0.038688 |39.47% |0.125 |2.076 |+2.51% |
|MultiPaxos12 |203.028000 |113.555500 |44.06% |396.539 |79.351 |+6.37% |

Each event cell summarizes12 events (four repetitions in three independent
processes) with observation disabled. Full samples/ranges/MAD and per-process
pair deltas are in `analysis.json`; observation overhead is a separate off/on
median ratio. The executable contains observation branches in both modes;
no claim is made about its compiled-layout overhead relative to production.
MultiPaxos paired delta ranges89.320-89.718 ms; paired reduction44.002-44.143%.

|Selected lane comparison counts, median |Total pair |Selection, nested |FP64 walk |Digest walk |Maximum observed compare depth median |
| --- | ---: | ---: | ---: | ---: | ---: |
|Dijkstra12 |136 |0 |68 |68 |2 |
|KVStore8 |619 |351 |130 |130 |3 |
|CoffeeCan sample4 |0 |0 |0 |0 |0 |
|MultiPaxos12 |4196.5 |653 |1782 |1782 |5 |

Column medians need not sum: they are distributions over different candidates.
FP-only retains the same selection/FP64 comparisons and eliminates digest
comparisons, with identical native FP64 on every repeated input. All native
FP64/digest pair outputs also match across repetitions and observer processes.
This establishes duplicate traversal in the helper. It does not establish that
dropping digest is legal, or that a shared traversal will realize this entire
counterfactual saving after register/stack changes.

An aggregate hash is not used as a correctness check: all 884,736
output records (Dijkstra294912, KV196608, Coffee98304, Multi294912) are checked
individually for occurrence/index/mode/layer coverage and native parity. Exact
counts are retained in each completion marker. Metadata truncation, duplicate
index, changed candidate/output and a hidden compatibility-failure exit are
rejected by host tests and the analyzer.

## Correctness failures remain visible

The current ModelValue FP64 stream writes tag21 followed by a tagged string;
TLC extends tag21 with the intern token. Independent TLC/native numeric FP64
checks therefore remain incompatible. The previous production JNI oracle
failure is retained. Every new replay row includes CPU FP64 and equality;
all three ModelValue-containing model replays finish with **exit65** and
`tlc_fp64_compat=FAIL`. CoffeeCan scalar fixtures exit0. This distinct exit is
allowed only as a fully completed **cost isolation observation**, never as a
correctness pass. Original strict oracle assertions were not changed.

All24 new ordinary runs are descriptive observations of the unchanged runtime,
not acceptance of its initcheck failures. Previously saved exact accepted-state
comparisons are rechecked: Dijkstra0..12, KV0..8, Multi0..12 all match full
mathematically normalized records, including equivalent function encodings and
symmetry orbits. This does not verify all previsited action/candidate
multiplicities, canonical/permutation traces or persistent stable-ID traces on
this old binary. Numeric compatibility and collision-exactness are separate.

Current production first-layer memcheck previously passed three models; its
two-layer initcheck failed39/68/6 errors for Dijkstra/KV/Multi. Source allocates
digest pages without memset and subsequently atomically exchanges them, a
concrete uninitialized-read suspect. These are historical results for the same
unchanged measured `.so`, not sanitizer results of the new executable. New
targeted read-only replay memchecks complete through12 for Dijkstra (6.632 s)
and MultiPaxos (485.978 s), both with zero reported memory errors and zero
leaked bytes. Both applications still exit65 for the explicitly retained TLC
FP64 incompatibility; zero sanitizer errors do not turn that into a passing
compatibility test. Exact exit codes are in `status.json` and `memcheck-*`.
No runtime racecheck/synccheck
clearance or full-model correctness is asserted.

## How much is explained, and next code target

Fresh MultiPaxos raw median gap is36.534790 s. The difference between median
layer sums is35.964361 s, about98.44% of that gap. The rechecked profiled fused
sum is38.169220 s out of40.438221 s process time (94.39%). This strongly
localizes the gap to device layer computation. It does not assign38 seconds
to removable fingerprint work.

At equal candidate/grid count, canonical cost per candidate is about110x
Dijkstra and9.75x KVStore; per logical byte it is about16.1x/4.44x respectively.
The value structures, recursive comparisons and second traversal are thus
more than a candidate-count confounder. Exact production-time attribution
among IR, base ordering, canonical choice and visited remains INCONCLUSIVE.
The isolated44.06% digest counterfactual must not be multiplied by fused or
end-to-end time: candidates, heaps, geometry, stalls and compilation differ.
An unmeasured global fraction is not filled with an estimate.

The smallest code optimization target is a **dual-accumulator fingerprint walk
that chooses structural order once**, preserving both existing byte streams,
permutation representative, depth/error behavior, default pair identity and
all check/commit/fail-stop semantics. Falsifiable local expectation: on these
inputs, order-related comparison work from two fingerprint walks should
approach one walk while both outputs remain bit-for-bit identical. Reject the
variant if output/error behavior changes, sanitizer fails, new frame/register
pressure erases savings, or balanced ordinary end-to-end runs fail to improve.
No numeric production speedup is predicted.

Before promotion, establish an explicitly chosen correctness-accepted runtime:
resolve current initialization and FP64-contract/oracle failures without a
silent identity change; then validate the variant read-only, exact natural
candidate/action/state/canonical/permutation/ID differences through12,
property/CSR/fail-stop tests and artifact-specific sanitizer. Measure six
balanced ordinary A/B pairs. Dynamic source-stratified IR/rejected-branch/
allocation counters remain the next attribution experiment if duplicate
ordering proves a small production contribution. No recursion-removal or
symmetry-disable optimization is newly proposed here.

## Reproduction and changes

Use a fresh output directory; existing child directories are never overwritten.
The actual commands executed this follow-up are:

```sh
python3 -B tools/run_four_model_causal.py --out /data/tmp/tlc-four-model-causal.hrZOfd --prior /data/tmp/tlc-four-model-e45f948.p4M4fp --stage audit
python3 -B tools/build_current_canonical_replay.py --out /data/tmp/tlc-four-model-causal.hrZOfd --tag digest-factor --factor
python3 -B tools/run_four_model_causal.py --out /data/tmp/tlc-four-model-causal.hrZOfd --prior /data/tmp/tlc-four-model-e45f948.p4M4fp --stage factor --models Dijkstra KVStore CoffeeCan MultiPaxos
python3 -B tools/run_four_model_causal.py --out /data/tmp/tlc-four-model-causal.hrZOfd --prior /data/tmp/tlc-four-model-e45f948.p4M4fp --stage confirm --models Dijkstra KVStore MultiPaxos
python3 -B tools/run_four_model_causal.py --out /data/tmp/tlc-four-model-causal.hrZOfd --prior /data/tmp/tlc-four-model-e45f948.p4M4fp --stage balance --models Dijkstra KVStore MultiPaxos
python3 -B tools/run_four_model_causal.py --out /data/tmp/tlc-four-model-causal.hrZOfd --prior /data/tmp/tlc-four-model-e45f948.p4M4fp --stage memcheck --models Dijkstra MultiPaxos
python3 -B tools/run_four_model_causal.py --out /data/tmp/tlc-four-model-causal.hrZOfd --prior /data/tmp/tlc-four-model-e45f948.p4M4fp --stage analyze
```

Each child records complete argv, cwd, relevant environment, timeout, wall and
exit in `command.{json,sh}`, `result.json`, `run.log`; `commands.json` indexes
all new commands, including compatibility failures. Earlier commands/failures
remain in the prior root's index. Replays have one-second nvidia-smi clock/
temperature/power/utilization/process samples, separately from unmonitored
ordinary runs. They are not per-event synchronized; unavailable ordinary
telemetry remains UNKNOWN. No other named GPU1 process appears in the replay
samples. Two Dijkstra/KV snapshots report process name `[No data]`; these are
retained as unresolved names in `telemetry-summary.json`, not automatically
classified as competitors or proof of exclusive access. Sampled replay SM
clocks are1328 MHz throughout KV/Coffee/Multi, and405-1328 MHz including
Dijkstra startup. Temperatures37-41 C and power27.59-41.48 W are sampled
replay observations, not ordinary-run telemetry or per-event clocks.
Replay process startup JIT time is retained in
process logs but excluded from CUDA event intervals; the first replay took
59.038 s versus approximately1-12 s warm-cache later processes. That is not
an algorithmic cold-start speedup.

Changes this follow-up: new `GpuCurrentDigestFactor.cu`,
`run_four_model_causal.py`, `test_four_model_causal.py`, this report, and an
explicit optional factor-harness build flag in the existing isolated builder.
The old strict canonical oracle remains intact. No hot-path implementation or
model changes were made. Final format/tests, protected hashes, Git status and
diff checks are saved with structured status and final artifact hashes.
An unrelated untracked `experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg`
appeared during the session; it was preserved and was not selected or modified
by any experiment. Every MultiPaxos command explicitly selects the original
`MultiPaxos_MC.cfg`.
