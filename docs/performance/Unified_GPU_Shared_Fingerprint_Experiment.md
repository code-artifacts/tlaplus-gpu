# Shared FP64/digest traversal: four-model evidence and MultiPaxos experiment

2026-11-08; checkout `clean-master`, HEAD `e45f948822a1b2523b769775a7bbeda6159b2722`.
Evidence directory: `/data/tmp/tlc-shared-fingerprint-20261108` (called E below).

## Decision and scope

**EXPERIMENT_ONLY.** A minimal CUDA candidate shares the structural walk and
semantic ordering used by the two fingerprint accumulators. Four independent
AB/BA/AB/BA pairs reduce MultiPaxos's 12-layer custom-driver process median
from **41.014037 to 25.186436 seconds (38.59%)**. All four pairs improve by
37.86-38.80%. This is an observed bounded end-to-end improvement, not just a
kernel microbenchmark. It is not an accepted production TLC speedup.

The promotion gates are **not all passed**: this rolled-back e45 runtime has
independent numerical TLC FP64 mismatches, FAILED continuation/terminal-commit
defects, and KVStore CSR initcheck errors. Baseline controls reproduce the
continuation and CSR defects. These are retained failures, not reasons to
weaken assertions or accept the candidate. Source changes remain reviewable;
the production JAR and `.so` have not been replaced.

The premise that Dijkstra, KVStore and CoffeeCan3000 all finish faster on this
same unified runtime remains **UNKNOWN / INCONCLUSIVE**. Available complete-run
logs do not substantiate it. The useful transferable mechanism identified here
is eliminating duplicate structural work, rather than importing an unverified
whole-model acceleration ratio.

The requested skills `tla-repo-navigator`, `tla-performance-profiling` and
`tla-model-validation` were used. No applicable ancestor/repository AGENTS.md
was found. Dirty/untracked work, original models/configs and production
artifacts were preserved. No Git commit or full MultiPaxos exploration occurred.

## Important baseline boundary

After the user-requested rollback, current e45 CUDA has recursive
`semanticCompare` and **lacks** the subsequently validated
`gpuTlaNextNestedCandidate __noinline__` boundary. The older approximately25%
noinline result and the finding that symmetry does not explain the whole
12-layer gap remain historical evidence; neither is attributed to this change.
Historical noinline native SHA256:
`d46885b84be2ac543b056cd8e799c2c2ad41c60612e8ae7041dc4bfdb9809152`.

This experiment explicitly requests **98304-byte stack and 1048576 visited
slots**, not 64 KiB and 2^26. The isolated replay queries effective98304.
Ordinary runtime processes have no added effective-limit observer, so their
command request is not described as a newly measured effective limit.
Migration of the new helper onto the validated noinline/64 KiB source is
**NOT_VALIDATED**. We did not mix that binary into A/B or claim its acceptance.

## Original complete-run evidence

`E/full-run-audit.json` retains commands, log hashes, statuses and protected
config hashes. Search covered845 `run.log` files up to16 MiB under experiment
and `/data/tmp`: six full-TLC records, zero successful-completion claims.
Other log names/locations remain UNKNOWN; absence in this search is not a
claim that the user's observed successful runs never occurred.

| Original configuration | Complete CPU/GPU evidence found | Backend/check boundary | Complete-run speedup |
| --- | --- | --- | --- |
| Dijkstra `MC.tla`, `MC.cfg` | Oct21 CPU starts then RMI exception, exit255; GPU runs blocked | CPU vs requested old host/semantic/unified variants; no successful final property decision | UNKNOWN |
| KVStore `MCKVsnap.tla`, `MCKVsnap.cfg` | Same blocked series; current bounded8 is not complete | Current unified: GPU TypeOK, CPU SnapshotIsolation, symmetry6, GPU labels/CSR; final liveness not decided on prefix | UNKNOWN |
| CoffeeCan `CoffeeCan.tla`, `CoffeeCan3000Beans.cfg` | Same blocked series; original diagnostic Init rejects4097th at4096 quota | Current unified descriptor supports invariant/two action properties and temporal labels; no full original Init/graph acceptance | UNKNOWN |
| MultiPaxos original pair | Full GPU intentionally not run | Current unified: GPU Linearizability, CPU TypeOK, symmetry12, deadlock, no temporal CSR | NOT_RUN |

Oct21 original/verified commands and failures are under
`/data/tmp/unified-baseline-20261021-{original,verified}`. Old JAR SHA256
`4e5172a3d328f770c1e7db568cce253c5cde4e70a239c16685f1a5a174f15ccc`,
host library `cacd33c035ad086dfb71a2c5278ef329999fddfa4304bcf12361ca830a6a2a4b`,
semantic library `19e32bb2cd43941f36e8b18960ed39dcdd1c623666d6cf4d0c021da4e65dd1b6`.
Their `-deadlock` CLI switch disables deadlock checking; their full-exploration
timing/check scope differs from the current deadlock-enabled bounded drivers.
Legacy/safety/host anecdotes without completed matching commands/hashes are
not pooled into unified speedup evidence. Final generated/distinct/depth and
property conclusions for the alleged successful complete runs remain UNKNOWN.

## Four-model stage and workload comparison

Rechecked earlier current-e45 evidence is kept separate from the new candidate:
`/data/tmp/tlc-four-model-e45f948.p4M4fp` and
`/data/tmp/tlc-four-model-causal.hrZOfd`, with details in
`Unified_GPU_Four_Model_Current_e45f948.md` and
`Unified_GPU_Four_Model_Causal_Comparison.md`. These custom bounded drivers
retain original checks and temporal graph ingestion, but make no final liveness
claim for truncated graphs. CPU uses TLC FP64 membership; GPU uses pair identity
and stable IDs. Equal finite natural-state sets do not equate those contracts.

| Model / finite range | CPU / GPU process median s, earlier four balanced pairs | Final sources / candidates / accepted | Duplicate rate | Candidates/source median /p95 /max | Bytes/candidate; value depth; permutations |
| --- | ---: | --- | ---: | --- | --- |
| Dijkstra12 | 2.348920 /4.001725 | 429 /1344 /546 | 59.38% | 3 /4 /4 | 730;3;1 |
| KVStore8 | 7.936025 /4.076109 | 3888 /9882 /5022 | 49.18% | 2 /3 /10 | 2268.743;4;6 |
| CoffeeCan3000 | no accepted pair | original Init quota4096 rejects4097th | UNKNOWN | UNKNOWN | original UNKNOWN |
| MultiPaxos12 | 4.730786 /41.265576 | 4680 /26303 /11280 | 57.12% | 5 /10 /14 | 5021.982;6;12 |

CoffeeCan's32-real-Init/four-step **isolation fixture** has27 sources,78
candidates,25 accepted at step4, candidate count median/p95/max3/3/3,
60 encoded bytes, value depth2, one record/two integers, one permutation.
The original model has4504500 possible initial states; that count is model
derived, not a completed enumeration or a production-capacity measurement.
Its isolated fixture cannot establish original-config end-to-end acceleration.

MultiPaxos candidates average about9 functions and52 records, versus Dijkstra's
4 functions/no records. Final action counts are8104,8635,9564,0. KVStore's
13-action counts are0,69,357,647,0,1133,1921,609,1458,2119,1448,121,0;
Coffee isolation counts25,27,26,0. Complete Dijkstra39-action counts and every
source/action distribution are in the earlier `analysis.json`, `sources.tsv`
and concrete `samples.tsv`. Candidate identity is concrete source/action/target,
not a possibly changing frontier ordinal.

Static IR branch/op/expression/constant word counts are Dijkstra102/522/12942/3212,
KVStore80/642/5324/1945, Coffee76/36/1630/192, Multi92/1317/27680/6939.
Dynamic instructions, failed branches, loop iterations and allocated words per
candidate remain UNKNOWN. Static lengths are not dynamic instruction counts.

Earlier separately profiled prefix totals (seconds; not ordinary medians):

| Phase | Dijkstra12 | KVStore8 | MultiPaxos12 | Coffee original |
| --- | ---: | ---: | ---: | --- |
| CPU evaluator Next | .043479 | .156963 | .905642 | UNKNOWN |
| CPU fingerprint + membership | .008557 | .191129 | 1.159104 | UNKNOWN |
| CPU invariants | .028000 | 3.455108 | .378620 | UNKNOWN |
| CPU temporal labels/graph ingestion | 1.027499 | 1.436800 | 0 | UNKNOWN |
| GPU fused Next/invariants/canonical/visited | 2.012293 | 1.862749 | 38.169220 | UNKNOWN |
| GPU accepted output/compaction kernels | .001049 | .001234 | .005401 | UNKNOWN |
| GPU H2D /D2H activity | .000161 /.000249 | .000316 /.000567 | .000618 /.001385 | UNKNOWN |
| Final SCC for these prefixes | NOT_REQUESTED | NOT_REQUESTED | inactive | UNKNOWN |

Separate GPU Next/IR, selection, FP64, digest and visited wall components are
UNKNOWN. These nested operations are contained in fused time. CPU phase sums
exclude startup and are not interchangeable with total process time. Device
transfer events exclude JNI marshalling/host waits. No nested durations are
added to their parents.

| Earlier final-layer fused cost | ms | us/source | us/candidate | ns/logical encoded byte | Grid, block128 |
| --- | ---: | ---: | ---: | ---: | --- |
| Dijkstra12 | 250.743 | 584.482 | 186.565 | 255.568 | 2+3 |
| KVStore8 | 209.747 | 53.947 | 21.225 | 9.355 | 31 |
| MultiPaxos12 | 10058.450 | 2149.241 | 382.407 | 76.147 | 37 |
| Coffee original | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | Init quota |

At similar KV/Multi grids31/37 blocks, Multi's per-candidate cost is about18x
greater. This is evidence against candidate count alone explaining the gap;
it is not a same-input causal experiment. Candidate-count tails are measured,
but full-grid thread-time tails and actual occupancy remain UNKNOWN. All use
128-thread blocks/255 registers. Continuous device telemetry was disabled in
ordinary runs; before/after temperatures/clocks/power/processes are saved, and
cannot reconstruct in-run ranges or prove no transient competition.

KVStore's CPU invariant phase is substantial. The GPU host checker uses an
existing proved-pure `SnapshotIsolation` projection cache (dependencies `[ops]`,
capacity8192), with native candidate/check division retained. Dijkstra pays
temporal graph work; Multi has no temporal graph to accelerate. Coffee's tiny
scalar state suggests different per-candidate cost, but without complete-run
evidence its total-time benefit cannot be assigned to a measured stage.

## Mechanism ranking and same-candidate causal test

1. **Shared structural traversal/order for FP64 and digest: implemented.**
   The original helper walks both streams separately. Set cardinality/next,
   function domain ordering and nested semanticCompare are repeated even after
   choosing a permutation. Earlier Multi sample compare medians were total4196.5,
   selection653, FP walk1782, digest walk1782 (instrumented samples, not whole-grid
   wall). The isolated digest-omission experiment gave about44% canonical-event
   reduction with FP unchanged; it was only an isolation probe, never visited
   input or a valid alternate identity mode. Keeping both streams but sharing
   their ordering is the first falsifiable production candidate.
2. **Reuse/caching of ordered structures beyond these two walks:** not
   implemented. Possible additional gain remains UNKNOWN; would need bounded
   storage/lifetime/error proofs. It overlaps the first mechanism and its
   potential must not be added to measured savings.
3. **Action/source task reorganization:** not implemented. Larger count tails
   and small early grids are real, but dynamic IR/thread tail attribution is
   insufficient. Expected end-to-end seconds saved remain UNKNOWN.
4. **Transfer/compaction or temporal acceleration:** measured GPU activity is
   milliseconds in Multi, so these cannot explain tens of seconds. Multi has
   no original CSR/SCC workload; other models' benefits here do not transfer.

New replay uses exactly the same512 encoded candidate inputs for both helpers,
4 blocks x128 threads, four internal AB/BA repetitions, actual production
canonical/permutation/compare functions and both output accumulators. Less than
512 originals are explicitly repeated to hold grid/work count constant. No
Next, visited update, frontier advancement or property bypass is involved.
Only one independent replay process/model was run; this controls candidate
content, not a population estimate of whole-grid cost.

| Final sampled layer | Original pair event ms | Shared pair event ms | Reduction | Original/shared us per replay candidate |
| --- | ---: | ---: | ---: | --- |
| Dijkstra12 | 1.790865 | .901600 | 49.66% | 3.498 /1.761 |
| KVStore8 | 20.244500 | 17.444250 | 13.83% | 39.540 /34.071 |
| Coffee isolation4 | .064320 | .039024 | 39.33% | .126 /.076 |
| MultiPaxos12 | 201.241500 | 112.319500 | 44.19% | 393.050 /219.374 |

These are event duration divided by512, not individual thread latencies. All
native FP64/digest pairs match the unmodified helper exactly across49152,
32768,16384,49152 output rows respectively. Every record, cycles, concrete ID
and event is saved in `E/replay-*.tsv`. Replay exits are65,65,0,65 because the
independent TLC **numerical FP64** check fails on the three structured models.
That compatibility failure is not converted to PASS by native pair parity.

## Code and preservation argument

`GPUCheckedTla.cu` adds `GpuSemanticFingerprintPair` and
`semanticValueFingerprintPair`, then selects it in `semanticCanonicalFingerprint`
only when a digest is requested. One recursive semantic walk updates separate
FP64/digest accumulators. Bool/int/model/string/set/interval/tuple/function/record
tag/order handling is preserved. Unicode preserves distinct streams: FP64 uses
the low UTF16 byte; digest uses both bytes. Depth rejection remains128. The
fingerprint-only helper is unchanged. There is no new global workspace, cache,
permutation shortcut, visited key change or native/Java commit change.

A separate common repair zeroes visited digest pages after allocation, because
the production atomic exchange reads the previous value. **Both baseline and
candidate contain this repair**; it is not attributed to the optimization.
Their source diffs are saved. It fixes the digest-page initcheck issue, not the
remaining CSR packet issue found below. No second performance mechanism was added.

`tools/GpuSharedFingerprint.cuh` is the isolated build template;
`GpuSharedFingerprintReplay.cu`, `GpuSharedFingerprintHost.cpp` and
`test_shared_host.py` exercise actual extracted production helpers.
`build_shared_trace.py` adds bounded diagnostics only to a separate `.so`;
`GpuSharedCandidateOracle.java` evaluates exact TLC per-action successors and
permutations. `GpuSharedRuntimeChecks.java` and `GGpuShared*` fixtures test
existing property and failure paths. The ordinary candidate has no trace hooks.
`run_shared_{fingerprint,acceptance}.py`, `check_shared_trace.py`,
`test_shared_trace.py`, `summarize_shared_fingerprint.py`,
`audit_shared_evidence.py` and `finalize_shared_evidence.py` preserve raw
commands, comparison integrity, failed attempts and provenance.

## Artifact-specific correctness and failure gates

| Gate / actual workload | Result, exit code | Evidence / boundary |
| --- | --- | --- |
| Host helper parity, integer/Unicode/nesting/depth128 boundary | PASS,0;168 cases,94 rejects | `host-pair-test-linked`; extracted production helpers, linked UBSan; not TLC oracle/device proof |
| Native same-candidate FP64+digest parity | PASS for every output | `shared-replay-*`; independent numeric TLC compatibility separately FAIL65 except scalar Coffee0 |
| Multi1-12 full candidate multiset and selected permutation | PASS,0,177.502s | `exact-12-v2`; independent TLC evaluator, all source/action/concrete target records, duplicates, canonical value/order |
| Stable IDs, source coverage, accepted once | PASS in that diagnostic run | Positive/injective/persistent IDs; full target identity relation, no CPU ID-number comparison |
| Ordinary candidate accepted0-12 vs fresh CPU exploration | PASS, both0 | `fresh-cpu-values`, `accepted-candidate-00`, `fresh-accepted-comparison.json`; byte-for-byte mathematical-state equality |
| Trace integrity and corruption tests | PASS | `trace-integrity.json`;5000-record duplicate fixture, truncation/missing/extra/sequence/ID-change/duplicate-accept rejection |
| Existing symmetry/multiple Init, host-action/stuttering, host-label CPU SCC | PASS,0 each | `acceptance-regress.json`; no new full-model claim |
| Existing GPU and accepted CPU invariant violation | PASS,0 each | Initial failing layer does not commit; continuation tested separately below |
| Actual GPU/CPU action violation with already visited target | Detection PASS; whole test FAIL1 | `targeted-{gpu-action,host-action}`; continued step can mutate depth before raising |
| Accepted host check, visited-full capacity | Detection PASS; whole test FAIL1 | `targeted-{accepted,visited}`; FAILED continuation defect also in baseline controls |
| FAILED rejects step/drain without publication | FAIL,1 | `continuation-detail-*`: step reports FAILED yet depth1->2; test stops at first failed assertion, drain protection not established |
| Empty terminating layer commits once | FAIL,1 | `targeted-fair-empty-original-fixture`, baseline control also fails; repeated terminal step advances depth |
| Actual async GPU-label CSR -> CPU SCC/tableau | PASS,0 | Existing `GGpuFairnessLabelsSmall` fixture:2vertices/2edges,2submitted=2completed; independent CPU final result0 agrees |
| Independent nested ModelValue numerical TLC FP64 oracle | FAIL,1 | `regress-independent-nested-fp64`: expected2457525780375892888, actual1813854844507388163; pre-existing compatibility issue |
| Candidate memcheck Multi8 | PASS,0,289.980s | `candidate-memcheck-08`, zero errors/leaks; ordinary candidate, not diagnostic `.so` |
| Candidate memcheck GPU labels/async CSR/SCC | PASS,0,1.419s | `candidate-memcheck-fair-live`, zero errors/leaks |
| Candidate initcheck Multi2 | PASS,0,76.098s | `sanitize-candidate-00-initcheck`, zero errors after common digest initialization repair |
| Candidate and baseline initcheck KV2 | FAIL,99 both | Four uninitialized cudaMemcpy-source accesses each, `gpuSegmentPublishCsr`; ordinary completion does not override sanitizer failure |
| New candidate racecheck/synccheck; heap/frontier/commit failure injection | NOT_VALIDATED /NOT_RUN | Do not inherit later binaries' results or unavailable e45 hooks |

The first exact-trace attempt used a wrong branch/action mapping; it failed
without a success result. The corrected oracle independently compiles each TLC
action to map flattened branches, then reruns all12 layers from Init. Comparing
old differently normalized accepted files also failed; a fresh independent CPU
run resolved the representation mismatch, without changing model semantics.
Early live fixtures correctly failed admission because they selected CPU
labels; they are not counted as GPU-CSR passes. The existing original fairness
fixture supplies the actual GPU-label path. Initial host linking failed due
to absent `-lubsan`; the final successful link records the exact available
UBSan library. All such attempts remain in `failed-attempts.json` and the
command index, including failed baseline controls and model admission failures.

Exact normalization writes the complete sorted per-source/per-action concrete
target multiset to CPU and GPU files, compares every byte, and only then records
SHA256. It does not replace equality with a hash. Native traces retain roots,
heaps, source/target values, FP/digest, selected permutation, IDs and acceptance.
The trace has131072-record/512 MiB snapshot limits for this bounded fixture;
unsupported relation-package branch layouts explicitly fail. This isolated
diagnostic facility does not supersede the later historical paged trace system.

Full1-12 totals and layer statistics are in `layers-shared.csv` and
`summary-shared.json`; target-ID integrity counts19300, plus the initial-only
identity gives19301 cumulative identities. No numerical FP64 compatibility,
structural exactness or arbitrary-scheduling safety is inferred from this.

## Balanced ordinary performance experiment

GPU1 P100-PCIE-16GB, CC6.0, UUID
`GPU-6f261a03-be26-9ada-9586-97a95176ce4d`, driver550.54.15, CUDA12.4,
JDK12 `-Xms128m -Xmx4g -XX:+UseParallelGC`, original MultiPaxos config, FP80,
one CPU exploration thread. GPU0's existing Python process was left alone.
P100-supported nvprof and Compute Sanitizer were used, not unsupported Nsight
Compute. Default sm52/PTX build may be JITed on P100; compiler resource reports
are not dynamic measurements of local-memory traffic.

`bench-protocol.json` fixes four pairs AB/BA/AB/BA before execution, independent
processes,300s hang timeout, all samples retained. Trace, external sorting,
sanitizer, JFR, detailed per-stage timers and resource sampling are disabled.
Only the driver's layer wall timestamps/counts remain. Every sample exits0,
finishes exactly12 bounded layers, records matching counts and native cleanup.

| Pair/order | Baseline process s | Candidate process s | Saved s | Reduction |
| --- | ---: | ---: | ---: | ---: |
| 0 A/B | 41.056911 | 25.287631 | 15.769280 | 38.408% |
| 1 B/A | 41.269537 | 25.644043 | 15.625493 | 37.862% |
| 2 A/B | 40.613849 | 25.085241 | 15.528607 | 38.235% |
| 3 B/A | 40.971163 | 25.074582 | 15.896581 | 38.799% |
| Median | 41.014037 | 25.186436 | paired15.697387 | median-ratio38.59% |
| Range | 40.613849-41.269537 | 25.074582-25.644043 | 15.528607-15.896581 | no discarded slow sample |
| Median absolute deviation | .149187 | .106524 | | descriptive, not population confidence interval |

Per-layer ordinary wall medians and throughput (four runs/artifact):

| Layer | Sources | Candidates | Accepted | Cumulative identities | A ms | B ms | A/B candidates/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 6 | 2 | 3 | 201.326 | 190.229 | 29.82 /31.64 |
| 2 | 2 | 8 | 3 | 6 | 147.130 | 124.865 | 54.37 /64.07 |
| 3 | 3 | 10 | 8 | 14 | 219.334 | 177.391 | 45.60 /56.37 |
| 4 | 8 | 27 | 14 | 28 | 453.582 | 349.058 | 59.53 /77.35 |
| 5 | 14 | 56 | 26 | 54 | 901.571 | 686.891 | 62.11 /81.53 |
| 6 | 26 | 119 | 55 | 109 | 1619.553 | 1151.921 | 73.48 /103.31 |
| 7 | 55 | 281 | 132 | 241 | 2389.216 | 1575.540 | 117.61 /178.35 |
| 8 | 132 | 693 | 331 | 572 | 3388.970 | 2138.912 | 204.49 /324.00 |
| 9 | 331 | 1726 | 814 | 1386 | 4613.420 | 2865.276 | 374.13 /602.39 |
| 10 | 814 | 4279 | 1955 | 3341 | 6378.466 | 3669.948 | 670.85 /1165.96 |
| 11 | 1955 | 10536 | 4680 | 8021 | 8900.410 | 4741.831 | 1183.77 /2221.93 |
| 12 | 4680 | 26303 | 11280 | 19301 | 10372.212 | 6022.943 | 2535.99 /4367.25 |

`summary-shared.json` retains every individual layer/time/throughput sample,
not just these medians. Median sum of layer walls39.598692->23.729497s;
process startup/cleanup are included in41.014037->25.186436s. This was not a
controlled cold-JIT/cache experiment: fresh process does not imply cold disk
or CUDA JIT cache. CPU was not rerun in this optimization A/B series; the
earlier CPU bounded reference is separate, not a new formal CPU/GPU ratio.

## Separate device attribution

One fresh nvprof process/artifact plus the existing Java layer timer, retained
separately from all eight ordinary samples:

| Measured interval over12 layers | Baseline s | Candidate s |
| --- | ---: | ---: |
| Profiled process wall | 41.162 | 25.386 |
| Fused kernel sum | 37.933299 | 22.599734 |
| Inclusive JNI/native wall | 37.987420 | 22.662211 |
| Accepted CPU check wall | .980338 | 1.053712 |
| Layer wall | 38.970030 | 23.717802 |
| H2D activity | .000631 | .000626 |
| D2H activity | .001389 | .001384 |
| Mark accepted | .004022 | .004009 |
| Final-layer fused | 9.819246 | 5.467586 |

The fused saving15.333565s closely tracks the ordinary paired15.53-15.90s
process saving. Fused is92.2%/89.0% of these profiled process walls, or97.3%/
95.3% of profiled layer sums. Final layer fused is9.819246/5.467586s on the
same37x128 grid. This supports a real hot-path effect, not a transfer or CSR
improvement. JNI includes kernel/wait; it must not be added to kernel duration.
Profiler intervals are not nested clock64 sums and have no dropped sample
buffer; launch counts are12 each. Detailed separate compare/IR wall remains
UNKNOWN. Profiling overhead for this one run is approximately+.148/+.200s
relative to ordinary medians, not a statistically isolated overhead estimate.

Static sm52 fused frames remain62848 bytes,255 registers,276-byte spill stores/
372-byte spill loads for both builds. Identical static reports do not exclude
JIT or call-layout effects. Same-candidate replay establishes less redundant
work and preserved output; it does not prove every15.3 saved seconds is solely
semanticCompare rather than other compiler consequences. The remaining
22.6 fused seconds and full GPU/CPU gap are not explained completely.

## Reproduction, hashes and next admission

All child commands with complete argv, environment, timeout, result/exit code,
wall time and log hash are indexed in **`E/command-index.json`**. Failures are
also in `failed-attempts.json`; source/class/library hashes and protected-input
checks are in `final-provenance.json`, decisions in `status.json`. Existing
raw/normalized evidence is retained; do not rerun into populated directories.
The final index contains88 controlled child invocations, including31 nonzero
attempts (oracle incompatibilities, failed assertions/admission and initial
build attempts). Final9 evidence-tool unit tests, trace integrity, Python syntax
and `git diff --check` all exit0. All20 protected inputs/artifacts match their
saved hashes. The final GPU1 snapshot reports2 MiB and no compute process;
GPU0's pre-existing Python allocation remains1910 MiB. This is a cleanup
snapshot, not an in-run peak or a general leak-safety proof.

Main commands executed (replace E with a new empty `/data/tmp/...` for a new
experiment and retain a saved unmodified e45 source):

```sh
python tools/run_shared_fingerprint.py --out E --stage prepare --source E/baseline-original.cu
python tools/run_shared_fingerprint.py --out E --stage replay
python tools/run_shared_fingerprint.py --out E --stage replay-run
python tools/run_shared_fingerprint.py --out E --stage build
python tools/build_shared_trace.py --out E
python tools/run_shared_acceptance.py --out E --stage compile --tag=-v2
python tools/run_shared_acceptance.py --out E --stage exact --tag=-v2
python tools/check_shared_trace.py E/exact-12-traces-v2 --layers 12 --output E/trace-integrity-final.json
python tools/run_shared_acceptance.py --out E --stage regress
python tools/run_shared_acceptance.py --out E --stage targeted
python tools/run_shared_acceptance.py --out E --stage sanitizer --tool memcheck --depth 8
python tools/run_shared_acceptance.py --out E --stage sanitizer --tool memcheck --case fair-live
python tools/run_shared_acceptance.py --out E --stage sanitizer --tool initcheck --depth 2 --model KVStore
python tools/run_shared_acceptance.py --out E --stage sanitizer --tool initcheck --depth 2 --model KVStore --artifact baseline
python tools/run_shared_fingerprint.py --out E --stage bench --rounds 4
python tools/run_shared_fingerprint.py --out E --stage profile
python tools/summarize_shared_fingerprint.py --out E
python tools/finalize_shared_evidence.py --out E
```

The script commands are entry points; the authoritative **actually executed**
commands, including final host-link flags, targeted fixture cases, fresh CPU
oracle, offline trace checker and separate failed attempts, are the child
`command.json` records and the command index. Trace runs additionally set
`TLC_SHARED_TRACE_DIR=E/exact-12-traces-v2` (now explicitly indexed); this
diagnostic-only variable was not included by the older generic env logger.
`manifest.json` initially described three pairs; the final before-run
`bench-protocol.json` supersedes that with the balanced four-pair schedule.

Both native builds use nvcc12.4 `-O3 -lineinfo -std=c++17 -Xptxas=-v -shared
-Xcompiler -fPIC` and JDK12 JNI include paths, default architecture. Exact
build commands/ptxas output are saved. Java builds compile only test/helper
classes from current source into isolated directories with `-implicit:none
-sourcepath ''`, using the unchanged baseline JAR and hashed JUnit dependencies.
This is **not a complete Java source build or an overlay runtime JAR**. The
three ordinary-driver classes loaded from the earlier isolated directory match
fresh current-source class hashes exactly; no inherited sanitizer results are
assigned to the new native library.

| File | SHA256 |
| --- | --- |
| Protected production JAR | `bf2a032139dd65cc082fd53d32a29be0e8eb62c1607b0e3e2741d9b9d8492383` |
| Protected production semantic `.so` | `e17a8d3ed82ee4a852b03ba7e14b0676d9aca437d51a59604a397f87d7077d0f` |
| Original saved e45 CUDA | `2f193e50c38acf52631901865cc1452421c06c40915d88e905f141b02a5c2f3c` |
| Baseline CUDA, common initialization repair | `4462a83da9a66e5b36ad4a76554f40d7e51a643b5fc042bf91f972b8e30ac5a9` |
| Baseline isolated `.so` | `ca30d1466f9a9b7a7affedca313c9617a103d44ab1e1e3c19334c470306fa0e5` |
| Candidate CUDA, equal to working source | `7b74bce3cb5f781425a3da440774b62dc25f87c1541ac7758c0c8242bbde4d66` |
| Candidate isolated `.so` | `c1891a37dd471f93ad4a1592f3b343821669ff732ca28905e4f164c747ed661d` |
| Diagnostic candidate `.so` | `ac4bb485740b8bc851e3b6d6e23262ca89f925eafbbe4bc04973cf143e7063c3` |

The first next task is to select/restore a source-consistent validated baseline,
resolve the numerical-FP64 contract/oracle failure and the fail-stop/CSR gates,
then port **only** the shared walk onto the noinline/64 KiB implementation.
Repeat exact12-layer differential, property/CSR/failure and artifact-specific
sanitizer gates, followed by the same paired ordinary experiment. No further
optional performance variants or larger workloads are justified here.

Expected effect to falsify: the unchanged-identity shared walk should lower
same-candidate canonical pair cost and fused/total12-layer time without changing
one complete candidate record or accepted identity. This has experimental
support on e45; the size of the gain on the newer baseline is UNKNOWN. Until
those gates pass, retain this candidate for experimentation only. Complete
MultiPaxos GPU exploration remains NO-GO.
