# normalized64 visited without resident digest pages

2026-11-13. Evidence: `/data/tmp/tlc-normalized64-nodigest-20261113`.
This document records an isolated storage-layout experiment. Full MultiPaxos
exploration remains **NO-GO**. Decision: **EXPERIMENT ONLY; no candidate enablement
command**. Correctness and actual savings pass within the recorded scope, but the
normalized MCno and Coffee slice performance confidence gates remain NOT_VALIDATED.

## Baseline and scope

HEAD `db20d2720bd9376c3024454b01f7d8b3749b713d`, branch `clean-master`, plus
the existing dirty/untracked legacy64 and normalized64 work. No applicable
AGENTS.md was found in ancestors or the checkout. The repo navigator, performance
profiling and model validation skills were read. Their generic fallback suggestion
does not override this task's fail-stop requirement.

Frozen baseline: `/data/tmp/tlc-normalized64-20261112/final-sm60`.

| Item | SHA256 |
| --- | --- |
| Baseline current.jar | `9a64974d93419285672f1bd073bc1cfe3a7e3d88cfab470d7023457113a536a8` |
| Baseline semantic .so | `39eb49c83bc374650662a2dc7d2c1edfbda1c6443d0fb2bbd28aea583025dc6c` |
| Baseline CUDA source | `67df5f11df4a5e885bee58eb527a72c46a32ffbb94c521db61cb8b26343c0058` |
| Candidate current.jar | `8923791d9e842779f311095e6753e1875ab26959919cc31dbcbd633d46e7fcae` |
| Candidate semantic .so | `3115022d1780afb7ac0884ef56a509ac8797d4101ecb7cb873ad231d4e3927bd` |
| Candidate CUDA source | `511d962a3f079251152751ab4f1454e1c776d5bc4205d7d005a76182b5904195` |

GPU1: Tesla P100-PCIE-16GB, UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`,
driver550.54.15, CUDA12.4, JDK12. GPU0 has an unrelated Python workload and is
untouched. Initially GPU1 had an existing user Java process; no experiment ran
there until the user released it. Neither existing process was terminated by this task.

Build: all production Java rebuilt with `javac --release 11 -encoding UTF-8 -g`;
only non-class JAR resources reused. Native: `nvcc -O3 -lineinfo -std=c++17
-Xptxas=-v -gencode=arch=compute_60,code=sm_60 -shared -Xcompiler -fPIC`.
The diagnostic library is separately built and never used for performance samples.
No production JAR/.so is replaced, no Git commit, no full exploration.

The original MCno configuration retains two invariants and deadlock checking;
it has no SYMMETRY/VIEW/temporal property. Normalized hash events, the hash
algorithm, zero-key support and the probabilistic collision boundary are unchanged.
The default and legacy64 retain their key+digest+ID storage and identity behavior.
Snapshot-isolation cache digests and temporary validation inputs are untouched.

## Implementation

Production changes are restricted to `GPUCheckedTla.cu`, `GPUCheckedKernel.java`
and `GpuTlaCheckedFrontier.java`, measured against `before-source/`, not HEAD
(which would incorrectly include the user's earlier changes).

`semanticIdentityPrepare(version=1,mode,layout)` freezes the choice after metadata
preparation, before stack setup, resource preflight or visited allocation. Initialization
consumes the pending choice exactly once across its initial cleanup. Failure and
zero-dimension cleanup reset active and pending identity state. Active/repeated/unknown
configuration, a wrong layout/version, and missing preparation are explicit errors.
The Java descriptor still rejects SYMMETRY/VIEW in single-hash modes.

A new JNI ABI/version query rejects new-JAR/old-library combinations; missing
pre-allocation configuration rejects old-JAR/new-library initialization. The historical
four-field identity query keeps its meaning. A separate versioned 20-field allocation
query is documented in the CUDA source. It reports actual successful cudaMalloc bytes
and counts in addition to the expected layout. The optional property
`tlc.gpu.checked.visited.layout.report=true` prints this query once at initialization;
ordinary performance samples leave it disabled.

Normalized64 allocates key pages, ID pages, their two pointer tables and the stable-ID
counter. Digest page vector and pointer table remain empty/null, and the device digest
pointer is explicitly copied as null. The default/legacy allocation retains three tables.
Shared checked arithmetic supplies preflight, allocation-size validation and observation.
Partial allocation failures run the same cleanup; a gated test hook fails each visited
allocation boundary without changing production capacities.

Lookup/insert dispatch once to `HasDigest=false/true` template bodies. Their probe
loops have no per-slot layout branch. The normalized path does not dereference digest
storage; nonzero digest test inputs reject before device launch, with an additional
device-entry failure guard. The original CAS publication protocol is retained:
ID0 empty -> CAS reserve -1 -> assign unique ID -> atomic key write (and digest for
pair layout) -> threadfence -> publish positive ID. Readers use the atomic ID state,
retry reserved slots at the outer loop (including Pascal lanes), and inspect keys only
after publication. Removing the unused digest write does not change ownership or
publication order. Sanitizer does not prove this global publication protocol.

## Allocation Formula

For capacity N, page shift s and P=ceil(N/2^s), on this 64-bit process:

| Layout | Page arrays | Pointer tables | Counter | Total bytes |
| --- | --- | --- | --- | --- |
| default / legacy64 | 20N | 24P | 4 | 20N+24P+4 |
| normalized64 | 12N | 16P | 4 | 12N+16P+4 |
| Saved | 8N | 8P | 0 | 8N+8P |

| N (s=20) | Old arrays MiB | New arrays MiB | Exact bytes saved including pointer table |
| --- | --- | --- | --- |
| 2^27 | 2560 | 1536 | 1,073,742,848 |
| 2^28 | 5120 | 3072 | 2,147,485,696 |

These figures concern visited storage only. Host frontier and CSR file lengths are
not VRAM. The 2440.388MiB planning reserve and 512MiB minimum growth allowance are
policy deductions, not physical allocations.

## Reproduction

Use a new evidence root when replaying. Commands and every child process's argv,
environment, timeout, log and exit code are under the evidence root. Preparation and
build refuse to overwrite an existing isolated build. Resume only reuses unchanged,
already completed test executions and retains failed harness attempts separately.

```sh
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 freeze
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 build
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-nodigest-20261113/candidate compile
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-nodigest-20261113/candidate gates
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 layout
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-nodigest-20261113/candidate trace-build
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-nodigest-20261113/candidate exact
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-nodigest-20261113/candidate regress
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-nodigest-20261113/candidate sanitizer
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 crossmodels
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 perf
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 capacity
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 init-failure
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 capacity-release
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 capacity-control
python3 tools/run_normalized64_nodigest.py --out /data/tmp/tlc-normalized64-nodigest-20261113 summary
```

All correctness/performance runs use the frozen requested/effective 98304B stack,
visited2^20, batch65536, input/output131072, accepted/share262144,
output heap4194304 words, extra work heap33554432 words, edge262144;
JVM `-Xms128m -Xmx4g -XX:+UseParallelGC`, FP polynomial80. Diagnostic segments are
1024 sources. Small regressions use the pre-existing smaller pools (saved in argv).
Capacity probes alone select visited2^27 then2^28 and extra heap67108864 words
(512MiB plus the unchanged Init/IR prefix), with all other pools fixed.

## Evidence Handling and Limits

The first mixed-binary test exited1 as intended, but its finally block masked the
initial missing-JNI error with a cleanup class-initialization error. The raw run and
`layout-attempt1-results.json` remain. A separate no-cleanup ABI entry preserves
the actual UnsatisfiedLinkError, without changing production code. The second harness
attempt incorrectly expected the memcheck summary wording from racecheck; raw
racecheck exit0 and `0 hazards (0 errors, 0 warnings)` remain in
`layout-attempt2-results.json`. The parser was corrected for that tool; no device
failure, assertion or sanitizer finding was waived and no capacity raised.

CoffeeCan3000's ordinary diagnostic driver rejects the 4097th initial state under
its existing4096 quota. The existing 32-real-Init/four-step regression keeps the
original configuration and checks exact accepted values/action properties and GPU
CSR, but does not cover the full initial set or decide full temporal properties.
Its performance includes the same CPU reference work in both arms. This cannot
establish no regression for the full original CoffeeCan3000 workload.

Driver/JIT residency and complete-model input, Thrust, Java/frontier/JNI/CSR growth
are not bounded by these finite tests. No finite result here proves arbitrary
shape stack safety, collision freedom, or complete-model correctness/admission.

## Correctness Results

| Gate | Result | Exit/evidence |
| --- | --- | --- |
| Identity/configuration gates | PASS,10 cases | Expected rejections1, other cases0; `candidate/gates-results.json` |
| Default numeric FP64 and same-key/different-digest separation | PASS | `candidate/default-fp64`, `layout-cycles` |
| Legacy original oracle and default representation pairs | PASS | `candidate/legacy-oracle`, `default-representations` |
| normalized64 independent oracle40 fixtures/17 equal pairs, both roots, zero/collision/repeats | PASS | `candidate/normalized-oracle`, exit0, full event records retained |
| Concurrent duplicates, collision cluster across pages, full table | PASS | `layout-cycles`, `layout-full`, exit0 |
| Allocation failure after0..6 successful visited allocations, repeated cleanup | PASS | `layout-partial-*`, exit0; expected native failure verified |
| Real Java initialization partial-allocation failure stays FAILED, step/drain reject | PASS | `initialization-failstop-None`, `initialization-failstop-memcheck`, both exit0; memcheck0 leaked bytes |
| Cleanup/reinitialize normalized/default/legacy/normalized in one process | PASS | `layout-cycles`, allocation query and actual frees |
| Both incompatible JAR/library combinations | PASS, explicit rejection | `mixed-*-r2` / `mixed-old-jar-new-so`, exit1 |
| Complete MCno1-12 candidate and accepted exact differential | PASS | CPU75.745s, normal61.272s, diagnostic518.382s, all exit0; every cmp01..12 exit0 |
| Property/capacity/commit/empty terminal/async CSR runtime gates | PASS,29 cases | `candidate/regress-results.json`, all exit0 |
| Directed final-library memcheck/initcheck | PASS,7 cases | `candidate/sanitizer-results.json`, all exit0, zero errors |
| Layout memcheck/initcheck/racecheck/synccheck and partial-failure memcheck | PASS | exit0, zero errors/hazards; memcheck0 leaked bytes |
| Dijkstra original12 and KVStore original8 accepted values baseline vs candidate | PASS | four independent processes exit0, all accepted files byte-equal |
| KVStore original2 initcheck baseline and candidate | PASS | both exit0, zero errors; old e45 failure not reproduced in this baseline |
| CoffeeCan3000 existing32-real-Init/four-step exact directed regression | PASS within slice | both exit0; original configuration/properties/CSR retained |
| CoffeeCan3000 full-Init bounded driver | NOT_VALIDATED | both exit1 at existing4096 quota, not a new runtime regression |
| Full12-layer memcheck, depth13+, full model | NOT_VALIDATED / NO-GO | not run; no inherited conclusion |

The complete candidate traces, concrete CPU/GPU normalized records, sorted records,
accepted-value files and byte comparisons are retained, not replaced by hashes.
MCno12 generates157644 candidates, accepts67614, reaches115573 identities.
The independent CPU reference does not use the GPU visited implementation.

## Physical Capacity Results

Each row is an independent process with effective98304B stack, work heap
536927208B (512MiB extra plus Init/IR prefix), other pools unchanged. All exit0.
These are bounded allocation/cleanup probes, not an admission to continue a full run.

| Layout/capacity/depth | Visited actual MiB (incl tables/counter) | Explicit device peak MiB | Pinned peak MiB | CUDA free after Init / final layer MiB |
| --- | --- | --- | --- | --- |
| frozen normalized64,2^27,1 | 2560.0029335 (old layout) | 3189.41351 | 69.00014 | not queried by frozen ABI |
| new normalized64,2^27,1 | 1536.0019569 | 2165.41254 | 69.00014 | 2509.125 /2505.125 |
| new normalized64,2^27,8 | 1536.0019569 | 2167.44371 | 71.03131 | 2509.125 /2503.125 |
| new normalized64,2^28,1 | 3072.0039101 | 3701.41449 | 69.00014 | 973.125 /969.125 |
| new normalized64,2^28,8 | 3072.0039101 | 3703.44566 | 71.03131 | 973.125 /967.125 |

The same-capacity2^27 explicit allocation difference is exactly1073742848B
(1024MiB arrays +1024B pointer table); other live allocation sizes agree.
At2^28, actual new visited allocations total3221229572B:256 key pages(8MiB each),
256 ID pages(4MiB each), two2048B pointer tables and a4B counter; digest pages,
digest table bytes, and digest device-pointer presence all zero. The old formula is
5368715268B, so the verified allocation reduction is2147485696B. A paired old2^28
resident peak cannot be measured because that layout failed initialization preflight
in the separately retained historical probe; its older256MiB work heap is not
presented as the same configuration as this experiment.

The CUPTI observer uses runtime API allocation/free callbacks (supported here on
P100); it does not request unsupported hardware metrics. Every successful allocation
and free is retained with pointer, bytes, timestamp, live and peak device/pinned totals.
There are no unmatched entries; final explicit device and pinned live totals are0.
Its initial compile attempt exited1 because cupti.h already includes the generated
runtime parameter header. That source and exact compiler failure are retained under
`observer-compile-failure`; removing the redundant include builds successfully.
No final production code or binary changed for this observer correction.

CUDA free after native cleanup is4683.125MiB, not all16269.125MiB: context/limit-
associated and other driver residency persists until process exit. It must not be
described as leaked visited storage or divided by thread count to claim actual stack
requirements. Initial pre-limit context free is16001.125MiB. nvidia-smi process and
device sampling are separate, rounded, asynchronous lower bounds on high water;
the first short baseline probe misses part of its peak. Individual phase CUDA free,
explicit callback peaks and independently sampled device peaks are not interchangeable.

At2^28 depth8:967.125MiB free minus2440.388MiB planning reserve =-1473.263MiB;
subtract the separate512MiB minimum-growth allowance =**-1985.263MiB**. At2^27
depth8 the corresponding remainder is**-449.263MiB**. Both retain UNKNOWN future
input/Thrust/driver/host/frontier/JNI growth; no reserve or threshold is lowered.
Historical CPU222468367 distinct would be82.875% load at2^28, but does not establish
the normalized64 identity count. A full-table failure is fail-stop, not success.

Exit-release repeats preserve the same capacities/pools, with eight layers per
independent process and an explicit post-exit sample (the first short capacity
sampler did not always sample after process exit). All earlier valid runs remain.

| Eight-layer process | Explicit device peak MiB | Device sampled peak MiB | Process sampled peak MiB | Post-exit device used MiB |
| --- | --- | --- | --- | --- |
| frozen normalized64,2^27 | 3191.44469 | 14790 | 14788 | 2, no compute processes |
| new normalized64,2^27 | 2167.44371 | 13766 | 13764 | 2, no compute processes |
| new normalized64,2^28 | 3703.44566 | 15302 | 15300 | 2, no compute processes |

All three have71.03131MiB pinned peak, zero explicit device/pinned live after cleanup,
and zero unmatched allocation/free records. The same-capacity sampled device/process
decrease is1024MiB, consistent with the exact callback difference1024.0009766MiB.
These are current process/independent-device observations, not historical full-device
peaks. The driver/context residual accounts for the large difference from explicit
arrays, without assigning it to a particular function or actual per-thread stack use.

A new same-settings old-layout2^28 control (96KiB stack,512MiB extra heap) exits1
at preflight: requires5749MiB, CUDAfree4689MiB of16269MiB, visited5120MiB. It runs
no layer and is an expected rejection control, not a successful exploration. No
larger capacity is attempted. `capacity-oldlayout-268435456-preflight/` retains
the exact command, CUDA error, allocation callback header and explicit post-exit sample.

## Performance Results

A=frozen old layout, B=new isolated candidate. Each workload has six independent
AB/BA pairs in the predeclared order AB,BA,AB,BA,AB,BA (60 processes total).
All exit0; source/generated/accepted/distinct signatures agree within each workload.
Trace, external sort, Sanitizer, JFR, allocation observer, resource tracking and
detailed performance timers are disabled. Both arms retain the same small effective
configuration query in the existing measurement driver. Capacity probes and performance
samples use separate directories/configurations; no2^28 result is mixed into2^20 timing.

Non-regression rule, registered before measurement in `baseline.json`:
FAIL if all six process-time pairs regress and their median relative regression
exceeds3%; PASS if the one-sided95% paired bootstrap median upper bound is<=3%;
otherwise NOT_VALIDATED. Bootstrap seed20261113,10000 resamples. This is a finite
3% tolerance gate, not proof of zero slowdown or a formal generalization guarantee.
No outlier is removed. A lower median alone does not establish reliable improvement.

| Workload | A process median [range] s | B process median [range] s | A/B layer-sum medians s | Median paired B/A-1 | One-sided95% upper | Non-regression |
| --- | --- | --- | --- | --- | --- | --- |
| MCno12 default | 51.364 [47.397,53.095] | 47.639 [44.876,53.339] | 49.800 /45.933 | -1.815% | +1.132% | PASS within3% tolerance |
| MCno12 normalized64 | 49.895 [47.682,53.316] | 48.146 [46.881,53.443] | 47.716 /46.573 | -1.601% | +4.534% | NOT_VALIDATED |
| Dijkstra12 default | 3.377 [3.225,3.977] | 3.354 [3.176,3.979] | 2.016 /2.015 | +0.025% | +0.782% | PASS within3% tolerance |
| KVStore8 default | 3.951 [3.773,4.178] | 3.850 [3.573,3.975] | 2.365 /2.384 | -2.541% | +0.026% | PASS within3% tolerance |
| Coffee original32-Init slice4 default | 1.244 [1.018,1.331] | 1.169 [1.017,1.319] | 0.035957 /0.036251 | -0.479% | +4.560% | NOT_VALIDATED |

The Coffee slice's layer timing includes its exact accepted-value dump; both arms
use identical code. It cannot establish performance of the full original initial
set or temporal completion. Per-layer data are in `performance-layers.csv` and
process totals in `performance-samples.csv`; `performance-summary.json` retains
full precision, all pair values and bootstrap results.

All process samples below are in pair order, not chronological order; actual chronology
and all commands are retained in `perf-results.json` / `perf-protocol.json`.

| Workload | A seconds (6) | B seconds (6) |
| --- | --- | --- |
| MCno default | 53.095,50.940,48.740,47.397,51.788,51.826 | 44.876,46.487,48.792,45.626,53.339,52.413 |
| MCno normalized64 | 52.241,47.682,47.730,53.316,49.035,50.755 | 47.967,47.720,48.326,46.881,53.443,49.089 |
| Dijkstra | 3.977,3.380,3.527,3.278,3.374,3.225 | 3.979,3.332,3.527,3.176,3.376,3.273 |
| KVStore | 3.923,3.877,4.026,4.178,3.979,3.773 | 3.774,3.925,3.975,3.928,3.573,3.774 |
| Coffee slice | 1.018,1.269,1.128,1.319,1.219,1.331 | 1.017,1.118,1.231,1.118,1.219,1.319 |

Paired relative changes (%), preserving each slow sample:

| Workload | B/A-1 per pair |
| --- | --- |
| MCno default | -15.479,-8.742,+0.107,-3.736,+2.996,+1.132 |
| MCno normalized64 | -8.182,+0.080,+1.248,-12.068,+8.989,-3.282 |
| Dijkstra | +0.057,-1.418,-0.006,-3.111,+0.067,+1.507 |
| KVStore | -3.816,+1.241,-1.266,-6.004,-10.213,+0.026 |
| Coffee slice | -0.019,-11.909,+9.150,-15.200,-0.030,-0.928 |

Neither normalized64 nor the Coffee slice has a reliable regression by the registered
rule, but their confidence is insufficient to pass no-regression. Default timing
variation also cannot be attributed to storage savings: default retains identical
arrays, and CUDA code generation/layout may change after adding entry specialization.
No speedup, fused-kernel gain or migration of another architecture's optimization is claimed.

## Decision and Remaining Gates

**EXPERIMENT ONLY.** Production defaults and production artifacts are untouched.
No enablement command is supplied for this candidate because the required
no-regression gates are not all PASS. Existing normalized64 frozen launchers remain
on their original binaries; they are not silently redirected to this experiment.

Required before promotion: resolve the paired normalized MCno and Coffee timing
uncertainty using a predeclared repeat design; validate a representative Coffee
initial workload under an explicitly reviewed diagnostic/host/device budget rather
than silently bypass its quota. Current exact correctness and capacity results need
not be represented as wider-model or complete-model guarantees.

**Full MultiPaxos remains NO-GO:** even physical2^28 allocation now works, only
967.125MiB remains at the observed eight-layer stage,1985.263MiB short of the unchanged
policy deductions, before any additional unknown complete-run growth. The historical
CPU identity count, future pair/normalized identity count, deep value stack safety,
input and Thrust growth, driver/context growth and Java/frontier/JNI/CSR host growth
remain distinct limitations. No dynamic growth, rollback or CPU FPSet fallback was added.

Delivery files: the three production sources above; `tools/run_normalized64_nodigest.py`,
`GpuVisitedLayoutChecks.java`, `GpuVisitedResourceProbe.java`, `GpuVisitedInitFailure.java`,
`visited_allocation_observer.cpp`, and this report. Exact source/production deltas,
all commands/exits, raw memory records, successful and failed attempts, artifact/test/
dependency hashes and machine-readable PASS/FAIL/NOT_VALIDATED status are indexed
under the evidence root. Protected production and original baseline hashes, all model
inputs, and build dependencies remain unchanged; all1092 production classes were rebuilt.
