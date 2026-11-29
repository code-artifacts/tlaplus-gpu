# normalized64 v1 experiment

Decision: **EXPERIMENT ONLY / DO NOT ENABLE**. The final sm60 artifact passes the
finite correctness gates below, including complete original MCno 1-12 differential.
Six balanced pairs give process medians of 51.610 s (default) and 47.985 s
(normalized64), but two pairs regress and the descriptive paired interval includes
zero. This does not establish reliable end-to-end benefit. No enablement launcher
is supplied. Default `fp64-digest` and the original `legacy64` remain separate.
Evidence root: `/data/tmp/tlc-normalized64-20261112`; current isolated build: `final-sm60`.
The `final`, `final-r2` and `final-r3` builds are retained as rejected experiments.

## Binary Protocol

The stream is a sequence of unsigned 64-bit words serialized in little endian for
oracle evidence. The device feeds the same numerical words directly to the accumulator;
it does not allocate a serialized copy. The grammar is prefix/length delimited:

| Item | Words |
| --- | --- |
| State | `0x4e4f524d36345354, 1, variable_count`, followed by variables |
| Variable | `0xf0, ordinal, value` in the frozen encoder's variable order |
| Boolean | `1, 0_or_1` |
| Integer | `2, uint32_bits` (upper 32 bits zero) |
| String | `3, UTF16_unit_count, unit...` (each unit in one word) |
| Model value | `4, TLC_type_char, STRING(printed_name)` |
| Set | `5, unique_cardinality, ordered_value...` |
| Function | `6, cardinality, domain, value, ...` |

Intervals enumerate the same integers as enum sets. Enum sets use semantic comparison
for sorting and deduplication. Tuple, record and both encoded function forms use the
same function grammar and semantic domain order. Empty functions have no payload.
No physical tag, address, heap offset, child hash, intern ID or stable ID enters the
stream. Record names and string domains use the existing frozen TLC semantic order
(UniqueString token order, not lexical order). Tokens select order but are not emitted;
the mode is a process-local identity contract, not a portable file format across
independently interned string tables. Strings include all UTF16 units, including NUL,
surrogates and high bytes. A model value remains distinct from its printed string.
Different grammar positions and lengths prevent concatenation ambiguity.

Hash arithmetic wraps modulo 2^64. Define:

```text
mix(x):
  x = (x XOR (x >>> 30)) * 0xbf58476d1ce4e5b9
  x = (x XOR (x >>> 27)) * 0x94d049bb133111eb
  return x XOR (x >>> 31)
h = 0x6a09e667f3bcc909; n = 0
for each word w:
  reject if n == UINT64_MAX
  h = rotl64(h XOR mix(w + 0x9e3779b97f4a7c15), 27)
      * 0x3c79ac492ba7b653 + 0x1c69b3f74ac4ae35
  n = n + 1
identity = (mix(h XOR mix(n)), 0)
```

The hash is probabilistic and noncryptographic. Equal semantic streams produce equal
keys; unequal streams can collide and be merged by visited. Digest storage is retained.
The zero key is legitimate. The unchanged semantic visited allocator supplies IDs.

## Implementation Boundaries

Only `GpuCheckedIdentity.java` and `GPUCheckedTla.cu` changed relative to the
initial dirty production source snapshot. Existing dirty Java/JNI integration was
preserved. New test/measurement files are `tools/GpuNormalized64Checks.java`,
`tools/GpuNormalizedFrontierLimit.java`, `tools/run_normalized64_validation.py`,
`tools/build_normalized64_sm60.py`, `tools/summarize_normalized64.py`, and
`gpu_generic_tests/GGpuNormalizedFrontierLimit.{tla,cfg}`. The exact production
delta is recorded in `final-sm60/production-delta-from-dirty-baseline.json`.

`GpuCheckedIdentity` accepts code 2 and rejects SYMMETRY/VIEW or other backends for
either single-hash mode. The execution plan and native one-time configuration freeze
the choice. Both checked roots dispatchers call the same templated state function.
All existing callers, checks, CSR paths and commit order remain in place.

`normalizedValue64` reuses semantic set/function/record helpers and their error returns.
It preserves the existing depth check (128); this is not a claim that all shapes at that
depth fit the selected CUDA stack. Interval-function endpoints and count are checked
in 64-bit arithmetic before the existing `low + ordinal` helper is used. Repeated
function/record domains exhaust ordered rank selection and fail rather than select a
conflicting value. Unsupported values and cardinality/stream length overflow fail.
As in the existing semantic path, production heap references originate from the checked
encoder/IR; this change is not a general validator for arbitrary corrupted pointers.

Independent Java oracle `GpuNormalized64Checks` works from decoded TLC values, produces
full `.events.le64` records and computes the hash without using native helpers.
The old nine assertions and original default numeric FP64 oracle are retained.

The first build passed 38 fixtures / 16 equal pairs and the full MCno 1–12 trace,
but an additional nested empty-function representation test failed (exit 1).
The existing comparator treated empty record and empty tuple as incomparable when
deduplicating a set. Revision 2 adds their equality only when mode 2 is active;
default and legacy behavior remain unchanged. Its 40-fixture / 17-pair gate passes,
including the previously failing nested empty tuple/record/function set.
The original failure and its precise input/test source are retained under
`final/extended-*`, with `final/status.json` explicitly rejecting that artifact.

Revision2 has a second, independently reproduced rejection (exit1):
`final-r2/shape-dedup-negative` shows that an invalid empty function kind99 after a
valid empty tuple in a set was silently discarded by semantic deduplication.
Revision3 checks boolean/interval/function shape before comparison and before
stream emission, so equality cannot bypass those checks. Default/legacy do not run
the new comparison checks. Revision2's 12-layer memcheck was actively stopped after
it was superseded (target/sanitizer exit9, recorded SIGTERM/SIGKILL); it is not PASS
and is not attributed to a CUDA error. Its partial progress and all failure records
are retained. Final targeted Sanitizer scope is explicit: production Next1–3,
depth64 identity fixtures, real CSR normal/failure and CSR initcheck. A complete
12-layer Sanitizer run is NOT_VALIDATED; complete 1–12 semantic differential remains
mandatory. No performance or enablement uses rejected artifacts.

The sm52/PTX revision3 cold initialization did not complete the original default
numeric oracle within the fixed300s timeout (exit124). A native backtrace of the
subsequent small initialization shows the compiler inside
`libnvidia-ptxjitcompiler.so.1`; GPU was idle with only context residency. The gate
sequence was stopped and its partial next run was killed, not accepted. This is
an initialization/toolchain admission failure, not evidence of numeric equivalence
or a CUDA stack overflow. `final-r3/status.json` rejects that binary.

`final-sm60` freezes the exact same CUDA source and fully rebuilt Java JAR, then
compiles a P100-specific sm60 cubin with no PTX fallback:
`-gencode=arch=compute_60,code=sm_60`. All other native options are unchanged.
`build_normalized64_sm60.py` records source/JAR provenance and cuobjdump ELF/PTX
inventories. The diagnostic copy uses the same architecture. Every final gate and
both performance modes use these artifacts; no benefit from different compilation,
stack, visited or architecture is attributed to the identity mode.

An opt-in host event timer (`TLC_GPU_NORMALIZED64_EVENTS=1`) brackets only the fused
generation kernel launches on the existing compute stream. It reads elapsed time
after the already existing stream synchronization, adds no synchronization, and
destroys its events on every return. Timer setup/record/read failures stop the
layer through the existing error path. Default execution creates no events.

## Execution

Commands, return codes, logs, input snapshots, dependency hashes and artifact hashes
are saved under the evidence root. The runner uses JDK12, all production Java sources
rebuilt from a clean snapshot, and CUDA12.4 native compilation in the isolated directory.
The original JAR supplies only non-class resources. This is not an Ant distribution build.
The first harness attempt had a wrong Gson path and is retained in `final/harness-r1`;
its missing-class failures do not validate any algorithm.

## Frozen Final Build

HEAD: `db20d2720bd9376c3024454b01f7d8b3749b713d`, branch `clean-master`, plus preserved
dirty legacy64 changes and this experiment. The initial source snapshot and protected
artifact hashes are in `baseline.json`; previous legacy64 failures and their artifacts
are hashed in `legacy-evidence-verification.json`. No applicable AGENTS.md was found
in ancestors or the checkout; the three requested skills were read.

| Artifact | SHA256 |
| --- | --- |
| Final CUDA source | `67df5f11df4a5e885bee58eb527a72c46a32ffbb94c521db61cb8b26343c0058` |
| Final current.jar | `9a64974d93419285672f1bd073bc1cfe3a7e3d88cfab470d7023457113a536a8` |
| Final native/libtlc_gpu_checked_semantic.so | `39eb49c83bc374650662a2dc7d2c1edfbda1c6443d0fb2bbd28aea583025dc6c` |
| Diagnostic trace .so (not used for timing) | `43ce0cd1f65646161fb8abad4f45d00ffb1bf164d8b33822ed02ed3a593b45b2` |

Production Java: JDK12 `javac --release 11 -encoding UTF-8 -g`, all 1092 class files
rebuilt, byte-for-byte verified against JAR entries. Runtime dependencies are JUnit4.12,
Hamcrest1.3 and Gson2.8.6 (no CommunityModules override); individual dependency hashes
are in `build-manifest.json` and `test-build.json`. CUDA12.4:
`nvcc -O3 -lineinfo -std=c++17 -Xptxas=-v -shared -Xcompiler -fPIC`, JDK12 JNI headers.
Final native adds `-gencode=arch=compute_60,code=sm_60`, no PTX. Recursive stack size
cannot be statically bounded by ptxas; non-VIEW fused frame is 64976 B, 255 registers,
452 B spill stores,372 B spill loads. These are static clues, not dynamic bottleneck
measurements. Java class files are copied bit-for-bit from the recorded clean r3
build; final JAR class inventory is verified again, with no legacy overlay.

GPU1: Tesla P100-PCIE-16GB, UUID `GPU-6f261a03-be26-9ada-9586-97a95176ce4d`,
driver550.54.15; `CUDA_VISIBLE_DEVICES=1`. GPU0 has an unrelated Python process and
is untouched. Original `MultiPaxos_MCno.cfg`: two invariants, deadlock enabled,
no SYMMETRY/VIEW/temporal properties; GPU invariant ordinal1 and host ordinal0.
JVM: `-Xms128m -Xmx4g -XX:+UseParallelGC`, FP64 polynomial80.

Bounded 12-layer device configuration: requested/effective stack98304 B, visited1048576,
batch65536, input/output segment131072, accepted262144, output heap4194304 words,
share262144, extra heap33554432 words, edge262144. GC/drain disabled, gpu-segmented,
CPU SCC/trim retained. No assertion about historical64KiB/2^26 admission is made.
Diagnostics restrict batch/input/output segment to1024 without changing candidate work;
small regressions use visited8192, batch/input/output1024, accepted/share4096,
output/extra heap1048576 words and edge8192. All exact arguments are saved per run.

## Correctness Results

Final sm60 configuration/identity gates: 10 PASS; exact differential: 4 PASS; runtime
regressions: 29 PASS (per-run return codes and logs in `*-results.json`). Expected
configuration rejections return1 with the specified error. Other completed checks
return0. No default numeric FP64 expectation or legacy algorithm assertion was relaxed.

| Gate | Result / evidence |
| --- | --- |
| Unknown mode, SYMMETRY/VIEW, host/legacy-fast rejection | PASS, `config-*` |
| Default numeric TLC FP64, permutation, SetToSeq and primary collision/digest separation | PASS, `default-fp64` |
| Original legacy64 hash oracle, default nine representation pairs | PASS, `legacy-oracle`, `default-representations`; legacy six split failures remain in prior evidence |
| normalized64 host oracle, 40 fixtures / 17 equal pairs | PASS, `normalized-oracle`, full event binaries in `normalized-records` |
| 32/64 roots, zero key, repeated Init/ID, active mode freeze, source/Next/empty terminal | PASS, same oracle |
| Invalid function kind, repeated domain, invalid interval function shape, cardinality overflow | PASS (explicit rejection), same oracle |
| MCno 1–12 complete candidate multiset, actions, concrete source/target, canonical/permutation, accepted, stable IDs | PASS, `exact-mcno-12`, `exact-output`, `candidate-traces` |
| Separate CPU candidate records sorted and compared byte-for-byte | PASS, every `cmp-candidates-01` through `12` returns0 |
| Separate CPU accepted values vs ordinary and diagnostic GPU, all layers | PASS, `independent-accepted-exact` |
| Default mode MCno accepted values against separate CPU oracle | PASS, `default-mcno-accepted-exact` |
| Actual GPU/host action property failures with already visited target | PASS in both modes, `*-runtime-gpu-action/host-action` |
| Host accepted invariant failure; visited, accepted, heap, output frontier capacity failure | PASS in both modes, `*-runtime-accepted/visited`, `*-failure-*`, `*-frontier-output-limit` |
| Commit before/after, FAILED continuation, empty terminal | PASS in both modes |
| Real GPU labels → JNI ring → async consumer → CPU CSR/SCC | PASS in both modes, packets=submitted=completed=2, final_result0 matches CPU |
| CSR consumer failure and cleanup | PASS in both modes, consumer stopped and packets balanced before native cleanup |
| Default symmetric initial states and GPU/host invariant failures | PASS, three `default-unified-*` runs |

MCno12 has 263454 complete candidates across layers and115573 identities including Init;
layer12 has28038 sources,157644 candidates,67614 accepted. Original CPU evaluator checks
the full target values and properties, not just identity hashes/counts. The independent
CPU process writes all concrete candidate records; each diagnostic source/action
multiset is also checked against the evaluator in-process. Complete raw segments,
both normalized record streams, accepted state files and sorted copies are retained.
Stable IDs are checked within a run, not required to match allocation order across runs.
The diagnostic copy uses the same frozen production source plus capture hooks; its
separate source/library hashes are in `trace-build.json`. Ordinary runtime and all
Sanitizer/performance runs load the uninstrumented production artifact.

Forced key777 for semantically distinct int-min/int-max merges IDs as expected. This
is a demonstrated single64 collision failure boundary, not semantic correctness.
Zero is injected through production visited (not a claim of a naturally found zero hash).

The extra initial output-capacity stress fixture with one1024-entry explicit function
timed out at the predeclared180s (exit124); its model/log/argv remain in
`final-r2/frontier-preflight` relative to the experiment root. Rank-based function
ordering has high serial cost at this size.
It is **NOT_VALIDATED**, not a successful cleanup/termination test. No timeout or pool
was increased. A replacement nested16×32 function exercises the same single-state
output capacity guard without this unrelated large-domain sorting cost; it passes in
both modes with FAILED and unchanged committed depth. This does not validate arbitrary
large functions or release that stress workload for use.

Final Sanitizer: seven PASS (all exit0, error summary0): default/normalized real CSR
memcheck and initcheck, normalized depth64/representation/invalid-shape oracle memcheck,
normalized CSR consumer failure memcheck, and original MCno production Next1–3 memcheck.
Every memcheck reports0 leaked bytes /0 allocations. Racecheck/synccheck are not run:
this patch introduces no shared writable device workspace, synchronization primitive,
CSR buffer ownership or visited CAS change. Their absence is not an arbitrary
concurrency-safety claim. A full12-layer memcheck remains NOT_VALIDATED as stated above.

Only after the complete 10+4+29+7 gate inventory passed did the six-pair ordinary
performance sequence start. `perf-protocol.json` freezes AB BA AB BA AB BA,600s timeout,
no discarded outliers, same final binary/configuration and12 layers. Separate four-run
ABBA attribution enables only existing-stream CUDA events and timing reports.
Per-run GPU/device/competition snapshots are `*-device-before/after-*`.

## Ordinary Performance: All Six Pairs

A is `fp64-digest`, B is `normalized64`. Every run is an independent process using
the same final JAR/.so. All 12 exit codes are 0, all 12 layers and check contracts
match. Trace, sorting, Sanitizer, JFR, resource tracking and detailed event timing
are disabled. Process time includes startup/teardown; layer sums exclude them.
All times below are seconds; positive improvement means B is faster.

| Pair / order | A process | B process | A layer sum | B layer sum | B - A process | Improvement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / AB | 51.578772 | 52.747425 | 49.725540 | 51.079851 | +1.168653 | -2.266% |
| 2 / BA | 51.534602 | 48.080220 | 49.889823 | 46.100987 | -3.454382 | +6.703% |
| 3 / AB | 51.580062 | 52.323647 | 49.930581 | 50.607115 | +0.743585 | -1.442% |
| 4 / BA | 52.433731 | 46.131089 | 50.625746 | 44.591232 | -6.302642 | +12.020% |
| 5 / AB | 52.238996 | 47.475652 | 50.022639 | 45.695406 | -4.763344 | +9.118% |
| 6 / BA | 51.640606 | 47.889484 | 50.200410 | 45.956435 | -3.751122 | +7.264% |

| Metric | A | B |
| --- | ---: | ---: |
| Process median | 51.610334 | 47.984852 |
| Process range | 51.534602-52.433731 | 46.131089-52.747425 |
| Process population standard deviation | 0.360639 | 2.505110 |
| Sum-of-layers median | 49.976610 | 46.028711 |
| Sum-of-layers range | 49.725540-50.625746 | 44.591232-51.079851 |

The ratio of the two process medians suggests 7.0247% lower elapsed time; the median
paired relative improvement is 6.9835%. A fixed-seed descriptive bootstrap of the
six paired improvements gives [-1.8537%, +10.5693%]. With only six pairs this is not
a general statistical guarantee. The conservative criterion frozen in
`final-protocol.json` before these samples was: all six pairs positive, paired
median above 2%, descriptive bootstrap lower bound above zero. It is not met.
No slow sample was excluded or rerun. The ordinary sequence itself has no failed
or timed-out samples. Variation is concentrated in the late layers; fixed pool
settings do not fix frontier order or the number of runtime segments.

| Depth | Sources | Candidates | Accepted | A layer median (s) | B layer median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 6 | 6 | 0.057227 | 0.064148 |
| 2 | 6 | 24 | 18 | 0.049905 | 0.057981 |
| 3 | 18 | 60 | 42 | 0.119853 | 0.135061 |
| 4 | 42 | 150 | 78 | 0.267321 | 0.288855 |
| 5 | 78 | 312 | 150 | 0.486868 | 0.519125 |
| 6 | 150 | 684 | 324 | 0.744590 | 0.789576 |
| 7 | 324 | 1650 | 780 | 1.077359 | 1.160387 |
| 8 | 780 | 4092 | 1968 | 1.539699 | 1.573631 |
| 9 | 1968 | 10272 | 4854 | 2.219102 | 2.173297 |
| 10 | 4854 | 25506 | 11700 | 3.445461 | 3.396232 |
| 11 | 11700 | 63054 | 28038 | 8.423264 | 10.233874 |
| 12 | 28038 | 157644 | 67614 | 31.683376 | 25.568532 |

Per-layer medians need not add to the median of each run's layer sum. Full precision
per-run wall/throughput/count records are in `perf-layers.csv`; all process samples
are in `perf-samples.csv`, paired differences in `perf-pairs.csv` and dispersion/
bootstrap inputs in `analysis.json`. This is a bounded GPU-path identity comparison,
not a CPU comparison or production TLC speedup. No historic noinline, stack or
visited-capacity benefit is combined with these numbers.

## Separate Fused Event Attribution

Four independent ABBA runs enable `TLC_GPU_NORMALIZED64_EVENTS=1` and the existing
Java performance report. All exit 0. Source coverage is checked when assigning
events to layers; no missing/extra event is accepted. The timer brackets fused
Next, GPU invariant, identity and visited work. Compaction, copies, CPU checks and
commit are outside it. It is nested in JNI/layer time; these intervals are not added.

| Run | Mode | Process (s) | Layer sum (s) | Fused sum (s) | L12 wall (s) | L12 fused (s) / launches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 00 | A | 52.144801 | 49.965103 | 24.623633 | 32.035244 | 11.330589 / 2 |
| 01 | B | 51.882235 | 50.017780 | 25.265640 | 31.217442 | 11.183446 / 2 |
| 02 | B | 52.687277 | 51.057156 | 25.943656 | 32.255767 | 12.020037 / 2 |
| 03 | A | 46.164959 | 44.661570 | 28.293476 | 25.157966 | 14.951931 / 3 |

The two A fused sums span 24.624-28.293 s; the two B sums span 25.266-25.944 s.
This small, variable sample does not show a stable kernel benefit. L12 launch source
counts are [14019,14019] for runs00-02 and [7010,10514,10514] for run03. This observed
segmentation difference prevents attributing the late-layer variation solely to the
hash accumulator. Sorting/comparison still occurs in normalized64, and default mode
already shares FP64/digest structure traversal. Eliminating a second full traversal
is not a mechanism introduced by this patch. No claim is made that hashing alone
explains the total elapsed difference.

Observed on/off process-median shifts are -4.758% for A and +8.961% for B (two on
versus six off observations per mode). These include runtime noise, segmentation,
logging and order; they are not a pure estimate of event overhead. The negative A
shift makes that limitation concrete. Per-layer events are in `profile-layers.csv`,
all raw event lines in the four profile logs. Do not substitute their timings for
the ordinary six-pair experiment. Fused/layer ratios here are 49.3-63.4%; historical
ratios from other products/configurations are not imported into this experiment.

## Commands, Integrity and Scope

The actual commands and environments, with every child exit code, are in each
`command.json`, `command.sh`, `result.json` and `run.log`. `command-index.json`
indexes all retained attempts under the experiment root, including rejected ones.
`evidence-hashes.json` hashes every final evidence file except itself; baseline,
legacy-verification and delivery manifests preserve input and prior-failure hashes.
The following are the stage commands actually used; accepted stages return0:

```sh
cd /root/tlaplus-gpu
python3 tools/run_legacy64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-r3 build
python3 tools/build_normalized64_sm60.py --from-build /data/tmp/tlc-normalized64-20261112/final-r3 --out /data/tmp/tlc-normalized64-20261112/final-sm60
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 compile
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 gates
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 trace-build
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 exact
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 regress
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 sanitizer
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 perf
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 profile
python3 tools/summarize_normalized64.py --out /data/tmp/tlc-normalized64-20261112/final-sm60
python3 tools/run_normalized64_validation.py --out /data/tmp/tlc-normalized64-20261112/final-sm60 status
```

Build/output directories are deliberately not reusable; to reproduce a build use
a new isolated directory and update paths consistently. These are validation commands,
not an approved enablement script. The first command compiles all Java to a clean
directory (final-r3 javac exit0) and also produces the rejected sm52/PTX binary;
only the second command produces the accepted sm60 native library. Test fixtures and
diagnostic copies are separately compiled and hashed, not overlaid on production.

Expected invalid-configuration exits are1. Algorithm failures retained from earlier
revisions are exit1 (nested empty equivalence and malformed hidden function), and
admission/tooling failures include exit124 (large-function test, cold PTX init),
exit9 (superseded interrupted memcheck) and missing-class exit1 (first harness).
Trace-source anchor failure occurred before compilation. Full locations and
commands are retained; none of these attempts is counted as a successful gate.

Final status verifies every original MultiPaxos input and protected production
JAR/.so, the frozen current source hashes and all1092 rebuilt JAR classes. Source,
test, dependency and delivery hashes are saved separately. No Git commit, production
artifact replacement, dynamic expansion, CPU FPSet fallback or rollback was performed.

The original six legacy64 representation splits remain documented; normalized64
passes all original nine pairs and the expanded17 pairs on this binary. Single64
collision merging remains by design and the storage/digest arrays have not shrunk.
SYMMETRY/VIEW are rejected. Validation is limited to original MCno depths1-12,
the listed fixtures/regressions and actual stack98304/visited1048576 settings;
depth128 stack safety, arbitrary models, deeper exploration and historical
64KiB/2^26 capacity admission are NOT_VALIDATED here. A full12-layer Sanitizer and
the original1024-entry stress fixture remain NOT_VALIDATED.

Correctness gates: **PASS within the stated scope**. Reliable performance gain:
**NOT ESTABLISHED**. Usage decision: **EXPERIMENT ONLY / DO NOT ENABLE**.
Full MultiPaxos GPU exploration remains **NO-GO**. There is no automatic switch,
default change or frozen-artifact enablement launcher.
