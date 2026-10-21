# Safety compute pipeline

This increment changes only the independent safety native backend and its private
headers, the safety compiler's diagnostic mappings, launchers and acceptance tools.
Legacy CUDA, legacy frontier and the other native libraries are unchanged.
Native compute mode defaults to `off`.
There is no claim of measured GPU speedup or full TLC equivalence from a build.

Rebuild only the safety compiler classes in the existing JAR, then the independent
safety library for the Tesla P100:

```bash
bash tools/rebuild_gpu_safety_jar.sh
GPU_SAFETY_ARCH=sm_60 bash tools/build_gpu_checked_libraries.sh safety
```

## Action baseline

```bash
CUDA_VISIBLE_DEVICES=1 bash tools/run_multipaxos_safety_compute.sh profile \
  2>&1 | tee /tmp/multipaxos_safety_compute_profile.log
```

The launcher uses the existing pipeline with one candidate lane, fp=80, the fixed
seed, the unchanged MultiPaxos config, and deadlock checking enabled. It disables
the old per-expression atomic profiler. Each layer report includes:

- `action map`: zero-based branch IDs and operation ranges, independent of model names.
- `action sample`: sampled sources/tasks, enum choices, attempted candidates,
  valid successors before dedup, accepted states, allocated words, tracked memo
  hits/misses/probes, domain comparisons and visited probe counts/maximum.
- Exclusive thread cycles for domain preparation (including enum choice),
  common preparation, filter, guard, update, invariants, permutation comparison,
  ordering, fingerprint/digest and visited. Candidate/canonical totals include
  their corresponding subphases rather than counting them twice.
- `action hotspot`: the three highest sampled action costs and each main phase.
- CUDA event time for Next, and, with split checks enabled, candidate pipeline,
  invariant and canonical/visited kernels; CPU waits are reported separately.

Samples select `(source ordinal XOR segment epoch, branch)` at 1/128 by default.
Counts are raw sampled counts, not exact totals. Small layers can have no samples
for some actions. Probe maxima are cumulative sampled maxima. Thread cycles are
attribution evidence, not kernel milliseconds, and cannot be added to wall time.
Counters accumulate locally in a thread-owned sample slot and merge once per
sampled task. No expression-level global atomic timers are enabled by this mode.
The sample array uses additional GPU memory; the timing report prints its bytes.
From expanding depth 18, completed batch snapshots are copied on the compute
stream and reported as `partial action` top-three hotspots. Events fence host
reads; failure does not depend on a layer finishing to expose hotspot attribution.
`TLC_GPU_SAFETY_IR_MAP=1` adds expression locations from the safety Java compiler.

## Prepare once, execute ranges

Select supported costly branch IDs from measurements rather than inventing IDs.
`MEASURED_BRANCHES` below must be a comma-separated numeric list from that report.

```bash
CUDA_VISIBLE_DEVICES=1 bash tools/run_multipaxos_safety_compute.sh prepared "$MEASURED_BRANCHES"
```

```text
source batch
  -> selected (source, action) preparation kernel
       -> execute prefix guards, assignments and outer bindings
       -> evaluate and normalize a supported nested enum domain once per binding
       -> for immediate proven fixed-field guards, filter ordered message indices
       -> save immutable domain offset and exact next/local prefix bindings
  -> 64-bit prefix sum of descriptor range counts
  -> bounded candidate kernel
       -> short ranges use one task; longer ranges use chunks of 32 or 64
       -> restore prefix bindings, evaluate dependent suffix domains lazily
       -> bounded roots-only successor descriptors
  -> original action kernel for all unselected actions
  -> invariant kernel for ALL queued successors, including duplicates
  -> canonical fingerprint/visited kernel -> accepted staging
  -> source deadlock check after ALL tasks and batches
  -> existing compaction, async output, whole-layer commit
```

No Cartesian candidate products are materialized. Descriptor storage is bounded
at 32768 entries per source batch; task count is bounded at 1048576. Counts are
scanned in 64 bits to prevent overflow before capacity validation. Overflow fails
the layer explicitly. It cannot retry Next after visited insertion, omit ranges,
or switch backend during BFS. The descriptor table is reset on the compute stream
after previous tasks finish. Its offsets and existing memo offsets stay within
the current segment heap lifetime. CPU-backed frontier and GPU-limited visited
remain unchanged.

Explicit compute modes currently require segmented, non-relational, multiple-action
safety without action-property/liveness packages. Prepared mode also requires
ACTION_TASKS, ACTION_DOMAINS, COLLECTION_IR and at most 16 state variables.
Selected actions must have a nested filtered enum or a nested finite state-domain.
The offline MultiPaxos compiler map identifies 10/25/40 as HandleAccept; all three
now prepare at operation 2 and index their immediate message-type guard. These
IDs are launcher selections, not model-name cases inside the native compiler.
Unsupported selections fail
before successor kernels start; unselected actions retain their interpreter.
Relations and other packages continue to use the existing path with mode `off`.

## Direct code and temporary values

Prepared mode recognizes read-only equality/inequality predicates over two loads
and up to four fixed record-field selections per side. It lowers those patterns
to unrolled CUDA reads and exact equality, without a bytecode operand stack or
heap allocation. Unmatched expressions keep the original evaluator. Missing
fields, unbound locals and lazy-value errors retain the original hot-evaluator
checks. Lowering metadata is allocated only in prepared mode.
Integer comparisons over the same bounded load paths are also lowered. Immediate
message guards use domain plus complete actual dependency offsets as memo keys;
only guards evaluated for that prepared domain are skipped in candidate tasks.

Short EXCEPT paths use four temporary container references instead of the general
32-entry arrays. Persistent updated objects are still allocated in the segment
heap; temporary references never become output offsets. The prepared kernel uses
16-entry state-root arrays instead of the original 128-entry arrays. Existing
ordered set merges and dependency-proven expression/filter memoization remain.

This is an initial set of direct patterns, not a complete CUDA AOT compiler.
`PeakVotedCmd`, compound predicates, and a general transient-value scratch arena
are not newly lowered. CHOOSE order and tie handling have not been changed.
Preparing a prefix once does not prove that all its intermediate allocations are
eliminated, nor that invariant/canonical computation has become cheap.

The sm_60 build after splitting invariants from canonical/visited shows 198
registers for the canonical/visited consumer, while generation, preparation and
invariant entries still use 255. Call-stack sizes remain unknown. This is a
compiler resource result, not measured speedup. LOCAL=0 on an entry does not prove
that callees avoid local-memory traffic. Four-entry EXCEPT scratch alone has not
removed the whole evaluator's register pressure. Use measured action attribution
and hardware counters to choose the next direct patterns.
At 128 threads per block on P100, a drop from 255 to 198 registers alone may still
allow only two resident blocks per SM. It must not be reported as improved
occupancy without the actual launch allocation and profiler measurements.

## Canonical and failure diagnostics

`TLC_GPU_SAFETY_CANONICAL_PIPELINE=1` computes fingerprint and digest in one
recursive traversal while preserving their different string encodings. Canonical
object views use bounded ordered indices (4096 entries, 1048576 integer slots,
objects with 17..512 elements); full keys include heap object offset, permutation,
tag and depth. A busy entry or exhausted budget falls back without truncation.
Indices reset with the segment heap. No canonical state heap is copied and
canonical fingerprint remains before global visited insertion.

`TLC_GPU_SAFETY_SPLIT_CHECKS=1` uses 262144 roots-only successor descriptors per
batch. Producer, invariant and consumer kernels execute in order on the compute
stream. Neither descriptor buffers nor their segment heap may be reused before
consumption. Source counts include all valid successors before dedup; deadlock
runs after all batches. Queue overflow explicitly fails the uncommitted layer.
Both flags default to off in native code; the prepared launcher enables them.

Failure capture is separate from benchmarking:

```bash
CUDA_VISIBLE_DEVICES=1 TLC_GPU_SAFETY_FAILURE_CAPTURE=1 \
  bash tools/run_multipaxos_safety_compute.sh profile \
  2>&1 | tee /tmp/multipaxos_safety_failure.log
python3 tools/inspect_gpu_safety_failure.py /tmp/tlc-safety-failure-PID-depth-22-source-N.bin
```

The first published failure includes encoded original source roots, expression
entry current/next roots, exact local bindings, operation, expression, domain,
choice and original IR status, including domain-normalization failures outside
expression evaluation. Boolean enum helpers that expose no raw IR status are
marked unclassified rather than inventing a cause. The version-2 file contains the immutable arena
and program; the inspector also supports version 1. The joined segment replays
one failing expression on a separate arena, once with optimized evaluation and
once with the interpreter, with offset memoization disabled and visited untouched.
An enum-choice failure records its location but has no expression replay. This
does not constitute a CPU TLC replay or proof of equivalence. A real depth-22
capture is required before claiming that specific runtime defect is diagnosed
or repaired. Capture adds substantial thread context/storage overhead; disable
it for timings.

The separate CPU source replay tool restores original source roots and expands
one `Next` using TLC, checking configured successor invariants without a visited
set or BFS. It verifies saved IR layout/opcodes/operands against the supplied
model/compiler (allowing the uniform constant-heap base relocation), and rejects
mismatches. Model-value/string decoding also validates registered metadata.
CPU action numbering differs from GPU branch numbering, so this expands all CPU
actions for the single source rather than treating GPU branch 25 as CPU action 25.

```bash
mkdir -p /tmp/tlc-safety-replay-classes
/usr/local/jdk/jdk-12/bin/javac \
  -cp tlatools/org.lamport.tlatools/dist/tla2tools.jar \
  -d /tmp/tlc-safety-replay-classes tools/GpuSafetyFailureReplay.java
TLC_GPU_SAFETY_INVARIANT_PLAN=1 /usr/local/jdk/jdk-12/bin/java \
  -cp /tmp/tlc-safety-replay-classes:tlatools/org.lamport.tlatools/dist/tla2tools.jar \
  GpuSafetyFailureReplay experiment/simple/MultiPaxos-SMR MultiPaxos_MC MultiPaxos_MC \
  /tmp/tlc-safety-failure-PID-depth-22-source-N.bin
```

`--self-test` in place of the artifact constructs an in-memory version-2 fixture
from the model's initial source and exercises the same reader/decoder. MultiPaxos
and a small positive fixture pass this test; a small negative invariant fixture
correctly throws. A successful CPU replay narrows the investigation but does not
validate the failing GPU candidate's dynamic bindings or updates. Combine it
with the two GPU expression replays and saved bindings; CPU/GPU successful
single-state runs are not whole-model equivalence evidence.

## Device profiling

P100 is Pascal (GP100, sm_60). This machine's CUDA 12.4 `ncu --list-chips` lists
Volta and newer chips, not GP100. Nsight Compute cannot collect P100 kernel
counters. Use a compatible nvprof/CUPTI setup on P100 and query supported metrics
first; profile only a few representative kernels with a bounded fixture/run.
Metric replay results are not ordinary benchmark timings. On a supported GPU,
use Nsight Compute LaunchStats, Occupancy, MemoryWorkloadAnalysis, SourceCounters
and WarpStateStats to inspect registers, local traffic, branching and atomics.

```bash
CUDA_VISIBLE_DEVICES=1 /usr/local/cuda-12.4/bin/nvprof --query-metrics
/usr/local/cuda-12.4/bin/cuobjdump --dump-resource-usage libtlc_gpu_checked_safety.so
```

## Acceptance and timing

`tools/gpu_checked_acceptance.py run` supports `cpu`, `safety-compute-baseline`,
`safety-compute-profile` and `safety-prepared`. The prepared variant requires
`--prepared-actions`. All comparison variants use one candidate lane and the
same semantic checks. Baselines clear inherited compute/sample/action settings.
For verification, compare generated/distinct/depth, layer fingerprint sets and
negative invariant/deadlock fixtures. Fingerprint equality does not establish
full state-set equivalence; the tool continues to report that limitation.
The preparation path's selected action IDs are included in verification metadata
and must match before the acceptance tool permits a benchmark.

For final timing, use prepared with `--sample-every 0`, or:

```bash
TLC_GPU_SAFETY_SAMPLE_EVERY=0 TLC_GPU_SAFETY_LAYER_PROGRESS=0 \
  TLC_GPU_SAFETY_FAILURE_CAPTURE=0 TLC_GPU_SAFETY_IR_MAP=0 \
  CUDA_VISIBLE_DEVICES=1 bash tools/run_multipaxos_safety_compute.sh prepared 25,10,40
```

Host tests extract the actual cursor, preparation/range kernels, direct equality,
and EXCEPT helpers into C++ stubs. They verify dependent and empty domains,
prefix guard/update restoration, candidate coverage, pre-dedup source counts,
duplicate successors, queue capacity failures, binding/error semantics and
persistent output ownership. They do not test CUDA concurrency or GPU/CPU full
model equivalence. This workspace cannot access a working NVIDIA driver; GPU
profiling, the depth-22 failure reproduction, full canonical state-set comparison,
GPU negative-property fixtures and performance acceptance remain pending.
