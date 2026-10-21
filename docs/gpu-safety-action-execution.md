# Isolated safety action execution

This change modifies only `GPUFiniteSafetyTla.cu` and its new private
`GpuFiniteSafetyActionPlan.h`. No Java/JNI signature changes are required.
The original models/configurations, legacy frontier/CUDA source, legacy library,
checked host library, GPU-semantic library and generic library are untouched.
CoffeeCan's compact CSR and trim implementation remain in their existing library.

## Explicit activation

All new native switches default off, except candidate lanes which default to 1.
The existing safety command remains valid. Add these switches for the new path:

```bash
TLC_GPU_SAFETY_ACTION_DOMAINS=1
TLC_GPU_SAFETY_ACTION_GROUPED=1
TLC_GPU_SAFETY_COLLECTION_IR=1
TLC_GPU_SAFETY_CANDIDATE_LANES=1
```

They work with the existing `HOT_IR=1` and `ACTION_TASKS=1`. The complete launch
wrapper preserves the prior model, configuration, fingerprint, seed and resource
limits:

```bash
CUDA_VISIBLE_DEVICES=1 \
bash /root/tlaplus-gpu/tools/run_multipaxos_safety_actions.sh
```

Candidate partitioning is separately selectable. Measure one lane first, then
compare four lanes with the same checks and capacity settings:

```bash
CUDA_VISIBLE_DEVICES=1 \
TLC_GPU_SAFETY_CANDIDATE_LANES=4 \
bash /root/tlaplus-gpu/tools/run_multipaxos_safety_actions.sh
```

More lanes can increase redundant setup, allocation pressure and launch count;
they are not a promised speedup. Values 1..32 are supported. Values above 1
require both action-domain normalization and action grouping. Relational
programs, action-property/liveness capture or an oversized action grid retain
the original source kernel, selected before BFS. They never change visited
tables during search.

## Execution changes

1. Action `ENUM`, nested `ENUM` and expression quantifiers reuse a sorted,
   duplicate-free offset view. Stable insertion sorting invokes the original
   TLC semantic comparator; no full canonical state or nested value copy is
   made. Small concrete sets up to 256 entries use this path. Other domains
   retain their checked enumerator. Normalized elements are read by index.
   An empty function domain skips its unused range. Sorting allocates the offset
   view only after comparisons succeed, so rejected ordering adds no view heap.
2. Dynamic domain expressions are still evaluated under their current bindings.
   Domain caches key the resulting immutable heap object, never an expression
   ID alone. Dependency-aware expression reuse compares expression ID and every
   conservatively collected current/next/local root offset. Keys are compared
   in full; the hash only selects a bucket. Local output bindings are replayed.
   Input bindings for possibly unwritten output slots are also in the key, so
   empty loops and inactive branches cannot replay another caller's bindings.
3. Branch-major grids pad source groups to a warp boundary. Adjacent lanes run
   the same action and candidate partition on different sources. Padding lanes
   exit without generating successors. Flat Cartesian candidates are striped
   by ordinal; nested candidates partition only the outermost choice and fully
   exhaust each dependent inner domain. Non-enumerating branches run in lane 0.
   All candidates keep the original source ordinal and contribute to the same
   atomic valid-successor count before visited deduplication. Deadlock runs
   after all action/candidate launches finish.
4. Startup extracts forward-only, bounded scalar filter predicates into the
   existing eight-slot hot executor. Unsupported bodies keep the interpreter.
   `Cardinality({x in S: P(x)})` counts distinct ordered candidates directly
   without materializing the result set. Filters no longer recheck uniqueness
   when their enumerator already guarantees it. Concrete set union merges
   normalized views; unsupported sets, including incomparable element kinds,
   keep the original union implementation. Merge allocates its result only after
   comparisons succeed, preserving the fallback's output capacity.
   Iterative EXCEPT reuses the original root when the replacement has exactly
   the old leaf offset. Other updates retain persistent copying.
5. Long expressions with at most eight input/output dependencies can reuse
   successful results in a bounded 4,096-entry segment cache. This can reuse
   message filters, functions and bounded CHOOSE expressions when their exact
   dependencies repeat. `PeakVotedCmd` is not replaced by a model-name-specific
   maximum shortcut: unsupported/uncacheable CHOOSE retains the exact interpreter
   and its original choice order. No invariant is omitted on an assumed fact.

Memo entries have bounded probes and no publication spin-wait. A collision,
full cache, unpublished entry or unsupported dependency plan performs the
original computation. Successful memo results reference immutable values in
the current heap. Every cache is cleared on the compute stream before each
input segment replaces that heap. No offsets cross segment reuse.

Symmetry canonical fingerprint still precedes global visited insertion.
GPU-owned global visited, accepted staging, compaction, asynchronous D2H and
CPU-backed frontier segments retain their original lifecycle. The host commits
only after all segment outputs/events and error checks finish. CPU backing
expands frontier storage, not the GPU visited table capacity.

## Measurements and validation

Enable existing profiling and segment reporting for diagnosis:

```bash
CUDA_VISIBLE_DEVICES=1 \
TLC_GPU_SAFETY_PROFILE=1 \
TLC_GPU_SAFETY_SEGMENT_REPORT=1 \
bash /root/tlaplus-gpu/tools/run_multipaxos_safety_actions.sh
```

`profile enumeration` adds choice calls/cycles outside expression evaluation,
top-level domain ordering comparison counts, normalization cycles, direct filter
calls, filter-count/merge-union/no-op-EXCEPT calls and dependency memo hits/misses.
Recursive enumeration/normalization timers are inclusive thread cycles; do not
sum them with expression or fused-kernel timings to obtain elapsed time.
Ordering counts exclude recursive comparisons inside a compared nested value.
Existing CUDA events remain the source of device elapsed time. Profiling adds
atomics and must be disabled for throughput comparisons.

The acceptance runner now provides incremental backends `safety-action-domains`,
`safety-action-grouped`, `safety-collections` and `safety-candidates`. It explicitly
resets all new flags for CPU and old-backend baselines, preventing inherited
shell settings from contaminating a comparison.

Host checks cover padded action grids, complete candidate partition coverage,
stable ordering/duplicate representatives, dependency analysis and predicate
jump relocation. An additional CPU harness compiles the actual CUDA branch
cursor with mocked expression domains, checking dependent empty domains,
duplicate values and non-enumerating branches against one-lane results.
These checks do not establish GPU cache publication correctness or full TLC
equivalence. Full positive/negative model checks, per-layer canonical states and
performance measurements remain necessary on the target GPU.

The expression-memo host regression also exercises the actual dispatch function:
current, next and local binding changes miss the cache; hits replay local outputs;
unwritten output bindings remain isolated; heap resets recompute identical
offsets; failures, full buckets and unpublished entries use normal evaluation.
This serial harness does not exercise concurrent CUDA publication.

Build only the isolated P100 library:

```bash
GPU_SAFETY_ARCH=sm_60 \
bash /root/tlaplus-gpu/tools/build_gpu_checked_libraries.sh safety
```

The JAR does not need rebuilding for this native-only change.

## Verification record (2026-10-11)

The current safety library contains `sm_60` cubins and all 33 JNI export names
match `GPUFiniteSafetyKernel.java`. The action-plan C++ executable, three native
host regression tests, the hot-plan C++ executable and nine acceptance-tool tests
passed. A socket-free CPU TLC evaluation also confirms that an empty function
domain does not enumerate its unused heterogeneous range. Launch scripts pass
`bash -n`. No full GPU model run or measured speedup is recorded: the local
NVIDIA driver is inaccessible.

Legacy Java/CUDA source and MultiPaxos model/configuration files match the saved
baseline. Legacy, checked-host, GPU-semantic and generic library hashes are
unchanged; the JAR retains its previous hash.

```text
libtlc_gpu_checked_safety.so:
d5b34295ece1fd70686b6f33234668a39217c3d313dac94298f65ae8acc30c28
tla2tools.jar (unchanged):
04e0f90924e5c38512bd5d3caf2fae0203aadf358d14ad794f9c5eb93e47bf2c
```
