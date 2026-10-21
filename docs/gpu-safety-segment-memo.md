# Safety segment memo optimization

This increment targets `libtlc_gpu_checked_safety.so`. Legacy, host, semantic
and generic libraries retain their previous binaries. The original model files
are unchanged. CPU-backed native segments, global GPU visited, compaction,
asynchronous output and whole-layer commit remain in use.

## Evidence and scope

The profiled MultiPaxos run through depth 16 reports approximately 3,062 seconds
in the fused successor kernel, 0.297 seconds in compaction and 0.037 seconds in
device-to-host copies. The source maps timer slots 0/1/2 to invariants,
canonicalization and visited; the remaining source/action-task cycles are
reported as `nextThreadCycles`. In that log, approximately 98.4% of the summed
thread cycles are remaining Next work, not invariant evaluation. Thread cycles
are overlapping thread measurements, not additive wall-clock timings.

This identifies successor evaluation as the priority; it does not establish
which expression dominates. Per-expression profiling is added to identify that
question on the target GPU. No GPU speedup has been measured locally.

## Explicit switches

All new switches default off. They apply only to the safety library:

* `TLC_GPU_SAFETY_NEXT_MEMO=1`: cache completed recursive equality checks by
  exact ordered value-offset pairs in the active segment heap; reuse normalized
  concrete quantifier domains within that segment.
* `TLC_GPU_SAFETY_INVARIANT_PLAN=1`: compile state-independent membership domains
  into lazy constant descriptors, and cache successful structural membership
  checks by exact value/schema offsets. Domain normalization is shared with Next.
* `TLC_GPU_SAFETY_SEGMENT_REPORT=1`: report segment start, kernel submission and
  successor completion independently of committed BFS-layer progress. No extra
  CUDA synchronization is inserted by this switch.
* Existing `TLC_GPU_SAFETY_PROFILE=1`: collect device events, per-invariant
  counters, the eight most expensive expression IDs and memo hit/miss counts.
  Disable profiling, diagnostics and timeline for throughput measurements.

TypeOK compilation for the unchanged MultiPaxos model shrinks from 872 IR words
to 362, with 683 words of constant descriptors. Dynamic type bounds continue
to read state variables. This is a compiler reduction, not a speedup measurement.

Both memo optimizations can be combined with the existing HOT_IR and ACTION_TASKS
switches. Test NEXT_MEMO independently first: TypeOK is a secondary cost in the
available profile.

`bash /root/tlaplus-gpu/tools/run_multipaxos_safety_memo.sh` supplies the complete
explicit safety command using the original MultiPaxos configuration. Set
`TLC_GPU_SAFETY_INVARIANT_PLAN=0` to measure Next memo alone, or set both new
switches to zero for the old optimized execution. The script deliberately omits
`-deadlock`, which would disable the required deadlock check.

## Correctness boundaries

The hash selects a bucket only. A hit compares the complete key. Equality results
retain ordered endpoints and store true or false from the original checker.
Structural membership stores only completed successes. Neither table stores a
canonical fingerprint in place of value equality. Symmetry canonical fingerprint
still precedes global visited insertion; no full canonical heap copy is added.
The original recursive equality implementation remains unchanged; its dispatch
entry consults the memo for repeated compound pairs. This avoids inserting the
new atomic lookup into every recursive invocation.

Tables allow at most eight probes. Collisions, full buckets or unpublished
entries perform the original check independently; no lane waits for another
lane to publish. Values and schemas are immutable when checked. Equality cache
references must belong to the active global heap; stack-created temporary keys
are excluded. Primitive values and strings retain their cheap original checks;
only tuple, set, function and record pairs enter the equality table. Membership
reuse requires a constant schema in the fixed prefix.

All tables are cleared on the compute stream before every input segment, after
the preceding segment's work completes. No offsets are retained after source
heap replacement. Normalization retains the original comparison/CHOOSE order,
duplicate handling and cardinality validation. These optimizations do not omit
invariants, alter valid-successor counts or rebuild visited on retry.

With both switches, two 262,144-entry tables and one 65,536-entry table use about
9 MiB. Saturation reduces hit rates rather than correctness. The global visited
table remains limited by available GPU memory; CPU backing expands frontier
storage only.

## Validation

The new compiler tests cover constant versus dynamic domains and restoration of
the original compiler scope. Host compilation of the actual recursive CUDA
membership helper is compared with TLC on valid and invalid nested records,
functions, tuple functions, missing/extra fields and empty domains. The key test
covers ordered pairs and the maximum signed offset. These host tests do not
exercise device publication, cache races or GPU domain-ordering execution.

`tools/gpu_checked_acceptance.py` adds `safety-nextmemo`, `safety-typeplan` and
`safety-memo`. It explicitly clears all new environment switches for baseline
runs, preventing shell inheritance from changing CPU/old-safety comparisons.
Run CPU, old checked-auto, old optimized safety and new memo safety with fixed
fp=80, seed and unchanged configuration. Compare state totals, depth, per-layer
canonical states and negative-property cases before performance claims.
Fingerprint-only agreement remains a preliminary check, not a proof of exact
state-set equality. GPU equivalence and concurrency tests are pending on a
machine with a working NVIDIA driver.

## Rebuild record (2026-10-11)

JDK 12 JAR and CUDA 12.4 `sm_60` safety library rebuilt successfully. All 33
safety native method names match the library exports. Compiler probes, nested
membership/TLC host-oracle tests, execution-plan tests, three checked library
isolation tests, two C++ helper tests and 13 Python validation-tool tests passed.
The original legacy frontier and CUDA source compare byte-for-byte with the
pre-change snapshot. Legacy, host, semantic and generic library hashes match
that snapshot. Original `experiment/simple` files were not edited.

```text
tla2tools.jar:
04e0f90924e5c38512bd5d3caf2fae0203aadf358d14ad794f9c5eb93e47bf2c
libtlc_gpu_checked_safety.so:
4cc28965405bf1bc2103a967de0ac0f6eabe9a49851f622fb333cad55fe473ea
```

The current sandbox cannot access the NVIDIA driver. No full GPU model run,
device concurrency verification, exact state-set equivalence or measured
performance improvement is recorded here.
