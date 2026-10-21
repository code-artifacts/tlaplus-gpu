# Independent Safety Layer Pipeline

This increment changes the finite safety backend only. Legacy CUDA/Java,
checked host/semantic/generic backends, the JAR and model files are unchanged.
Every new native switch defaults to zero. Existing safety commands remain
on their previous execution plan unless a new switch is explicitly set.

## Execution and Diagnostics

`TLC_GPU_SAFETY_LAYER_PROGRESS=1` enables batch completion events and a
five-second heartbeat while waiting for Next or accepted compaction. Reports
identify the depth being expanded, processed sources, completed input segments,
active source range, device phase durations, CPU pageable memcpy durations,
compaction retries, encoded output bytes and bytes per state. Device time is
collected with CUDA events; it includes only completed phase samples. An active
phase has a separate CPU wait duration. Next includes invariants, canonical
fingerprints and visited; these fused operations require PROFILE=1 thread-cycle
attribution for finer analysis. Overlapping phase durations are not additive.

Processed sources mean completed action batches, not a committed BFS layer.
Completed segments mean computation and output submission completed; the final
D2H events, counts, readiness and error checks still precede layer commit.
Diagnostics introduce events and a polling interval; disable LAYER_PROGRESS
and PROFILE for final performance measurements.

## Filter Index

`TLC_GPU_SAFETY_FILTER_INDEX=1` requires COLLECTION_IR=1. The existing IR
analyzer recognizes read-only filter predicates, including field selection and
equality used for message type, ballot and slot filtering. Identical lowered
predicates share metadata. A bounded segment-local table caches an ordered
filtered set, keyed by predicate, original immutable domain offset, and every
external current/next/local binding read by the predicate. The bound element
is supplied by the domain. Hits restore the last bound element after a nonempty
filter; empty filters preserve its entry value. Cardinality can reuse an existing
index but a count-only miss keeps the original allocation-free count loop.

Only successful results publish after a device memory fence. Unpublished,
unsupported, saturated or absent entries use the existing evaluator without
spinning. The table is cleared on the compute stream before each input heap is
replaced. CHOOSE order, value comparisons, errors and invariant checks retain
their existing implementations. Guard/function reuse still requires the prior
complete expression-dependency plan; there is no speculative result reuse.

This is a result index for complete predicates, not a global database of message
fields. Equivalent predicates with different instruction sequences or different
domain offsets do not automatically share an entry. Lookup currently follows
domain normalization, so it avoids predicate traversal/materialization but
does not bypass mandatory normalization. State heap canonicalization is still
a permutation view and fingerprint before visited, not a copied canonical heap.

## Selective Candidates

`TLC_GPU_SAFETY_SELECTIVE_CANDIDATES=1` with ACTION_GROUPED=1 assigns multiple
task lanes to branches containing a filtered enumeration. Other branches have
one task lane. Flat candidate products smaller than 32, and the selected nested
filtered domain smaller than 32, execute candidate traversal on lane zero. Remaining launched
lanes may perform initial domain preparation before exiting; this is not a
separate runtime candidate queue. Nested branches stripe the first compiler-
identified filtered enumeration, including a late inner enumeration. Outer
bindings and deeper dependent domains remain completely covered. A nonzero
lane skips only the current short/empty inner binding; a later outer binding
can have a long domain and still use every lane. All source successor counters still
count valid successors before global deduplication.

## Bounded Frontier Caches

`TLC_GPU_SAFETY_PINNED_PAGE_POOL=1` uses one recyclable 64KiB page arena within
the configured pinned budget. Current and next layers share it. Consumed source
pages are released only after input DMA and computation have completed. Outputs
retain their pages until consumed; pinned exhaustion uses malloc CPU backing
and the existing bounded pinned upload/download staging buffers. Existing
double-buffered streaming prefetch is retained. Fragmentation can still cause
pageable fallback. The page budget covers the frontier arena; fixed staging
buffers are separate pre-existing allocations.

`TLC_GPU_SAFETY_CACHE_ADAPTIVE=1` chooses the device cache after input buffers
are reserved, with a default VRAM reserve of max(2GiB, freeBytes/2), rather than
the old freeBytes/8 cache ceiling. CACHE_RESERVE_BYTES can explicitly override
the reserve. Allocation failure reduces the cache budget. Recent next-layer
outputs replace older cached outputs in that layer's arena, only after prior
compute/D2D completion. Every evicted segment retains CPU backing. This is
bounded recent-output retention, not a claim of optimal LRU or measured overlap.
The two-layer device arena remains independent of the visited table, whose
global capacity is still limited by VRAM.

## Encoding and Acceptance

Each diagnostic layer records input/output bytes per state, accepted chunk
minimum/maximum size, successful sharing hits/misses and compaction retry count.
The offset-keyed sharing table can copy separate but equal objects; competing
symmetry-equivalent representatives can also have different physical sharing.
Filter result reuse reduces repeated set allocation for exact index hits. This
increment does not introduce unsafe fingerprint-only object merging or change
stored state representatives. If encoding remains larger, these counters and
the filter hit rate are needed to distinguish materialization from chunk-size
or representative effects. Retry repeats accepted compaction only, preserving
Next and global visited results.

Run the complete model manually on the target GPU:

```bash
CUDA_VISIBLE_DEVICES=1 bash /root/tlaplus-gpu/tools/run_multipaxos_safety_pipeline.sh
```

Use CANDIDATE_LANES=1 as the selective-splitting control. Toggle FILTER_INDEX,
PINNED_PAGE_POOL and CACHE_ADAPTIVE individually for attribution. The launcher
keeps fp=80 and seed=-4330492216481199137, enables native frontier, uses a 512MiB
pinned frontier budget and a 1GiB device frontier budget, and allows budget
overrides through FRONTIER_PINNED_BYTES/FRONTIER_DEVICE_BYTES (with the usual
TLC_GPU_SAFETY_ prefix). No target-GPU speedup or semantic equivalence is claimed
from compilation or host tests. Compare full canonical state sets and negative
property tests, not only successful generated/distinct/depth counts.
