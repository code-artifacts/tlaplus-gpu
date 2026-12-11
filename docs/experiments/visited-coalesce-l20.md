# TLC GPU: coalescing the visited-table allocation

This is an experimental candidate, not a change to the default release. It does
not change the visited capacity, byte layout, page directory, fingerprint,
stable IDs, state ordering rules, acquisition/publication protocol, or which
properties are checked. No model metadata or names enter the decision.

## Finding and implementation

The verified L20/Java 17 baseline is `dist/rust-l20`, with Rust IR and source
scheduling enabled. Fast Anything was used with the forwarding launcher; only
the CUDA activity of the real JVM (not the launcher's wait) is interpreted.
Before the first device kernel, RM7, Dijkstra and MCPaxos recorded respectively
1,594 / 1,599 / 1,591 CUDA allocations, plus 1,564 memsets each. The allocator
accounts for 3 × 512 page allocations and memsets in this legacy64 layout.
Neither RM7 nor Dijkstra's separate visited-counter run found a second target
fingerprint per staged transition. Resumable probing already does the early hit
check; the counters do not imply that caching or changing identity is safe.

| Diagnostic baseline | Target FP / explicit staged edge | Probe loops / edge | CAS attempts / edge | Early visited hits / edge |
|---|---:|---:|---:|---:|
| TwoPhase RM7 | 1.000 | 1.140 | 0.124 | 87.6% |
| Dijkstra MC | 1.000 | 1.345 | 0.333 | 66.7% |
| MCPaxos | 1.000 | 1.140 | 0.124 | 87.6% |

Probe loops include contention reloads and are not a count of different
occupied slots. These diagnostics cover the explicit-edge staging path;
the source-lookup counter counts the uncached edge path, not all CSR source
hashing. Diagnostic logs contain per-layer frontier transfers and are not
benchmark times.

The candidate batches up to 32 pages per allocation (up to 256 MiB per key or
digest slab at the default page size). It retains the existing device page
addressing and frees only slab bases. Small tables, the reference fault-injection
path and slab allocation failure use the reference per-page allocator. The
candidate logs 52 visited allocations at the default capacity instead of the
1,540 requested by the reference algorithm; the logical allocation size is
10,737,430,532 bytes in both cases. The time saved is primarily fixed startup
overhead, so it should not be extrapolated to long-running models. Rust remains
enabled in both releases; the measured host hotspot lives in the CUDA allocator.

## Reproduce

From the repository root, with Java 17, CUDA and a Rust compiler in PATH (or
`RUSTC` pointing to one):

```bash
bash tools/build_gpu_visited_coalesce_l20.sh /tmp/tlc-visited-coalesce
/tmp/tlc-visited-coalesce/tlc-gpu MODEL.tla MODEL.cfg
TLC_GPU_VISITED_COALESCE=0 /tmp/tlc-visited-coalesce/tlc-gpu MODEL.tla MODEL.cfg
TLC_GPU_CHECKED_SOURCE_SCHEDULING=1 TLC_GPU_RUST_IR=1 ./dist/rust-l20/tlc-gpu MODEL.tla MODEL.cfg
```

The clean build rebuilds the unified JNI library for compute_60 → sm_89, links
the existing Rust planner, and copies the exact baseline JAR. No Java/JNI ABI
change or default launcher replacement is involved.
On this host the build used `rustc 1.100.1` from
`/home/ubuntu/Documents/Codex/2026-12-08/warpspec-tla-gpu-praveen-perera-apache/outputs/warpspec/.toolchain/bin/rustc`;
set `RUSTC` to that executable if `rustc` is not in PATH.

## Evidence

Evidence root: `states/unknown-gpu-speed.s1wSQ9ow`. See `protocol.md`,
`inputs.sha256`, `baseline.sha256`, `candidate.freeze`, `build.log`, `profile/*/trace.json`,
`verify.jsonl`, the per-arm verification logs, and `held.jsonl`. The three
holdout families were frozen before running candidate performance.

RM7's 296,448 normalized state values matched the CPU in all 23 recorded BFS
layers (baseline, candidate disabled and enabled). Five small fixtures
reported the expected classes: initial and successor invariant, action on an
already visited target, deadlock, and temporal violation. Some GPU failures
report a checked-native violation without the fully rendered counterexample
produced by CPU TLC. Preserve this distinction. GuardGap reproduced an existing
CPU/GPU disagreement in both binaries; it is not a correctness pass.

In a separate RM7 Nsight Systems run, CUDA malloc calls went from 1,665 to
177 and synchronous memset calls from 1,564 to 76. Maximum outstanding
CUDA device allocations were 16,859,171,557 bytes in both arms (trace-derived,
not NVML device-wide VRAM). Both reported zero compaction retries over the
23 layers. These observations are not formal wall times.

## Formal serial A/B results

All passing rows below have 7 independent runs per arm, unchanged input and
properties, matching GPU generated/distinct/frontier counts in every recorded
layer, and a final empty queue. Times are unprofiled whole-process wall medians.

| Role | Model | Baseline | Candidate | Wall time saved | TLC Finished in, B/C |
|---|---|---:|---:|---:|---|
| Development | TwoPhase RM7 | 1.912 s | 1.787 s | 6.55% | 01s / 01s |
| Development | Dijkstra MC | 5.785 s | 5.642 s | 2.46% | see dev.jsonl |
| Holdout | Slush Medium | 16.908 s | 16.656 s | 1.49% | 15–16s / 15–16s |
| Holdout | CoffeeCan 3000 | 13.651 s | 13.309 s | 2.51% | 11s / 11s |
| Holdout | Byzantine broadcast | Incomplete | Incomplete | — | Not a timing sample |

CoffeeCan retained its original state, action and temporal properties and the
two arms logged 9,000,001 CSR edges. Byzantine hit the existing 2,097,152
edge capacity in both arms at the same completed BFS depth (6). The abort
times are not speed results. Coverage on the frozen holdouts was 2/3; the
geomean speedup among the completed holdouts was 1.0204×, with 0/3 qualifying
wins and no demonstrated >3% regression among completed holdouts. **Do not
enable in the existing release by default.**

RM11 was scheduled as a separate scale probe. Its redundant Fast Anything
scan was stopped early to release the GPU after measuring the same family
with RM7; it provides no timing result. For MCPaxos the Fast Anything
reference and attribution run are diagnostic, not a repeated candidate A/B.

Full timing rows: `dev.jsonl`, `held.jsonl`, `held-more.jsonl`. Min/max and
individual observations: `dev-summary.txt`, `held-summary.txt`. Patch relative
to the working tree at the beginning of the task: `visited-coalesce.patch`.

Same-binary RM7 toggle control (`dev-toggle.jsonl`, seven runs per arm):
off 1.926 s median (range 1.918–1.932), on 1.787 s
(1.781–1.793), 7.20% less wall. This isolates the allocation policy
from incidental differences in the rebuilt library.

Separate holdout device-allocation traces in `held-memory/` measured
16,212.2 MiB for Slush and 16,193.4 MiB for CoffeeCan, unchanged in each
pair. These are outstanding CUDA device allocations, not driver/device-wide
VRAM peaks. Neither the Byzantine failure nor unpaired development probes
contribute to the speed or peak-memory comparison.
