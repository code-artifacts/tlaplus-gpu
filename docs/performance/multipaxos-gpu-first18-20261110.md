# MultiPaxos GPU exploration: first 18 layers

## Evidence and scope

- Source: /data/multipaxos-gpu-highmem.v0EtZo/run.log, layers 1 through 18 only.
- CPU reference: /root/.codex/attachments/d5820176-4091-4ad5-9437-751efd62bc81/已粘贴的文本.txt.
- Model: experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.tla.
- Configuration: experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg.
- GPU path: CHECKED_AUTO_UNIFIED / checked-auto-gpu-segmented, physical GPU 1, P100 16 GB.
- Java 12; JAR revision label e45f948. This label does not verify the native library or uncommitted source version.
- One worker, fp=7, seed=-5734004583031568852.
- No Compute Sanitizer in this run. Single-run observations, not a repeated benchmark.
- No error is reported through layer 18; this is not a completed model check.

## Parameters

| Parameter | Value |
|---|---:|
| Java initial / maximum heap | 8 / 96 GiB |
| GPU stack bytes per thread | 98304 |
| Global hash capacity | 134217728 slots |
| Extra working heap words | 134217728 (1 GiB) |
| Working heap GC | false |
| Batch states / input segment maximum | 32768 / 32768 |
| Accepted staging maximum | 1048576 states |
| Output maximum | 32768 states |
| Output heap words | 33554432 (256 MiB per buffer; two buffers) |
| Edge staging maximum | 1048576 |

## Metric definitions

Generated, distinct, transfer bytes, calls, and segmentHeaders are cumulative counters.
Per-layer generated = current generated minus previous generated.
For depth 1, previous generated is 0 and previous distinct is 1 (the initial state).
New distinct = current distinct minus previous distinct; it equals the reported frontier in all 18 layers.
Input states = previous layer's frontier, or one initial state for depth 1.
A completed depth k expands its input frontier and discovers the depth k frontier for the next expansion.
Layer seconds = layerWallMs / 1000. Generated/min = per-layer generated * 60 / layer seconds.
Summed layer times exclude initialization, between-layer output, and other unmeasured wall time.
The Java timing field segments counts JNI input batches, not individual GPU kernel launches or transfers.
Native wall time includes native orchestration, packing, transfers and synchronization; it is not pure GPU kernel time.
heapPeakWords measures the working heap high-water mark, not total GPU memory.
dynamicHeapWords is cumulative output data, not live GPU memory.
D2H wait counters are narrowly instrumented waits; they are not total PCIe transfer time.

## Per-layer data

| Depth | Input states | Generated in layer | New distinct/frontier | Cumulative distinct | Layer seconds | Generated/min |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 6 | 7 | 0.037 | 9,637 |
| 2 | 6 | 24 | 18 | 25 | 0.088 | 16,408 |
| 3 | 18 | 60 | 42 | 67 | 0.220 | 16,372 |
| 4 | 42 | 150 | 78 | 145 | 0.489 | 18,419 |
| 5 | 78 | 312 | 150 | 295 | 0.906 | 20,672 |
| 6 | 150 | 684 | 324 | 619 | 1.415 | 29,013 |
| 7 | 324 | 1,650 | 780 | 1,399 | 2.128 | 46,527 |
| 8 | 780 | 4,092 | 1,968 | 3,367 | 2.870 | 85,548 |
| 9 | 1,968 | 10,272 | 4,854 | 8,221 | 4.069 | 151,458 |
| 10 | 4,854 | 25,506 | 11,700 | 19,921 | 6.295 | 243,123 |
| 11 | 11,700 | 63,054 | 28,038 | 47,959 | 11.631 | 325,261 |
| 12 | 28,038 | 157,644 | 67,614 | 115,573 | 23.830 | 396,919 |
| 13 | 67,614 | 399,066 | 164,196 | 279,769 | 86.993 | 275,240 |
| 14 | 164,196 | 1,002,918 | 389,946 | 669,715 | 220.104 | 273,394 |
| 15 | 389,946 | 2,405,646 | 868,674 | 1,538,389 | 542.198 | 266,211 |
| 16 | 868,674 | 5,309,004 | 1,765,578 | 3,303,967 | 1275.092 | 249,818 |
| 17 | 1,765,578 | 10,531,386 | 3,233,760 | 6,537,727 | 2765.699 | 228,471 |
| 18 | 3,233,760 | 18,554,490 | 5,328,198 | 11,865,925 | 5287.939 | 210,530 |

## Aggregate results

- Sum of layer times: 10232.000736 seconds = 2 h 50 min 32 s.
- Generated successor candidates: 38,465,964.
- Distinct states including the initial state: 11,865,925.
- Next frontier: 5,328,198.
- Mean throughput over layer times: 225,563 generated/min; 69,581 new distinct/min.
- Native wall time: 9685.369 seconds (94.66%).
- CPU accepted-state checks: 546.608 seconds (5.34%).
- Layers 16-18 consume 91.17% of all measured layer time.
- Layer 18 alone consumes 51.68%.
- Approximately 69.15% of generated candidates did not add a new distinct state; this includes repeated candidates and is not a measured pure duplicate-classification counter.
- Recorded H2D bytes: 6,540,309,060 (6.091 GiB).
- Recorded D2H payload: 11,969,259,648 (11.147 GiB); D2H headers: 17,472 bytes.
- Recorded H2D / D2H calls: 569 / 1329.
- Working heap peak: 68,813,473 words = 525.005 MiB, about 51.3% of the extra working-heap allocation.
- Hash occupancy estimate: 8.841%; semantic visited storage is approximately 2.5 GiB, fixed at allocation.
- These counters cannot establish GPU utilization, total live VRAM, or whether PCIe is the dominant cost.

## Interpretation

1. State-space growth explains most of the increasing layer duration: layer 18 generates 18.55 million candidates and discovers 5.33 million new states.
2. Generated throughput peaks at about 396919/min at layer 12, then declines to 210530/min at layer 18 (46.96% lower). Relative to layer 17 it declines 7.85%; relative to layer 16 it declines 15.73%.
3. Fixed small segments, increasing value sizes, fingerprint computation and packing are plausible contributors. Current timers do not isolate their causal contributions.
4. The native path accounts for 94.66% of total measured layer time. CPU accepted-state checks account for 5.34%; increasing Java heap alone has no demonstrated speed benefit.
5. Working heap and global hash occupancy are not near their configured limits. Increasing either has no demonstrated current throughput benefit; total VRAM headroom remains separate and unknown.
6. The 134217728-slot table cannot hold the CPU baseline's 222468367 distinct states. This run cannot complete that same state space with the current fixed-capacity visited design. Matching partial counters does not establish full semantic equivalence.
7. A next controlled experiment is batch.states=65536 and frontier.segment.max.states=65536, with all other settings and native library fixed. Compare matched layers and record working-heap peaks; doubling input size may exceed the 1 GiB working heap. Do not interrupt the existing run without user direction.

## CPU reference and limits of comparison

The supplied CPU run completed in about 6 h 7 min, with 608476261 generated and 222468367 distinct states, depth 37.
The GPU layer-18 distinct count is 5.33% of that total; generated count is 6.32%. Neither percentage is a time-completion estimate.
Do not compare GPU completed-depth labels directly with CPU mid-layer Progress labels.
For approximate workload context, the CPU log reports 38346177 generated / 11835085 distinct after 18 min 4 s, and 40189130 generated / 12319053 distinct after 19 min 4 s.
The GPU has 38465964 generated / 11865925 distinct after 170 min 32 s of summed layer time.
The logs therefore indicate this GPU configuration is substantially slower at a similar state-count scale.
This is not an exact speedup ratio: counts differ, the runs were not repeated, JVM heap and checkpoint settings differ, and GPU execution is incomplete.
A full-run GPU-vs-CPU acceleration claim is not supported.
