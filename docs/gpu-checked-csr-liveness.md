# Checked-auto CSR liveness

For the current unified mode, see [gpu-checked-unified.md](gpu-checked-unified.md).
The CPU label path uses the same canonical-ID CSR as the native label path.
Unified may move SCC to CPU on this graph, but never falls back to a second
fingerprint-identified graph. The fallback/counterexample statements below
describe the older explicit host compatibility mode.

The checked-auto path keeps one shared, memory-mapped CSR graph and checks
TLC's possible error models directly on stable state IDs. The historical
`GpuTlaGenericFrontier` and `libtlc_gpu.so` are unchanged by these optimizations.

## Execution

1. GPU checks action properties before visited-state deduplication, including
   transitions to previously visited states.
2. GPU deduplicates ordinary edges by source/target ID. Synthetic stuttering
   is stored as one self-action mask and presence flag per source, not an edge.
   Real self transitions merge into this metadata.
3. CSR edges contain only target IDs and action masks. Source rows store the
   fingerprint, state-label mask, self-action mask and fairness-enabled mask.
   A target's fingerprint and state labels are queried through its stable ID.
4. At the final liveness check, GPU cyclic-core trimming applies each possible
   error model's eventual-always action filter. Singleton candidates are kept
   only when their self-action and state masks can meet that error model.
5. CPU runs iterative Tarjan on the remaining implicit state/tableau product.
   It checks infinitely-often state/action requirements and tableau promises.
   An empty tableau is unsatisfiable and needs no SCC search.
6. If an accepting SCC is possible, full-prefix reachability confirms whether
   it is reachable. Prefix traversal uses all original edges, including
   implicit stuttering, and does not apply recurrent fairness filters.

Successful supported checks do not materialize separate TLC DiskGraphs.
Unsupported layouts or memory limits fall back to standard LiveCheck.
Detected violations also use standard LiveCheck to generate counterexamples.

The GPU trim workspace holds one base topology and returns only dense candidate
vertex IDs. This is a hybrid SCC implementation, not a complete GPU SCC solver.
The shared host CSR is still retained for prefix checks and counterexamples;
these changes do not eliminate the BFS graph's initial D2H transfer. If GPU
capacity is insufficient, an equivalent linear CPU trim uses that same CSR.

## Action-property classification

A temporal obligation is discharged only if it requires a negated boxed action
label whose positive program, constant heap and variable layout exactly match
a property checked successfully on every generated GPU edge. Unsupported or
host-only properties cannot supply this certificate.

TLC already extracts CoffeeCan's `MonotonicDecrease` and `LoopInvariant` as
action properties. Its remaining five temporal branches must still be checked;
they cannot be skipped simply because those two properties passed. One branch
has an empty tableau and is excluded by construction.

## Configuration and measurement

Keep the model's original `SPECIFICATION`, `PROPERTY` and `INVARIANT` settings.
Use these properties with the existing GPU resource settings:

```text
-Dtlc.gpu.generic.execution.profile=checked-auto
-Dtlc.gpu.generic.frontier=gpu-segmented
-Dtlc.gpu.checked.live.direct=true
-Dtlc.gpu.checked.live.gpu.trim=true
```

Optional limits:

| Property | Default | Meaning |
| --- | --- | --- |
| `tlc.gpu.checked.live.direct.max.bytes` | min(1 GiB, Java max heap / 3) | Dense index, CPU trim and implicit product workspace budget |
| `tlc.gpu.checked.live.gpu.max.bytes` | `0` | GPU workspace limit; zero uses available device capacity |

Each tableau, its promises, and the combined action/state label layouts must
fit 64-bit masks for direct checking. Resource limits cause fallback rather
than omission of a temporal check. `live.gpu.trim=false` retains direct CSR
checking while using CPU trimming; `live.direct=false` forces standard graphs.

The final log reports vertices, ordinary edges, empty tableaux, certified
discharged obligations, candidate visits, trim backend and elapsed seconds.
A fallback log records the reason. Candidate visits are summed across possible
error models, not a count of globally unique candidate states.

For CoffeeCan3000, removing explicit self edges should leave 8,999,999 ordinary
edges after pair deduplication. This is an expected count, not a measured GPU
result. Total generated/distinct states should remain 18,000,002 / 4,504,500.
These optimizations target graph materialization and temporal checking time;
their full-scale speedup must be measured on a CUDA-capable machine.

## Per-process weak fairness

Checked-auto also accepts weak-fairness actions that are provably subrelations
of `Next`, such as Dijkstra's `WF_vars(proc(p))`. A startup-only coverage proof
specializes static finite existential bindings and traverses action unions.
It compares the resulting action programs and constant heaps. A guard can
narrow a fair action, but guards in `Next` are never discarded. Unproved
coverage or exhaustion of the proof's 4096-step limit retains host checking.
Bindings with runtime domains are not enumerated by this proof.

Once covered, each fairness-enabled bit is the OR of that action's
non-stuttering labels over all generated outgoing edges, before visited
deduplication. This reuses the existing native fairness-mask finalization and
compact CSR; the CPU need not re-enumerate `Next` or evaluate `ENABLED` for each
edge. Tableau state labels of the form `ENABLED <<A>>_v` use the existing
relation-existence executor with an explicit changed-subscript filter. Action
composition in this form still falls back to host evaluation.

The original three-process Dijkstra `MC.cfg` now compiles with nine action
label bits, all weak-fairness bits, and `supportsCompactLiveness=true`.
These bits follow TLC's checker layouts and may include the same action in
more than one temporal branch. With the direct and GPU-trim settings above,
Dijkstra uses the same shared CSR and trim selection as CoffeeCan. Neither
native library nor the historical legacy-fast implementation was changed.

CoffeeCan keeps the whole-`Next` fairness fast path, so it does not run the
additional coverage proof. Its compiled CoffeeCan32 IR, including all action
and state-label layouts, is unchanged by this extension.
No new full-state or per-branch graph materialization was added.

For the separate KVStore initialization fix and projection-cache optimization
on decoded symmetric states, see
[Checked-auto KVStore optimization](gpu-checked-kvsnap-optimization.md).
That extension retains CoffeeCan's compact CSR and GPU trim. KVStore's original
symmetry configuration still uses the existing decoded liveness edge sidecar.

## Verification

`GpuDirectLiveCheckTest` checks fairness, prefix reachability, promises, sparse
IDs, memory bounds, proof discharge and 240 random graphs against an independent
full-product transitive-closure oracle. `GpuCsrCoffeeCanIntegrationTest` compares
all five actual CoffeeCan32 branches with standard TLC LiveCheck and verifies
that direct checking leaves the DiskGraphs unmaterialized.

`GpuCheckedFairnessCoverageTest` exercises guarded action instances, finite
existential bindings, covered and uncovered unions, mismatched parameter
bindings and non-stuttering enabled labels. `GpuCheckedDijkstraTest` checks
compact compilation with the original three-process configuration.
`GpuCsrDijkstraIntegrationTest` uses a two-process CPU reference: 660 vertices,
1320 ordinary edges and two temporal branches. It compares edge-derived
enabled/taken masks with TLC's original action evaluation, verifies agreement
with standard LiveCheck and asserts that direct checking leaves every
DiskGraph empty. Java state collections in these integration tests are
reference fixtures only and are not part of the production GPU path.

The packaged JAR passed 36 focused tests after this extension. These checks
used CPU trimming because this environment could not connect to an NVIDIA
driver; native GPU execution and runtime improvements require a device rerun.

`GpuCsrEdgePipelineTest` covers the native callback's header validator with
literal v2 and v3 wire packets, including the v3 fairness section, and rejects
unknown versions, corrupt magic, truncated headers and incorrect capacities.

## Java rebuild

Ant's `dist` target only packages existing class files; it does not compile
changed Java sources. When the other checked classes are already current,
compile the CSR callback and successor compiler before packaging. Use an
isolated output directory because this checkout's `class/module-info.class`
belongs to a bundled dependency and interferes with javac's module detection.
This is a scoped rebuild, not a full source build.

```bash
cd /root/tlaplus-gpu/tlatools/org.lamport.tlatools
csr_build_dir=$(mktemp -d /tmp/tlc-csr-header-build.XXXXXX)
/usr/local/jdk/jdk-12/bin/javac --release 11 -cp class -sourcepath '' \
  -d "$csr_build_dir" src/tlc2/tool/gpu/GpuCsrEdgePipeline.java \
  src/tlc2/tool/gpu/GpuCheckedTlaSuccessorCompiler.java
cp "$csr_build_dir"/tlc2/tool/gpu/GpuCsrEdgePipeline*.class class/tlc2/tool/gpu/
cp "$csr_build_dir"/tlc2/tool/gpu/GpuCheckedTlaSuccessorCompiler*.class class/tlc2/tool/gpu/
/usr/local/jdk/jdk-12/bin/java \
  -Dant.home=/root/tlaplus-gpu/apache-ant-1.10.14 \
  -cp /root/tlaplus-gpu/apache-ant-1.10.14/lib/ant-launcher.jar \
  org.apache.tools.ant.launch.Launcher -f customBuild.xml \
  -Dnoclean=true -DBuild-Rev=1cfc92e \
  -Dgit.shortRevision=1cfc92e-checked-dijkstra-csr dist
```

Run the header regression test with `dist/tla2tools.jar` on the classpath
after packaging as well. This checks the shipped pipeline reader, not only
the source directory's freshly compiled classes.

```bash
/usr/local/jdk/jdk-12/bin/javac --release 11 \
  -cp dist/tla2tools.jar:test-class:lib/junit-4.12.jar:lib/hamcrest-core-1.3.jar \
  -sourcepath '' -d test-class test/tlc2/tool/gpu/GpuCsrEdgePipelineTest.java
/usr/local/jdk/jdk-12/bin/java \
  -cp dist/tla2tools.jar:test-class:lib/junit-4.12.jar:lib/hamcrest-core-1.3.jar \
  org.junit.runner.JUnitCore tlc2.tool.gpu.GpuCsrEdgePipelineTest
```
