# Unified checked GPU execution

Implemented on the restored `b0a809a-checked-semantic` working tree, 2026-10-21.
The Git HEAD is still `b0a809a`; this document describes uncommitted changes.

## Selection

```text
-Dtlc2.TLCGlobals.useGPU=true
-Dtlc.gpu.generic.execution.profile=checked-auto
-Dtlc.gpu.generic.frontier=gpu-segmented
-Dtlc.gpu.checked.semantic.backend=unified
-Dtlc.gpu.generic.execution.report=true
```

`unified` is now the default semantic backend inside `checked-auto`. The global
execution-profile default remains `legacy-fast`, so selecting `checked-auto`
is necessary. Existing explicit `semantic.backend=host` or `gpu` settings still
select the old compatibility paths; remove or change them to use unified.
Resource settings for GPU memory and segment sizes remain necessary.

Unified loads `libtlc_gpu_checked_semantic.so` through `GPUCheckedKernel` and
the existing JNI facade. It incorporates generic CPU checks from host mode;
it does not load and run both native backends. `libtlc_gpu_checked_host.so`
remains for compatibility, and `libtlc_gpu.so` remains the legacy backend.
The old ambiguous `libtlc_gpu_checked.so` is not a unified dependency.

## Architecture

```text
CPU: parse/configure, enumerate Init, check initial properties once
  |
  +--> compile Next and checks; prove canonical capability
       assign each successor check to GPU or CPU before BFS
  |
  v
CPU current frontier: GpuHostBatch(dynamicHeap, int32 roots, descriptors)
  | H2D
  v
GPU segment -> internal batches -> Next
  | GPU-owned invariants and action properties
  v
GPU symmetry canonicalization -> TLC canonical FP + independent digest
  |
  v
ONE authoritative GPU canonical visited table -> stable state ID
  |                                   |
  | accepted fresh states             | all edges, including visited targets
  v                                   v
measure/scan/copy, root relocation     GPU labels if fully supported
double output buffers                 otherwise full edges -> CPU labels
  | asynchronous D2H                  | same canonical IDs, no CPU dedup
  v                                   v
CPU-owned successor invariants        ONE canonical-ID CSR graph
  |                                   | preserves parallel edge masks
  +------------------+----------------+
                     | checks and CSR ingestion complete
                     v
              commit BFS layer boundary
                     |
                     v
              CPU next frontier becomes current

After exploration: canonical-ID CSR -> CPU SCC/tableau by default
                                  -> explicit GPU SCC on the SAME graph
```

Canonical fingerprinting and deduplication are one service. The GPU canonical
table supplies both canonical membership and stable IDs; a second CPU FPSet
does not filter successors or initial representatives. CPU Init fingerprints
used by existing trace/optional validation output are not another visited
authority. Stable IDs are process-local and can vary between runs. The table
compares a fingerprint/digest pair, not full canonical values, so collision
risk remains probabilistic.

## Exclusive Check Placement

| Responsibility | Execution location |
| --- | --- |
| Init enumeration, completeness, initial invariants and implied-init properties | CPU TLC, before GPU loading |
| Initial canonical deduplication | GPU visited, including multiple symmetric representatives |
| Next enumeration, guards and updates | GPU checked IR |
| Compilable successor invariant ordinals | GPU, before canonical visited insertion |
| Remaining successor invariant ordinals | CPU, on fresh accepted output before layer commit |
| Compilable action-property ordinals | GPU, on every transition before visited deduplication |
| Remaining action-property ordinals | CPU, on full source/target edges, including duplicate targets |
| Symmetry canonicalization, canonical FP, membership and stable-ID allocation | GPU only |
| Deadlock detection, when enabled | GPU successor counts |
| All liveness state/action/tableau labels | GPU if fully compilable and no host action properties; otherwise CPU |
| Stuttering edges for liveness | GPU supplies an explicit full edge or implicit compact self-loop; labels follow the selected owner |
| Liveness CSR storage and layer barrier | CPU, indexed by GPU canonical IDs |
| SCC/tableau and acceptance search | CPU by default; explicit GPU selection uses the same canonical-ID CSR |

GPU/CPU invariant and action-property ordinal partitions are checked for
overlap and omissions. CPU successor checks do not rerun GPU-owned invariants.
Initial invariants are checked by TLC only; they are not rerun on initial GPU
loading. The GPU may check the same invariant on multiple generated candidates
that lead to one visited state; this is not a second CPU pass.

For CPU liveness labels, native liveness expression evaluation is disabled
entirely. No partial GPU label mask is combined with a second CPU evaluation.
The CPU builder preserves distinct parallel edges and action masks even when
targets share a canonical ID. Raw target values are decoded per edge, so two
representatives of the same symmetry orbit are not accidentally substituted
in an action-property evaluation. CPU label evaluation uses TLC's evaluator;
an `ENABLED` expression may itself enumerate the relevant action on the CPU.

All checks and pending CSR ingestion must finish before committing a layer.
A failing check terminates the run even if provisional GPU visited entries
already exist. That state cannot be resumed under another identity scheme.

Startup reports the invariant/action-property partitions, selected label
owner, `identity=GPU-canonical-visited`, and backend `CHECKED_AUTO_UNIFIED`.

## Local Placement and Failure Behavior

- An uncompiled invariant or action property moves to CPU checking without
  replacing GPU Next or canonical visited. This is generic ordinal-based
  placement; unified does not use the model-specific SnapshotIsolation
  specialization or a model-name/hotspot mapping.
- Unsupported GPU liveness labels move the complete label set to CPU.
  `-Dtlc.gpu.checked.live.labels=cpu` forces that placement for comparison.
- `-Dtlc.gpu.checked.live.scc=auto` (default) or `cpu` chooses CPU SCC;
  `gpu` explicitly selects the existing serial device SCC. The separate
  `-Dtlc.gpu.checked.live.trim=auto|cpu|gpu` setting defaults to the SCC
  placement. Selecting `live.trim=gpu` with `live.scc=cpu` uses GPU trimming
  followed by CPU SCC, without changing graph identity or label ownership.
  The existing `live.gpu.trim=false` still disables the GPU workspace.
  A missing
  GPU SCC workspace or SCC/witness capacity result can select CPU SCC using
  the existing CSR. It does not regenerate the graph or replace visited.
  Malformed native results and CUDA execution errors remain fatal.
- Unified rejects unsupported Next, canonical value representations, invalid
  symmetry groups, excessive permutation bounds, VIEW, and state/action
  constraints. CPU canonicalization and CPU Next fallback are not implemented.
- The direct CSR ABI still needs at most 64 combined action bits and 64
  state/tableau bits; tableau/promise and memory limits still apply. These
  bounds cause an explicit failure, never omitted liveness obligations.
  Disabling `live.direct` is incompatible with unified.

CPU SCC violations are reported directly as temporal-property violations;
they do not materialize a fingerprint-deduplicated TLC graph and run the
checks again. Decoded TLC counterexample reconstruction on that path is not
implemented. The existing GPU SCC path can report a stable-ID/fingerprint
lasso, also without a decoded full-state trace.

The combination of symmetry and liveness retains TLC's existing semantic
restrictions. Models, Next and checked predicates must justify the proposed
symmetry quotient; adding stable IDs does not prove that the quotient
preserves an arbitrary temporal property. Finite IR/value/heap/edge/table
bounds also remain. This consolidation reduces whole-backend fallback; it
does not establish a runtime improvement. CPU fallback labels may increase
edge payloads and host work, and canonicalization can remain expensive.

## Build and Validation

Rebuild the JAR using `tlatools/org.lamport.tlatools/customBuild.xml` with JDK
11 or newer and rebuild the selected native library with:

```sh
bash tools/build_gpu_checked_libraries.sh semantic
```

Relevant new tests are `GpuCheckedUnifiedTest`, `GpuHostCsrBuilderTest`, and
`GpuCheckedUnifiedDeviceTest`. The first two verify ordinal ownership,
unsupported Java-operator placement, label fallback, stable-ID preservation,
parallel action masks and mandatory stuttering. Device tests additionally
cover multi-init symmetry, mixed checks, terminal empty edges, CPU labels/SCC,
and host/device invariant failure. Enable device tests with
`-Dtlc.gpu.checked.test.device=true`, run them in a separate JVM with the
JUnit test classpath, and provide `-Djava.library.path=/root/tlaplus-gpu`.

The implementation host cannot communicate with the NVIDIA driver.
Compilation and CPU tests can run here; device execution, numerical results
and performance comparisons must still be verified on a working GPU host.
The existing CPU liveness regression oracles cover CoffeeCan and Dijkstra.
Use `tools/validate_gpu_semantic.sh unified OUTPUT_DIR` for an actual model
run with layer fingerprint dumps; `all` compares CPU, host, GPU and unified.
Dumping every layer adds overhead and is for correctness comparison.

Validation recorded on 2026-10-21:

- Fresh JDK 12 / Java 11-target JAR build: passed. Installed at
  `tlatools/org.lamport.tlatools/dist/tla2tools.jar`.
- Semantic CUDA library rebuild: passed; 27 JNI declarations match 27
  exported JNI entries. NVCC reported its existing unused-function and
  indeterminate-stack warnings.
- 83 Java regression tests: passed, including the CPU edge-label-to-final-SCC
  integration test. These do not establish GPU execution correctness.
- Four native-load tests in separate JVMs: passed (unified, host, GPU,
  compatibility initialization fallback). Unified loads only the semantic
  library.
- Seven Python layer-comparison tests and shell syntax checks: passed.
- Five new device integration cases: compiled, not executed because the
  NVIDIA driver is unavailable. Existing device canonicalization/SCC tests
  likewise remain to be run on a functioning device.

First unified build SHA-256 (preserved under
`dist/gpu-unified-baseline-20261021/unified-before`, not the current build):

```text
tla2tools.jar
7c9baaff1eee37167d7b1ffd0db15e1350252cd6a3bf92565200e253d4f1e5a6
libtlc_gpu_checked_semantic.so
6f3a9e7f4a5015a4318fdae009d5c8c01b26e5a7e8caccdebc4642088161344c
```

Build logs, selected test classes, and the pre-change source/artifact archive
are in `/tmp/tlaplus-unified-checked.3aT8AG`. The build manifest identifies the
working-tree build as `b0a809a-checked-unified`; that is a build label, not a
new Git commit. Existing legacy/host libraries are preserved.

The subsequent generic performance changes, frozen old-backend artifacts,
benchmark commands and current measurements are described in
[`gpu-unified-performance-20261021.md`](gpu-unified-performance-20261021.md).
