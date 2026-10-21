# Opt-in GPU semantic backend for checked-auto

Current behavior (2026-10-21): `checked-auto` defaults to the new `unified`
backend, documented in [gpu-checked-unified.md](gpu-checked-unified.md).
The remainder of this document describes the explicit compatibility
`semantic.backend=gpu` and `semantic.backend=host` implementations as of
2026-10-08. Its default/fallback statements apply to that historical design.

Date: 2026-10-08. Source base: `b0a809a`, plus working-tree changes.

## Selection and isolation

The default checked-auto semantic backend is `host`. Select the new backend
explicitly with both options:

```text
-Dtlc.gpu.generic.execution.profile=checked-auto
-Dtlc.gpu.checked.semantic.backend=gpu
```

`GpuCheckedAutoFrontier` retains the baseline IR and compiles a separate
semantic IR. An immutable capability descriptor checks the permutations,
value representations, invariants and compact liveness labels. Capability,
semantic-IR compilation or native initialization failure prints a reason
and selects the existing checked-auto implementation with its baseline IR.
The progress backend is `CHECKED_AUTO_GPU_SEMANTIC` only when the new backend
is active. An unsupported value or capacity error after exploration begins
terminates the run; it cannot safely restart with a partly populated visited
table. GPU liveness workspace or witness failure after activation terminates
the run as well. The existing host-semantic checked-auto SCC fallback is
unchanged.

`GpuTlaGenericFrontier`, `GPUGenericTla.cu`, the legacy dispatcher and `libtlc_gpu.so`
are unchanged by this implementation. The native backends are separate libraries:

- Default host: `GPUCheckedHostKernel` loads `libtlc_gpu_checked_host.so`.
  `GPUCheckedHostTla.cu` freezes the pre-semantic `b0a809a` CUDA implementation,
  changing only the JNI class prefix (plus a source-identification comment).
- Explicit GPU semantics: `GPUCheckedKernel` loads
  `libtlc_gpu_checked_semantic.so`, built from `GPUCheckedTla.cu`.
  The previously working semantic artifact was preserved byte-for-byte.

Neither path loads the old ambiguous `libtlc_gpu_checked.so`. CSR consumers
and cycle-filter handles pin their owning library at construction, including
asynchronous buffer release after an initialization fallback. Existing
CoffeeCan direct CSR, implicit stuttering and GPU trim remain in the frozen
host library; this isolation adds no complete-graph materialization.
The host link export map exposes only its 23 JNI methods and binds its
CUDA host stubs and C++ helpers locally. Thus an initialization fallback
which loads both libraries cannot interpose host helpers across libraries.
Before switching an initialized library, the facade invokes its existing
zero-dimension initialization cleanup, after draining CSR consumers. This
releases partial semantic allocations before host allocation; no new native
API or kernel changes are required.

## Execution

```text
TLC parses, configures constants, generates and validates initial states
    -> checked-auto capability proof and semantic IR compilation
    -> host segments carry roots and semantic heaps
    -> checked-only successor kernel:
         Extended IR / bounded SetToSeq
         all-edge action properties and liveness labels
         TLC canonical fingerprint
         paged GPU visited lookup/insert and stable ID
         compiled invariants / SnapshotIsolation specialization
         canonical-ID compact CSR, including visited targets
         accepted staging, parallel compaction, asynchronous D2H
    -> CPU stores accepted segments and compact CSR packets
    -> BFS layer commit
    -> GPU cyclic-core trim, tableau product, SCC and lasso ID recovery
    -> final result and counterexample ID/fingerprint output
```

The CPU still performs parsing, compilation, initial-state enumeration and
initial TLC checks. It also maps/stores CSR and schedules JNI/DMA. Under a
successful GPU semantic run, it does not decode each accepted successor for
symmetry, evaluate successor invariants, or recompute `Next` for liveness.
Optional validation output is deliberately excluded from that performance
claim because it performs extra transfers and writes every layer.

## Semantics and bounds

1. The symmetry descriptor includes identity plus TLC's permutations. For
   the original KVsnap model these are the six permutations of three TxIds.
   Startup validates bijectivity, identity, registry/type preservation and
   group closure. The default maximum is 256 permutations; an invalid or
   larger group visibly falls back. Recursive ordering covers booleans, 32-bit integers, strings,
   ModelValues, finite sets/intervals, tuples, functions and records. Sets
   and function domains are ordered using TLC value semantics after the
   permutation. Fingerprinting uses the configured FP64 polynomial and TLC
   value-kind bytes, including ModelValue's nested string fingerprint.
   The canonical fingerprint is stored; the frontier can retain the original
   orbit representative, as TLC does.
2. GPU visited owns separate fingerprint, digest and ID pages. Pages are allocated during
   initialization; this is a bounded paged table, not an unbounded or lazily
   growing table. `tlc.gpu.generic.hash.capacity` still limits its capacity.
   An independent 64-bit digest includes both UTF-16 bytes of string values.
   Publication reserves an ID slot, publishes both keys, then releases the
   positive ID. Contenders retry at the outer loop rather than spinning
   inside a divergent branch. IDs are assigned only by the insertion owner
   and are stable within a run, not reproducible across runs. Deduplication
   compares two summaries, not full canonical values: it remains probabilistic.
3. Compiled invariant IR runs on successors. The KVsnap `SnapshotIsolation`
   specialization enumerates transaction orderings and candidate snapshot
   parent states without constructing all execution values. Bounds are 8
   distinct transaction sequences, 32 touched keys and 64 operations per
   transaction. Bounds or malformed values cause an explicit error. Its
   optional projection cache is keyed by fingerprint plus an independent digest and inherits a
   probabilistic collision assumption; set
   `tlc.gpu.checked.invariant.cache.entries=0` for uncached validation.
4. Compact CSR endpoints use canonical stable IDs. Ordinary edges,
   already-visited endpoints and actual canonical self-action edges are retained.
   Deduplication uses source, target and action mask; parallel edges with
   different masks are not OR-merged because conjunctions of eventual-always
   predicates must be satisfied by the same edge. Synthetic stuttering stays
   implicit and also receives GPU action-property checks. Labels must fit the existing 64-bit layout.
   Symmetry together with liveness retains TLC's warning and limitations;
   matching the CPU quotient graph is not proof of unrestricted temporal
   equivalence under symmetry.
5. GPU liveness computes the reachable tableau product, accepting SCCs and
   a prefix/cycle witness. The SCC kernel is currently a correctness-oriented
   single-threaded device implementation. GPU placement alone does not
   imply SCC acceleration. Trim conservatively retains EA-valid self edges;
   tableau/fairness acceptance is decided by the product SCC. Witness output contains stable IDs and
   fingerprints, not a fully decoded TLC state trace. Tableau, product and
   witness capacity limits remain explicit.
6. The KVsnap bounded `SetToSeq` recognizes
   `CHOOSE f \in [1..Cardinality(S) -> S] : IsInjective(f)` and emits the first
   injective sequence in TLC's normalized enumeration order directly.
   It never materializes the `n^n` function set. The input is bounded to 512
   elements. Model-specific kernels require the trusted parsed KVsnap,
   ClientCentric, Util, Functions and Folds syntax and reject operator
   overrides. Matching a name alone cannot activate a specialization.
   Changing these definitions causes capability/compilation fallback.

## Rebuild

Build the host library independently; this does not rebuild semantic or legacy:

```bash
cd /root/tlaplus-gpu
bash tools/build_gpu_checked_libraries.sh host
```

Rebuild semantic only when its source has intentionally changed:

```bash
bash tools/build_gpu_checked_libraries.sh semantic
```

The `all` mode rebuilds both checked libraries. `NVCC` and `JAVA_HOME` can
override toolchain paths. Successful builds replace only their corresponding
artifact. Existing terminal commands need no change: Dijkstra without
`semantic.backend=gpu` loads host; MCKVsnap with that property loads semantic.
With `execution.report=true`, initialization reports the actual native library.

Compile Java sources before packaging. Ant `dist` alone packages existing
class files. Use a fresh class directory if a previous build has extracted
dependency `module-info.class` into `class`; an incremental javac invocation
can otherwise incorrectly treat the output as a module and lose `java.rmi`.

## Three-way verification

The runner fixes `-workers 1`, `-fp 80` and
`-seed -4330492216481199137`. It saves the command, model/config and artifact
hashes, log and canonical BFS layer fingerprints for each fresh JVM:

```bash
cd /root/tlaplus-gpu
CUDA_VISIBLE_DEVICES=1 bash tools/validate_gpu_semantic.sh all \
  /tmp/tlc_kvsnap_semantic_compare_20261008
```

The individual equivalent terminal commands are available through these
three modes. Use the same output parent and a fresh subdirectory per mode:

```bash
bash tools/validate_gpu_semantic.sh cpu /tmp/tlc_kvsnap_semantic_compare_20261008
CUDA_VISIBLE_DEVICES=1 bash tools/validate_gpu_semantic.sh host /tmp/tlc_kvsnap_semantic_compare_20261008
CUDA_VISIBLE_DEVICES=1 bash tools/validate_gpu_semantic.sh gpu /tmp/tlc_kvsnap_semantic_compare_20261008
python3 tools/compare_gpu_semantic_layers.py \
  /tmp/tlc_kvsnap_semantic_compare_20261008/cpu \
  /tmp/tlc_kvsnap_semantic_compare_20261008/host \
  /tmp/tlc_kvsnap_semantic_compare_20261008/gpu
```

`TLC_JAVA`, `TLC_CONFIG` and `TLC_MODEL` override paths. The default model is
the original `MCKVsnap.cfg`/`MCKVsnap.tla`, retaining invariants, symmetry and
termination. The output directory must be new. All runs must finish before
comparison can pass. A GPU semantic or liveness fallback is rejected as
GPU-only evidence. Compare `generated`, `distinct`, `depth`, polynomial,
every layer's fingerprint set and duplicates. Each layer also prints a
sorted SHA256 summary. In the GPU semantic run the validation fingerprints
are computed by a separate GPU kernel, not TLC host canonicalization.

These are fingerprint-set checks, with the normal fingerprint collision
assumption. They are stronger than final counts alone but do not replace
full canonical-value or per-state successor equivalence. Raw state dumps
can differ under symmetry because different orbit representatives can be
retained. Validation I/O and its extra GPU uploads must be disabled for
performance measurements.

## Validation status

Java compilation, compiler/descriptor/CSR/liveness CPU tests, the layer
comparison tests and checked CUDA compilation have passed. Tests run in
separate JVMs to avoid TLC's process-global registry caches. The six device
oracles require `-Dtlc.gpu.checked.test.device=true` and are skipped here;
skipping them is not evidence that native kernels passed. No NVIDIA driver is available in this
workspace, so native symmetry/invariant/SCC execution, original-model
completion, three-way equality and performance remain to be verified on a
GPU host. Existing legacy native artifact SHA256 remains:

```text
91c1ec3f7f8c1696a5dcf875268542285411feda7de22fd5bd0b766c71fa7189
```

This implementation must not be described as an experimentally validated
GPU semantic equivalent until the three-way device comparison passes.
The full CPU reference attempt also stopped before initialization: this
workspace sandbox disallows the local RMI socket opened by TLC's FPSet.
The unsandboxed retry was not executed because the automatic approval
service returned HTTP 404. No final CPU counters are claimed for that run.

The final build passed 65 Java tests and five Python comparison tests;
six additional Java device tests were skipped. All 27 checked native method
names have matching exports. See
[`gpu-checked-semantic-validation-20261008.md`](gpu-checked-semantic-validation-20261008.md)
for the build fingerprints and remaining validation work.
