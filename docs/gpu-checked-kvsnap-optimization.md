# Checked-auto KVStore initialization and invariant optimization

Date: 2026-10-07. Source base: `b0a809a`, with working-tree changes.
Packaged revision: `b0a809a-checked-kvsnap-cache`.

## Observed failure

The original `experiment/simple/KVStore/MCKVsnap.cfg` failed before BFS with
`identifier ops is either undefined or not an operator`, at
`CC!SnapshotIsolation(InitialState, Range(ops))`. The log ended with one
generated state, zero distinct states and depth zero. It provides no BFS
timing from which to infer a GPU throughput bottleneck.

`INSTANCE` substitutions and formal argument bindings can hide a runtime
state dependency behind a syntactically constant expression. The checked
compiler's constant fallback now follows those bindings before evaluating
an expression with an empty state. Configured constants are resolved through
the TLC tool in this validation. Existing quantifier lowering retains its
previous binding decisions, preserving the other models' IR layouts.

`SnapshotIsolation` remains a host invariant; compiling the original config
no longer attempts to evaluate `ops` as a constant. `TypeOK` still compiles to
IR, but the current native backend does not execute state invariant IR.
Both invariants therefore continue to be checked on the CPU.

## Execution changes

The checked segmented path already decodes accepted states for TLC symmetry
fingerprinting and filtering. A startup-selected batch checker now evaluates
invariants on those same decoded states, removing the second heap/state decode.
Initial-state checks still use the existing TLC initialization checks.

For host-only invariants, a startup analysis can enable an LRU projection
cache when all of the following hold:

- The invariant is a state predicate in the empty lexical context.
- Its dependencies are a strict, nonempty subset of the state variables.
- Semantic graph traversal finds only pure operators, concrete constants
  and supported standard Java methods. Config operator substitutions,
  runtime metadata, unknown overrides and side effects disable caching.

For the original KVStore config this proves that `SnapshotIsolation` depends
only on `ops`. States with identical complete `ops` values reuse a prior true
result even when `pc`, `tx`, `missed`, or other variables differ. `TypeOK` is
still evaluated for every accepted state.

Hashing only chooses a cache bucket. A hit requires full value equality,
including the function domain and all nested operation sequences; this is
not a fingerprint-only cache. Remembered keys use private, normalized copies.
False results and evaluation exceptions are never cached. Opaque, oversized
or deeply nested values bypass the cache and retain normal checking.

The default limit is 8192 keys per eligible invariant. To compare against
uncached invariant evaluation, add:

```text
-Dtlc.gpu.checked.invariant.cache.entries=0
```

With `tlc.gpu.generic.execution.report=true`, startup reports the selected
invariant and dependencies. Frontier exhaustion reports hits, misses and
retained entries. A high hit rate reduces invariant evaluations, not
necessarily end-to-end time by the same fraction.

## Isolation from other experiments

The historical `GpuTlaGenericFrontier`, both native libraries, GPU successor
generation, visited staging, parallel compaction, asynchronous transfers and
BFS layer commit are unchanged. No new graph materialization is added.

CoffeeCan and Dijkstra have no symmetry state-filtering stage and continue
through the original invariant batch checks. They do not construct a
projection cache. CoffeeCan retains compact CSR, GPU trim and implicit
stuttering. MultiPaxos retains its original IR; neither of its invariants
qualifies for this cache. Its symmetry path can reuse decoded states as above.

KVStore with the original symmetry config still uses the existing decoded
liveness edge sidecar. Although its IR can describe compact labels, symmetry
continues to disable compact liveness in the semantic sidecar. This change
does not claim to implement symmetry-aware compact CSR or GPU symmetry.
The original TLC warning about using symmetry with liveness also remains.

## Verification

The final packaged JAR passed 50 tests, each suite in a separate JVM:

| Test suite | Tests passed |
| --- | ---: |
| GpuCheckedInvariantCheckerTest | 11 |
| GpuCheckedKVsnapTest | 2 |
| GpuCheckedMultiPaxosTest | 1 |
| GpuCheckedFairnessCoverageTest | 7 |
| GpuCheckedDijkstraTest | 2 |
| GpuCheckedCoffeeCanTest | 2 |
| GpuCheckedExecutionPlanTest | 4 |
| GpuCsrDijkstraIntegrationTest | 1 |
| GpuCsrCoffeeCanIntegrationTest | 1 |
| GpuOffHeapCsrGraphTest | 4 |
| GpuCsrEdgePipelineTest | 5 |
| GpuDirectLiveCheckTest | 10 |

The invariant tests cover changed dependencies, violations, evaluation
exceptions, LRU eviction, disabled caching, compiled-but-not-executed native
invariants, side effects, higher-order side effects, Java override identity,
mutable representations, hash collisions and depth limits.

A complete small CPU BFS of the original KVStore specification with one key
and two transaction IDs reaches 34 states. Direct and cached invariant checks
agree on every state. `SnapshotIsolation` is evaluated 12 times, with 22 hits:
64.7% fewer evaluations in this reference. This is not a GPU runtime speedup.

The original KVStore config compiles with runtime `SnapshotIsolation` host
fallback. CoffeeCan32 and the original Dijkstra/MultiPaxos configs produce
the same complete IR digests before and after this change:

```text
CoffeeCan32  86e8214acd276e01fad67807bf17badb2981cad6b9af7b8b15b781c895aed88d
Dijkstra MC  e9890435f1f56e9be5eb8fd76c4131805dea36703ea65b194304761321c1851c
MultiPaxos   94f82b07a0ebb8dc1c3866173f3c58e3a5f6975287a5ce7540fc9e67b53b4723
```

CoffeeCan32's CPU reference remains 560 vertices, 1023 ordinary edges and
five temporal branches. The Dijkstra two-process reference remains 660
vertices and 1320 ordinary edges. Both agree with standard LiveCheck and
leave the direct-check DiskGraphs empty.

Final artifact SHA256:

```text
c3fc892decd532ef07a761b76be4b6f1b05aa69c69af6bc38588678db0cac89c  tla2tools.jar
91c1ec3f7f8c1696a5dcf875268542285411feda7de22fd5bd0b766c71fa7189  libtlc_gpu.so
7c395c090e7a160acd9ded4c8f0f56e2d475fc4337f14284617588a474fbe586  libtlc_gpu_checked.so
```

Both native hashes match the pre-change artifacts. JAR class comparison
confirms the historical GPU execution classes and unrelated classes remain
unchanged. Logs are in `/tmp/codex-kvsnap-opt/`.

`nvidia-smi` cannot communicate with the NVIDIA driver in this environment.
Full native GPU execution, original-config completion, throughput improvements
and the absence of timing regressions require a device rerun.

## Rebuild and rerun

The supplied checked-auto KVStore command still applies without changes.
Keep its original `.cfg`, invariants, symmetry and termination property.
For an A/B comparison, change only `invariant.cache.entries` between `0`
and `8192`, keeping the model, other options and device fixed.

Ant `dist` only packages existing classes. The changed sources must be
compiled before packaging, including all nested classes:

```bash
cd /root/tlaplus-gpu
kv_build_dir=$(mktemp -d /tmp/tlc-kvsnap-build.XXXXXX)
/usr/local/jdk/jdk-12/bin/javac --release 11 -g \
  -cp tlatools/org.lamport.tlatools/dist/tla2tools.jar -sourcepath '' \
  -d "$kv_build_dir" \
  tlatools/org.lamport.tlatools/src/tlc2/value/impl/MethodValue.java \
  tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedTlaIRCompiler.java \
  tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuCheckedInvariantChecker.java \
  tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java
cp "$kv_build_dir"/tlc2/value/impl/MethodValue.class \
  tlatools/org.lamport.tlatools/class/tlc2/value/impl/
cp "$kv_build_dir"/tlc2/tool/gpu/GpuCheckedTlaIRCompiler*.class \
  "$kv_build_dir"/tlc2/tool/gpu/GpuCheckedInvariantChecker*.class \
  "$kv_build_dir"/tlc2/tool/gpu/GpuTlaCheckedFrontier*.class \
  tlatools/org.lamport.tlatools/class/tlc2/tool/gpu/
cd tlatools/org.lamport.tlatools
/usr/local/jdk/jdk-12/bin/java \
  -Dant.home=/root/tlaplus-gpu/apache-ant-1.10.14 \
  -cp /root/tlaplus-gpu/apache-ant-1.10.14/lib/ant-launcher.jar \
  org.apache.tools.ant.launch.Launcher -f customBuild.xml \
  -Dnoclean=true -DBuild-Rev=b0a809a \
  -Dgit.shortRevision=b0a809a-checked-kvsnap-cache dist
```

Neither `.so` needs recompilation for these Java-only changes.
