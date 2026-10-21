# Capability-based checked execution

## Scope and isolation

This implements an explicit selection/acceptance layer, not all TLA+ syntax or
a proof that all GPU backends preserve TLC semantics. The original default is
still `legacy-fast`. Existing checked-auto commands keep their library choices.
`GpuTlaGenericFrontier`, `GPUGenericTla.cu`, and all native libraries are unchanged
by this work. CoffeeCan CSR/trim kernels and all-edge collection are unchanged.

Select the new entry point explicitly:

```text
-Dtlc.gpu.generic.execution.profile=capability-auto
-Dtlc.gpu.generic.execution.report=true
-Dtlc.gpu.generic.frontier=gpu-segmented
```

```text
CPU TLC frontend + initial checks and deduplicated disk queue
  -> detect requirements once
      -> one generated initial state + no additional checks/constraints/VIEW
           -> unchanged legacy GPU loop (its compiler can still reject Next)
      -> checks required, no liveness or action properties
           -> try isolated safety compiler and descriptor
           -> unsupported -> existing checked-auto before GPU initial insertion
      -> liveness or action properties
           -> existing checked-auto (no new graph materialization)
      -> state/action constraints or VIEW
           -> reject explicitly; use CPU TLC, never disable configured checks

checked execution:
CPU-backed frontier segments
  -> GPU Next and required checks
  -> canonical fingerprint before semantic GPU visited
  -> visited / accepted staging
  -> existing parallel compaction and asynchronous D2H
  -> commit only after complete BFS-layer outputs/statuses are confirmed
```

The requirement check uses both generated and queued initial counts. One queued
representative alone does not establish that Init generated only one state.
This change does not replace TLC's existing CPU initialization queue with a new
direct streaming functor; GPU initialization subsequently consumes that queue
in segments. Eliminating that intermediate CPU queue remains future work.

Host checked-auto may perform CPU canonicalization/final filtering; it is not
reported as GPU-before-visited canonicalization. When the semantic descriptor
is accepted, canonicalization is performed before GPU visited without copying
a canonical heap. Neither route gets unlimited visited capacity from CPU backing.

## Coverage and fallback

The initial execution-plan line reports `required=`, not `enabled=`. After IR
compilation a separate `GPU semantic coverage:` line identifies Init, Next,
GPU/host invariants, symmetry, action properties, deadlock, liveness and memory
ownership. Ordinal accounting rejects missing/duplicated action properties and
incomplete GPU semantic invariant coverage.

Host mixed checking and CPU LiveCheck are named explicitly. The report denotes
compiler-declared coverage, not measured equivalence. Unsupported expressions
or capacities still fail explicitly. No successful final summary is evidence
that every temporal operator or counterexample mechanism is GPU-complete.

Initialization fallback now encloses only backend allocation, not semantic
setup and initial visited insertion. Semantic runtime becomes active before
the first GPU initial registration. Failures afterwards stop the run; no
switching to a different visited table is allowed.

## MultiPaxos stage 3

Retain the two opt-in safety optimizations previously implemented:

```bash
export TLC_GPU_SAFETY_HOT_IR=1
export TLC_GPU_SAFETY_ACTION_TASKS=1
```

The hot executor covers bounded forward-control-flow expressions; it is not
full CUDA AOT compilation. Branch tasks retain nested enumeration order and
source ordinals. Canonical comparisons keep call-local caches; invariant memo
requires proven read-only dependencies and resets at each segment. GPU frontier
residency remains a bounded cache with complete CPU backing. No new cross-segment
offset cache, invariant omission, or full liveness graph is introduced.

Device profiling remains opt-in with `TLC_GPU_SAFETY_PROFILE=1`. CUDA-event fused
Next time includes successor generation/checks/canonicalization/visited. Thread
cycles attribute internal work but are not separate wall-clock stage times.
DMA waits and overlapping device phases must not be summed as serial elapsed time.

## Acceptance commands

The independent tool records source/artifact/spec hashes, git status, argv,
effective safety environment, exit status, counters, timings and coverage logs.
Use a fresh output directory for every run. It does not disable configured
checks; notably, it omits TLC's `-deadlock` disabling flag.

Before replacing artifacts, preserve actual files as well as hashes:

```bash
python3 tools/gpu_checked_acceptance.py snapshot \
  --output /data/tmp/tlc_baseline_before --copy-artifacts
```

For MultiPaxos, run CPU, existing host, safety baseline, and optimized safety in
fresh JVMs with fixed fp=80/seed. The default resource settings are examples,
not proven full-model capacities; use identical `--java-option=-D...` overrides
when necessary. Also test `safety-hot` and `safety-tasks` independently:

```bash
python3 tools/gpu_checked_acceptance.py run --backend cpu --output /data/tmp/mp_cpu
python3 tools/gpu_checked_acceptance.py run --backend host --output /data/tmp/mp_host
python3 tools/gpu_checked_acceptance.py run --backend safety-baseline --output /data/tmp/mp_baseline
python3 tools/gpu_checked_acceptance.py run --backend safety-optimized --output /data/tmp/mp_optimized
python3 tools/gpu_checked_acceptance.py compare \
  /data/tmp/mp_cpu /data/tmp/mp_host /data/tmp/mp_baseline /data/tmp/mp_optimized \
  --report /data/tmp/mp_verified.json
```

`--dry-run` creates command/manifest files without executing TLC. Verification
disables native frontier caching while recording layers (existing recorder
restriction), so native scheduling must also be verified separately.

A passing fingerprint comparison is `PASS_FINGERPRINTS`, never complete state
equivalence. It checks counters, depth, polynomial, contiguous layers and
duplicates, and refuses mismatched inputs/artifacts. Full symmetry-normalized
state-set exports and exact successor comparisons remain required stronger
evidence. Existing `states` dumps normalize containers, not symmetry orbits;
do not compare raw representatives as if they were canonical states.

Only after verification, repeat timing runs without dumps; native frontier is
enabled for these runs. They require a matching verification record:

```bash
python3 tools/gpu_checked_acceptance.py run --backend safety-optimized \
  --kind benchmark --verified-by /data/tmp/mp_verified.json \
  --output /data/tmp/mp_timing_1
```

Repeat at least three times with fresh directories, and separately use
`--profile` to attribute costs. No automated speedup claim is made.

## Error probes and remaining gates

`gpu_support_probes/CheckedAcceptance.tla` has five configurations: invariant
failure, a violated action edge targeting an already-visited state, explicit
deadlock, a stuttering liveness violation, and multiple initial states.
For example:

```bash
python3 tools/gpu_checked_acceptance.py run --backend cpu \
  --model gpu_support_probes/CheckedAcceptance.tla \
  --config gpu_support_probes/CheckedAcceptanceInvariant.cfg \
  --expect invariant --output /data/tmp/probe_cpu_invariant
```

Use safety-optimized for safety probes and host/capability-auto for temporal or
action probes. A matching failure category is `PASS_ERROR_CLASS_ONLY`, not a
proof that the reported states/trace are the same. Native safety currently can
report a failure ordinal/source without reconstructing a full historical trace;
full counterexample restoration remains an explicit incomplete gate.

Progress:

- Baseline capture and reproducible command scaffolding: implemented.
- Conservative capability selection and actual module reporting: implemented.
- Safety hot IR/action tasks: implemented previously; device acceptance and
  MultiPaxos speedup still pending.
- Multi-init/Extended IR: existing implementations retained; full dynamic
  semantics and capacity/error coverage not yet established.
- Liveness: existing all-edge CSR/trim/CPU checking retained; fairness/tableau/
  SCC/trace equivalence not yet established.
- Unified opt-in dispatcher: implemented; default/old kernels remain isolated.

Local checks: 14 Java plan/lifecycle tests, 7 acceptance-tool tests, and host C++
hot-plan tests passed. CPU probes detect the four expected violation categories;
multi-init completes with generated=4, distinct=2, depth=1. No NVIDIA driver is
available here, so GPU comparisons, native-frontier acceptance and performance
gates are pending. All native library hashes remain unchanged.
