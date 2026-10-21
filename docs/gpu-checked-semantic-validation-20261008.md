# GPU semantic backend build validation

Date: 2026-10-08. Base: `b0a809a` plus existing and new working-tree changes.
This is a compilation and CPU-test record, not a GPU performance result.

## Artifacts

Built with JDK 12, Ant 1.10.14 and CUDA 12.4, using separate temporary Java
class directories and `noclean=true`. Only the checked native library was
rebuilt. The legacy library was never compiled or overwritten.

```text
tla2tools.jar
b96807b078e209338232c7ccd5b2d472348becf91df2036ac26fedf92208f4f5

libtlc_gpu_checked.so
19e32bb2cd43941f36e8b18960ed39dcdd1c623666d6cf4d0c021da4e65dd1b6

libtlc_gpu.so (unchanged)
91c1ec3f7f8c1696a5dcf875268542285411feda7de22fd5bd0b766c71fa7189

GpuTlaGenericFrontier.java (unchanged)
406160744d14809b068d6852a52f47391b920afafc4cd4b7b5d672023de20e0c

GPUGenericTla.cu (unchanged tracked source)
7ec892cb154bbc0f34d7b15c68e1bbaa30a1b336b452fa02fafb166381646591
```

Java compilation and checked CUDA compilation succeeded. CUDA reported the
existing unused-helper and recursive-stack sizing warnings. All 27 checked
JNI native method names have matching exports. This symbol check does not
replace calling them on a device.

## Executed Tests

Each Java test class ran in a separate JVM with assertions enabled, using
JUnitCore. The Ant `test-set` target starts a JDWP debug socket which this
sandbox disallows, so it was not used for the final test runs.

65 Java tests passed. Coverage includes permutation group validation;
opt-in selection and irreversible active/failure transitions; original
simple-model compiler checks; KVsnap specialization definition guards;
CPU symmetry and nested-value round trips; invariant projection checks;
CSR serialization, ID mapping and malformed witness rejection; fairness,
tableau/SCC CPU oracles; and CoffeeCan/Dijkstra direct-CSR integration.
The comparison script's five Python tests also passed.

Six device tests were skipped because `tlc.gpu.checked.test.device` is
unset and no NVIDIA driver is available. These contain actual native
canonicalization, bounded SetToSeq and contended visited-ID checks, plus
five SCC/witness cases. Skips are not GPU validation successes.

Final Java logs are under `/tmp/tlc-semantic-junit-isolated-20261008/`, with
one `*.final.log` per class. Compilation logs are
`/tmp/tlc-semantic-final-compile-20261008.log`,
`/tmp/tlc-semantic-final-native-20261008.log` and
`/tmp/tlc-semantic-final-dist-20261008.log`.

## Model Comparison Status

The full original MCKVsnap CPU run stopped before initial-state generation:
FPSet extends UnicastRemoteObject and could not create its local RMI socket
in the sandbox. An unsandboxed retry was not executed: the automatic
approval service failed with HTTP 404. This was a review-service failure,
not a finding that the action was unsafe.

`nvidia-smi` could not communicate with an NVIDIA driver. Neither host
checked-auto nor GPU-semantic was run on a device in this workspace. There
are consequently no new original-model final counters, three-way layer
equality results or performance numbers to report.

Run on a GPU host with normal local socket permissions:

```bash
cd /root/tlaplus-gpu
CUDA_VISIBLE_DEVICES=1 bash tools/validate_gpu_semantic.sh all \
  /tmp/tlc_kvsnap_semantic_compare_$(date +%Y%m%d_%H%M%S)
```

This runner retains the original config's invariants, symmetry and temporal
property, and fixes `fp=80`, `workers=1` and seed
`-4330492216481199137`. It compares final generated/distinct/depth and every
canonical BFS fingerprint layer, including duplicate detection. It rejects
GPU semantic fallback as evidence of GPU-only execution. Disable validation
I/O for performance measurements.

The SCC kernel currently runs a device Tarjan traversal on one thread.
Witness recovery returns stable IDs/fingerprints, not decoded TLC traces.
Visited and the optional SnapshotIsolation cache compare two 64-bit
summaries rather than full values; their collision assumption remains
probabilistic. Symmetry with liveness retains TLC's existing limitations.
These bounds must be retained when reporting correctness or speedup.
