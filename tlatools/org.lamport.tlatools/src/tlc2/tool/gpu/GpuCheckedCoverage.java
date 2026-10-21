package tlc2.tool.gpu;

import tlc2.tool.ITool;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Requirement;

/** Startup-only accounting of configured checks and selected execution modules. */
final class GpuCheckedCoverage {
    private GpuCheckedCoverage() { }

    static String describe(final ITool tool, final GpuCheckedExecutionPlan plan,
            final String backend, final boolean gpuSemantic, final int[] deviceInvariants,
            final int snapshotOrdinal, final int[] deviceActions, final int[] hostActions,
            final boolean compactLiveness) {
        final int invariants = tool.getInvariants().length;
        final int actions = tool.getImpliedActions().length;
        final int[] special = snapshotOrdinal < 0 ? new int[0] : new int[] { snapshotOrdinal };
        final int invariantDeviceCount = coveredCount(invariants, deviceInvariants, special, false);
        coveredCount(actions, deviceActions, hostActions, true);
        if (gpuSemantic && invariantDeviceCount != invariants) {
            throw new UnsupportedOperationException("GPU semantic invariant coverage is incomplete");
        }
        final boolean symmetry = plan.requirements().contains(Requirement.SYMMETRY);
        final boolean liveness = plan.requirements().contains(Requirement.LIVENESS);
        return "GPU semantic coverage: backend=" + backend
                + ", Init=CPU-TLC-queue/segmented-upload-all-initials"
                + ", Next=compiled-GPU-IR(runtime-capacity-checked)"
                + ", invariantGPU=" + invariantDeviceCount + "/" + invariants
                + ", invariantHost=" + (gpuSemantic ? 0 : invariants - invariantDeviceCount)
                + ", initialChecks=CPU-TLC"
                + ", symmetry=" + (!symmetry ? "unused" : gpuSemantic
                        ? "GPU-canonical-fingerprint-before-visited" : "CPU-canonical-final-dedup")
                + ", actionPropertyGPU=" + deviceActions.length + "/" + actions
                + ", actionPropertyHost=" + hostActions.length
                + ", actionEdges=" + (actions == 0 ? "unused" : "before-visited-including-duplicates")
                + ", deadlock=" + (plan.requirements().contains(Requirement.DEADLOCK_CHECKING)
                        ? "GPU-source-successor-count-before-dedup" : "unused")
                + ", liveness=" + (!liveness ? "unused" : compactLiveness
                        ? "all-edge-compact-CSR/CPU-LiveCheck/optional-GPU-trim"
                        : "all-edges/CPU-LiveCheck")
                + ", frontier=CPU-backed-segments"
                + ", visited=GPU-capacity-limited"
                + ", coverage=compiler-declared(not-an-equivalence-proof)";
    }

    // Ordinals must form a disjoint partition for actions: a missing edge
    // property is never acceptable merely because another backend is faster.
    static int coveredCount(final int total, final int[] first, final int[] second,
            final boolean requireComplete) {
        if (total < 0 || first == null || second == null) {
            throw new IllegalArgumentException("invalid check coverage metadata");
        }
        final boolean[] seen = new boolean[total];
        int count = 0;
        for (int[] ordinals : new int[][] { first, second }) {
            for (int ordinal : ordinals) {
                if (ordinal < 0 || ordinal >= total || seen[ordinal]) {
                    throw new IllegalArgumentException("invalid or duplicated check ordinal " + ordinal);
                }
                seen[ordinal] = true;
                count++;
            }
        }
        if (requireComplete && count != total) {
            throw new UnsupportedOperationException("configured action-property coverage is incomplete");
        }
        return count;
    }
}
