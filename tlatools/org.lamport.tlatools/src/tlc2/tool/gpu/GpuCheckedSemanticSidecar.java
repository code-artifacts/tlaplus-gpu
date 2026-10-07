package tlc2.tool.gpu;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.IdentityHashMap;

import tlc2.tool.Action;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Requirement;
import tlc2.tool.liveness.ILiveCheck;
import tlc2.util.SetOfStates;

/**
 * TLC semantic checks that are intentionally isolated from the legacy GPU
 * benchmark path. The GPU still owns successor exploration and its native
 * visited table; this sidecar reuses TLC's evaluator for checks that require
 * complete source/target edges.
 */
final class GpuCheckedSemanticSidecar {
    private static final Action[] NO_ACTIONS = new Action[0];

    interface CanonicalFingerprintSet {
        boolean put(long fingerprint) throws IOException;
        long size();
    }

    private final ITool tool;
    private final ITool liveTool;
    private final CanonicalFingerprintSet canonicalFPSet;
    private final ILiveCheck liveCheck;
    private final Action[] impliedActions;
    private final int[] hostActionPropertyOrdinals;
    private final boolean actionProperties;
    private final boolean symmetry;
    private final boolean deadlock;
    private final boolean liveness;
    private final boolean gpuLivenessActionLabels;
    private final boolean compactLiveness;
    private final int[] livenessCheckerActionOffsets;
    private final GpuCheckedTlaSuccessorIR ir;

    GpuCheckedSemanticSidecar(final ITool tool, final GpuCheckedExecutionPlan plan,
            final CanonicalFingerprintSet fpSet, final ILiveCheck liveCheck,
            final GpuCheckedTlaSuccessorIR ir) {
        this.tool = tool;
        this.ir = ir;
        this.liveTool = tool.noDebug();
        this.actionProperties = plan != null
                && plan.requirements().contains(Requirement.ACTION_PROPERTIES);
        this.symmetry = plan != null
                && plan.requirements().contains(Requirement.SYMMETRY);
        this.deadlock = plan != null
                && plan.requirements().contains(Requirement.DEADLOCK_CHECKING);
        this.liveness = plan != null
                && plan.requirements().contains(Requirement.LIVENESS);
        this.gpuLivenessActionLabels = liveness && ir != null
                && ir.hasGpuLivenessActionLabels() && liveCheck != null
                && liveCheck.supportsGpuActionLabels();
        this.compactLiveness = gpuLivenessActionLabels && !symmetry
                && ir.supportsCompactLiveness() && liveCheck != null
                && liveCheck.supportsGpuCsrEdges();
        this.livenessCheckerActionOffsets = gpuLivenessActionLabels
                ? ir.livenessCheckerActionOffsets() : new int[0];
        if (symmetry && fpSet == null) {
            throw new IllegalArgumentException(
                    "checked GPU symmetry requires TLC's canonical fingerprint set");
        }
        if (liveness && liveCheck == null) {
            throw new IllegalArgumentException(
                    "checked GPU liveness requires TLC's LiveCheck instance");
        }
        this.canonicalFPSet = fpSet;
        this.liveCheck = liveCheck;
        this.impliedActions = actionProperties
                ? tool.getImpliedActions() : NO_ACTIONS;
        this.hostActionPropertyOrdinals = ir == null
                ? new int[0] : ir.hostActionPropertyOrdinals();
        for (int ordinal : this.hostActionPropertyOrdinals) {
            if (ordinal < 0 || ordinal >= impliedActions.length) {
                throw new IllegalArgumentException(
                        "invalid host action-property ordinal " + ordinal);
            }
        }
    }

    boolean needsStateFiltering() {
        return symmetry;
    }

    boolean needsInitialObservation() {
        return symmetry;
    }

    boolean needsEdgeChecks() {
        return hostActionPropertyOrdinals.length > 0 || liveness;
    }

    boolean needsDecodedEdgeChecks() {
        return hostActionPropertyOrdinals.length > 0
                || (liveness && !compactLiveness);
    }

    boolean usesCompactLiveness() {
        return compactLiveness;
    }

    boolean acceptState(final TLCState state, final boolean initial) {
        final long fingerprint = state.fingerPrint(tool);
        if (symmetry) {
            try {
                if (canonicalFPSet.put(fingerprint)) return false;
            } catch (IOException e) {
                throw new GpuTlaCheckedFrontier.SemanticCheckException(
                        "checked GPU symmetry fingerprinting failed", e);
            }
        }
        return true;
    }

    long canonicalDistinctCount() {
        return symmetry ? canonicalFPSet.size() : -1L;
    }

    EdgeBatch beginEdgeBatch(final TLCState[] sources) {
        if (!needsDecodedEdgeChecks()) return null;
        return new EdgeBatch(sources, liveness, gpuLivenessActionLabels);
    }

    void addInitialSources(final TLCState[] sources) {
        if (!liveness) return;
        for (TLCState source : sources) {
            liveCheck.addInitState(liveTool, source,
                    source.fingerPrint(liveTool));
        }
    }

    void addCompactEdges(final TLCState[] sources,
            final long[] sourceFingerprints, final int[] edgeOffsets,
            final long[] targetFingerprints, final long[] actionLabelBits) {
        if (!compactLiveness) {
            throw new IllegalStateException(
                    "compact GPU liveness is not enabled");
        }
        try {
            liveCheck.addNextGpuEdges(liveTool, sources,
                    sourceFingerprints, edgeOffsets, targetFingerprints,
                    actionLabelBits, livenessCheckerActionOffsets);
        } catch (IOException e) {
            throw new GpuTlaCheckedFrontier.SemanticCheckException(
                    "checked GPU compact liveness edge recording failed", e);
        }
    }

    void addCsrEdges(final ByteBuffer packet, final int depth) {
        if (!compactLiveness) {
            throw new IllegalStateException("compact GPU liveness is not enabled");
        }
        try {
            liveCheck.addNextGpuCsr(packet, depth,
                    livenessCheckerActionOffsets,
                    ir.livenessCheckerStateOffsets(),
                    ir.livenessTableauNodeMasks());
        } catch (IOException e) {
            throw new GpuTlaCheckedFrontier.SemanticCheckException(
                    "checked GPU CSR liveness recording failed", e);
        }
    }

    void checkEdge(final EdgeBatch batch, final int sourceOrdinal,
            final TLCState target, final boolean syntheticStuttering,
            final long actionLabelBits) {
        if (batch == null || sourceOrdinal < 0
                || sourceOrdinal >= batch.sources.length) {
            throw new IllegalArgumentException("invalid checked GPU source ordinal");
        }
        final TLCState source = batch.sources[sourceOrdinal];
        if (!syntheticStuttering) {
            if (!tool.isGoodState(target)) {
                throw new GpuTlaCheckedFrontier.SemanticCheckException(
                        "checked GPU generated an incomplete next state",
                        new IllegalStateException(target.toString()));
            }
            for (int ordinal : hostActionPropertyOrdinals) {
                if (!tool.isValid(impliedActions[ordinal], source, target)) {
                    throw new GpuTlaCheckedFrontier.ActionPropertyViolationException(
                            source, target, ordinal);
                }
            }
        }
        if (liveness && (syntheticStuttering
                || (tool.isInModel(target) && tool.isInActions(source, target)))) {
            final boolean present = batch.liveSuccessors[sourceOrdinal].put(
                    target.fingerPrint(), target, tool);
            if (gpuLivenessActionLabels && !present) {
                batch.actionLabels[sourceOrdinal].put(target,
                        Long.valueOf(actionLabelBits));
            }
            if (syntheticStuttering) {
                batch.hasStuttering[sourceOrdinal] = true;
            }
        }
    }

    void finishEdgeBatch(final EdgeBatch batch) {
        if (batch == null || !liveness) return;
        try {
            for (int source = 0; source < batch.sources.length; source++) {
                if (!batch.hasStuttering[source]) {
                    throw new IllegalStateException(
                            "checked GPU edge stream omitted a stuttering source edge");
                }
            }
            if (gpuLivenessActionLabels) {
                liveCheck.addNextStatesWithGpuActionLabels(liveTool,
                        batch.sources, batch.liveSuccessors,
                        batch.alignedActionLabels(),
                        livenessCheckerActionOffsets);
            } else {
                liveCheck.addNextStates(liveTool, batch.sources,
                        batch.liveSuccessors);
            }
        } catch (IOException e) {
            throw new GpuTlaCheckedFrontier.SemanticCheckException(
                    "checked GPU liveness edge recording failed", e);
        }
    }

    static final class EdgeBatch {
        private final TLCState[] sources;
        private final SetOfStates[] liveSuccessors;
        private final IdentityHashMap<TLCState, Long>[] actionLabels;
        private final boolean[] hasStuttering;

        @SuppressWarnings("unchecked")
        private EdgeBatch(final TLCState[] sources, final boolean liveness,
                final boolean gpuActionLabels) {
            this.sources = sources;
            this.liveSuccessors = liveness
                    ? new SetOfStates[sources.length] : null;
            this.actionLabels = liveness && gpuActionLabels
                    ? new IdentityHashMap[sources.length] : null;
            this.hasStuttering = liveness
                    ? new boolean[sources.length] : null;
            if (liveness) {
                for (int i = 0; i < sources.length; i++) {
                    liveSuccessors[i] = new SetOfStates();
                    if (gpuActionLabels) {
                        actionLabels[i] = new IdentityHashMap<TLCState, Long>();
                    }
                }
            }
        }

        private long[][] alignedActionLabels() {
            final long[][] aligned = new long[liveSuccessors.length][];
            for (int source = 0; source < liveSuccessors.length; source++) {
                final SetOfStates successors = liveSuccessors[source];
                final long[] labels = new long[successors.size()];
                for (int successor = 0; successor < labels.length; successor++) {
                    final TLCState target = successors.next();
                    final Long bits = actionLabels[source].get(target);
                    if (bits == null) {
                        throw new IllegalStateException(
                                "GPU liveness label is missing for a successor");
                    }
                    labels[successor] = bits.longValue();
                }
                successors.resetNext();
                aligned[source] = labels;
            }
            return aligned;
        }
    }
}
