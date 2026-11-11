package tlc2.tool.gpu;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.IdentityHashMap;
import java.util.ArrayList;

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
    private final boolean gpuSemantic;
    private final boolean unified;
    private final GpuCheckedInvariantChecker viewHostInvariantChecker;

    GpuCheckedSemanticSidecar(final ITool tool, final GpuCheckedExecutionPlan plan,
            final CanonicalFingerprintSet fpSet, final ILiveCheck liveCheck,
            final GpuCheckedTlaSuccessorIR ir,
            final GpuCheckedSemanticDescriptor descriptor) {
        viewHostInvariantChecker = ir != null && ir.view() != null && descriptor != null
                && descriptor.hostInvariantOrdinals().length > 0
                ? GpuCheckedInvariantChecker.hostOnly(tool, descriptor.hostInvariantOrdinals()) : null;
        this.tool = tool;
        this.ir = ir;
        this.gpuSemantic = descriptor != null && descriptor.enabled();
        this.unified = descriptor != null && descriptor.unified();
        this.liveTool = tool.noDebug();
        this.actionProperties = plan != null
                && plan.requirements().contains(Requirement.ACTION_PROPERTIES);
        this.symmetry = !gpuSemantic && plan != null
                && plan.requirements().contains(Requirement.SYMMETRY);
        this.deadlock = plan != null
                && plan.requirements().contains(Requirement.DEADLOCK_CHECKING);
        this.liveness = plan != null
                && plan.requirements().contains(Requirement.LIVENESS);
        this.gpuLivenessActionLabels = (!unified || descriptor.gpuLivenessLabels())
                && liveness && ir != null
                && ir.hasGpuLivenessActionLabels() && liveCheck != null
                && liveCheck.supportsGpuActionLabels();
        this.compactLiveness = viewHostInvariantChecker == null && gpuLivenessActionLabels && !symmetry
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
        return viewHostInvariantChecker != null || hostActionPropertyOrdinals.length > 0 || liveness;
    }

    boolean needsStutteringEdges() {
        return liveness;
    }

    boolean needsDecodedEdgeChecks() {
        return viewHostInvariantChecker != null || hostActionPropertyOrdinals.length > 0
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
        return beginEdgeBatch(sources, 0);
    }

    EdgeBatch beginEdgeBatch(final TLCState[] sources, final int depth) {
        if (!needsDecodedEdgeChecks()) return null;
        return new EdgeBatch(sources, liveness, gpuLivenessActionLabels, unified, depth);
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
        if (viewHostInvariantChecker != null && !syntheticStuttering) {
            viewHostInvariantChecker.check(target);
        }
        if (!syntheticStuttering || unified) {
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
        if (liveness && !unified && (syntheticStuttering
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

    void checkCanonicalEdge(final EdgeBatch batch, final int sourceOrdinal,
            final long sourceId, final long targetId, final long targetFingerprint,
            final TLCState target, final boolean stuttering, final long labels) {
        checkEdge(batch, sourceOrdinal, target, stuttering, labels);
        if (!liveness) return;
        final int id = Math.toIntExact(sourceId);
        final int targetKey = Math.toIntExact(targetId);
        if (id <= 0 || targetKey <= 0 || (batch.sourceIds[sourceOrdinal] != 0
                && batch.sourceIds[sourceOrdinal] != id)) {
            throw new IllegalStateException("canonical edge source ID changed within a batch");
        }
        batch.sourceIds[sourceOrdinal] = id;
        if (stuttering) {
            if (targetKey != id) throw new IllegalStateException("stuttering changed canonical identity");
            batch.hasStuttering[sourceOrdinal] = true;
            batch.sourceFingerprints[sourceOrdinal] = targetFingerprint;
        }
        batch.sourceOrdinals.add(sourceOrdinal);
        batch.targets.add(target);
        batch.targetIds.add(targetKey);
        batch.stuttering.add(stuttering);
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
            if (unified) {
                liveCheck.addNextUnifiedGpuEdges(liveTool, batch.sources, batch.sourceIds,
                        batch.sourceFingerprints,
                        batch.sourceOrdinals.stream().mapToInt(Integer::intValue).toArray(),
                        batch.targets.toArray(new TLCState[0]),
                        batch.targetIds.stream().mapToInt(Integer::intValue).toArray(),
                        batch.stutteringArray(), batch.depth);
                return;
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
        private final int[] sourceIds;
        private final long[] sourceFingerprints;
        private final ArrayList<Integer> sourceOrdinals = new ArrayList<Integer>();
        private final ArrayList<TLCState> targets = new ArrayList<TLCState>();
        private final ArrayList<Integer> targetIds = new ArrayList<Integer>();
        private final ArrayList<Boolean> stuttering = new ArrayList<Boolean>();
        private final int depth;

        @SuppressWarnings("unchecked")
        private EdgeBatch(final TLCState[] sources, final boolean liveness,
                final boolean gpuActionLabels, final boolean unified, final int depth) {
            this.sources = sources;
            this.depth = depth;
            this.sourceIds = unified && liveness ? new int[sources.length] : null;
            this.sourceFingerprints = unified && liveness ? new long[sources.length] : null;
            this.liveSuccessors = liveness && !unified
                    ? new SetOfStates[sources.length] : null;
            this.actionLabels = liveness && !unified && gpuActionLabels
                    ? new IdentityHashMap[sources.length] : null;
            this.hasStuttering = liveness
                    ? new boolean[sources.length] : null;
            if (liveness && !unified) {
                for (int i = 0; i < sources.length; i++) {
                    liveSuccessors[i] = new SetOfStates();
                    if (gpuActionLabels) {
                        actionLabels[i] = new IdentityHashMap<TLCState, Long>();
                    }
                }
            }
        }

        private boolean[] stutteringArray() {
            final boolean[] values = new boolean[stuttering.size()];
            for (int i = 0; i < values.length; i++) values[i] = stuttering.get(i);
            return values;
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
