package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import tlc2.tool.Action;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Requirement;
import tlc2.tool.liveness.ILiveCheck;
import tlc2.util.FP64;
import tlc2.value.IMVPerm;
import tlc2.value.IValue;
import tlc2.value.impl.ModelValue;

/**
 * Capability proof and exclusive CPU/GPU check placement, frozen before use.
 * Unified rejects a disabled descriptor; explicit compatibility GPU mode may
 * fall back before exploration starts.
 */
final class GpuCheckedSemanticDescriptor {
    static final int SNAPSHOT_NONE = -1;

    private final boolean requested;
    private final boolean enabled;
    private final String fallbackReason;
    private final int modelCount;
    private final int permutationCount;
    private final int[] permutationMap;
    private final long[] modelStringIds;
    private final int[] modelTypes;
    private final long[] stringIds;
    private final int[] stringTokens;
    private final int[] stringOffsets;
    private final char[] stringChars;
    private final int[] invariantOrdinals;
    private final int snapshotInvariantOrdinal;
    private final int opsVariable;
    private final int noValModelIndex;
    private int[] hostInvariantOrdinals = new int[0];
    private boolean unified;
    private GpuCheckedIdentity identity = GpuCheckedIdentity.FP64_DIGEST;
    private boolean gpuLivenessLabels;
    private int[] gpuActionPropertyOrdinals = new int[0];
    private int[] hostActionPropertyOrdinals = new int[0];

    private GpuCheckedSemanticDescriptor(final boolean requested,
            final boolean enabled, final String fallbackReason,
            final int modelCount, final int permutationCount,
            final int[] permutationMap, final long[] modelStringIds,
            final int[] modelTypes, final long[] stringIds,
            final int[] stringTokens, final int[] stringOffsets,
            final char[] stringChars,
            final int[] invariantOrdinals,
            final int snapshotInvariantOrdinal, final int opsVariable,
            final int noValModelIndex) {
        this.requested = requested;
        this.enabled = enabled;
        this.fallbackReason = fallbackReason;
        this.modelCount = modelCount;
        this.permutationCount = permutationCount;
        this.permutationMap = permutationMap;
        this.modelStringIds = modelStringIds;
        this.modelTypes = modelTypes;
        this.stringIds = stringIds;
        this.stringTokens = stringTokens;
        this.stringOffsets = stringOffsets;
        this.stringChars = stringChars;
        this.invariantOrdinals = invariantOrdinals;
        this.snapshotInvariantOrdinal = snapshotInvariantOrdinal;
        this.opsVariable = opsVariable;
        this.noValModelIndex = noValModelIndex;
    }

    static GpuCheckedSemanticDescriptor select(final ITool tool,
            final GpuCheckedExecutionPlan plan,
            final GpuCheckedTlaSuccessorIR ir,
            final CheckedValueEncoder.EncodedSemanticState initial,
            final ILiveCheck liveCheck) {
        final boolean requested = GpuCheckedExecutionPlan
                .isGpuSemanticBackendRequested();
        final boolean unified = GpuCheckedExecutionPlan.isUnifiedRequested();
        if (!requested) return disabled(false, "not requested");
        try {
            if (tool == null || plan == null || ir == null || initial == null) {
                return disabled(true, "checked semantic metadata is incomplete");
            }
            if (!plan.usesCheckedPath()) {
                return disabled(true, "profile is not checked-auto");
            }
            if (plan.requirements().contains(Requirement.VIEW)) {
                if (!unified || ir.view() == null) {
                    return disabled(true, "VIEW requires a compiled unified GPU identity expression");
                }
                final String viewFailure = CheckedValueEncoder.exactSemanticHeapFailure(
                        ir.view().expression.constantHeap());
                if (viewFailure != null) return disabled(true, "VIEW constants contain " + viewFailure);
            }
            if (!unified && ir.hostActionPropertyOrdinals().length != 0) {
                return disabled(true, "an action property still requires host evaluation");
            }
            final String initialFailure = CheckedValueEncoder
                    .exactSemanticHeapFailure(initial.heap);
            if (initialFailure != null) {
                return disabled(true, "initial state contains " + initialFailure);
            }
            final String constantFailure = CheckedValueEncoder
                    .exactSemanticHeapFailure(ir.constantHeap());
            if (constantFailure != null) {
                return disabled(true, "IR constants contain " + constantFailure);
            }

            final Symmetry symmetry = symmetry(tool,
                    plan.requirements().contains(Requirement.SYMMETRY));
            if (symmetry.failure != null) {
                return disabled(true, symmetry.failure);
            }

            final Invariants invariants = unified
                    ? new Invariants(ir.invariantOrdinals(), SNAPSHOT_NONE, -1, -1, null)
                    : invariants(tool, ir, initial);
            if (invariants.failure != null) {
                return disabled(true, invariants.failure);
            }

            final boolean gpuLabels = ir.hostActionPropertyOrdinals().length == 0
                    && ir.supportsCompactLiveness() && ir.hasGpuLivenessActionLabels()
                    && ir.hasGpuLivenessStateLabels()
                    && !"cpu".equalsIgnoreCase(System.getProperty(
                            "tlc.gpu.checked.live.labels", "auto"));
            if (unified && plan.requirements().contains(Requirement.LIVENESS)) {
                if (liveCheck == null || !liveCheck.supportsUnifiedGpuEdges()) {
                    return disabled(true, "liveness checker cannot consume canonical-ID edges");
                }
                if (!Boolean.parseBoolean(System.getProperty("tlc.gpu.checked.live.direct", "true"))) {
                    return disabled(true, "unified liveness requires direct canonical-ID CSR");
                }
            } else if (plan.requirements().contains(Requirement.LIVENESS)) {
                if (!Boolean.parseBoolean(System.getProperty("tlc.gpu.checked.live.direct", "true"))
                        || !Boolean.parseBoolean(System.getProperty("tlc.gpu.checked.live.gpu.trim", "true"))) {
                    return disabled(true, "GPU semantic liveness requires direct CSR and GPU trim");
                }
                if (liveCheck == null || !liveCheck.supportsGpuCsrEdges()) {
                    return disabled(true, "liveness checker cannot consume compact CSR");
                }
                if (!ir.supportsCompactLiveness()
                        || !ir.hasGpuLivenessActionLabels()
                        || !ir.hasGpuLivenessStateLabels()) {
                    return disabled(true,
                            "liveness action/state/tableau labels are not fully compiled");
                }
            }

            final long[] modelStringIds = new long[symmetry.modelCount];
            final int[] modelTypes = new int[symmetry.modelCount];
            for (int i = 0; i < symmetry.modelCount; i++) {
                final ModelValue model = ModelValue.mvs[i];
                if (model != null) {
                    modelStringIds[i] = CheckedValueEncoder
                            .registerSemanticString(model.val.toString());
                    modelTypes[i] = model.type;
                }
            }
            CheckedValueEncoder.registerSemanticString("op");
            CheckedValueEncoder.registerSemanticString("key");
            CheckedValueEncoder.registerSemanticString("value");
            CheckedValueEncoder.registerSemanticString("read");
            CheckedValueEncoder.registerSemanticString("write");
            final CheckedValueEncoder.SemanticStringTable strings =
                    CheckedValueEncoder.semanticStringTable();
            final GpuCheckedSemanticDescriptor descriptor =
                    new GpuCheckedSemanticDescriptor(true, true, null,
                            symmetry.modelCount, symmetry.count,
                            symmetry.map, modelStringIds, modelTypes,
                            strings.ids, strings.tokens, strings.offsets,
                            strings.chars, invariants.compiledOrdinals,
                            invariants.snapshotOrdinal,
                            invariants.opsVariable,
                            invariants.noValModelIndex);
            descriptor.unified = unified;
            descriptor.identity = plan.identity();
            descriptor.gpuLivenessLabels = gpuLabels;
            if (unified) {
                descriptor.hostInvariantOrdinals = hostInvariantOrdinals(
                        tool.getInvariants().length, invariants.compiledOrdinals);
                if (!Arrays.equals(hostInvariantOrdinals(tool.getImpliedActions().length,
                        ir.actionPropertyOrdinals()), ir.hostActionPropertyOrdinals())) {
                    return disabled(true, "action-property placement is incomplete or overlapping");
                }
            }
            descriptor.gpuActionPropertyOrdinals = ir.actionPropertyOrdinals();
            descriptor.hostActionPropertyOrdinals = ir.hostActionPropertyOrdinals();
            descriptor.report();
            return descriptor;
        } catch (RuntimeException failure) {
            return disabled(true, failure.getClass().getSimpleName() + ": "
                    + String.valueOf(failure.getMessage()));
        }
    }

    static int[] hostInvariantOrdinals(final int count, final int[] gpuOrdinals) {
        final boolean[] gpu = new boolean[count];
        for (int ordinal : gpuOrdinals) {
            if (ordinal < 0 || ordinal >= count || gpu[ordinal]) {
                throw new IllegalArgumentException("invalid or duplicate GPU invariant ordinal " + ordinal);
            }
            gpu[ordinal] = true;
        }
        final int[] host = new int[count - gpuOrdinals.length];
        int next = 0;
        for (int ordinal = 0; ordinal < count; ordinal++) {
            if (!gpu[ordinal]) host[next++] = ordinal;
        }
        return host;
    }

    private static Symmetry symmetry(final ITool tool,
            final boolean required) {
        final ModelValue[] models = ModelValue.mvs == null
                ? new ModelValue[0] : ModelValue.mvs;
        final int modelCount = models.length;
        final List<int[]> rows = new ArrayList<int[]>();
        final int[] identity = new int[modelCount];
        for (int i = 0; i < modelCount; i++) identity[i] = i;
        rows.add(identity);
        if (required) {
            final IMVPerm[] permutations = tool.getSymmetryPerms();
            if (permutations == null) {
                return Symmetry.failed("TLC did not expose symmetry permutations");
            }
            final Set<String> unique = new LinkedHashSet<String>();
            unique.add(Arrays.toString(identity));
            for (IMVPerm permutation : permutations) {
                if (permutation == null) return Symmetry.failed("null TLC symmetry permutation");
                final int[] row = identity.clone();
                for (int i = 0; i < modelCount; i++) {
                    if (models[i] == null) continue;
                    final IValue mapped = permutation.get(models[i]);
                    if (mapped != null) {
                        if (!(mapped instanceof ModelValue)) {
                            return Symmetry.failed(
                                    "symmetry maps a model value to a non-model value");
                        }
                        final ModelValue target = (ModelValue) mapped;
                        if (target.index < 0 || target.index >= modelCount
                                || models[target.index] != target
                                || models[i].type != target.type) {
                            return Symmetry.failed("symmetry changes a model-value type or registry");
                        }
                        row[i] = target.index;
                    }
                }
                if (unique.add(Arrays.toString(row))) rows.add(row);
            }
        }
        final String failure = GpuCheckedPermutationGroup.failure(rows, modelCount,
                Integer.getInteger("tlc.gpu.checked.semantic.max.permutations", 256));
        if (failure != null) return Symmetry.failed(failure);
        final int[] flat = new int[rows.size() * modelCount];
        for (int row = 0; row < rows.size(); row++) {
            System.arraycopy(rows.get(row), 0, flat, row * modelCount,
                    modelCount);
        }
        return new Symmetry(modelCount, rows.size(), flat, null);
    }

    private static Invariants invariants(final ITool tool,
            final GpuCheckedTlaSuccessorIR ir,
            final CheckedValueEncoder.EncodedSemanticState initial) {
        final Action[] configured = tool.getInvariants();
        final int[] compiled = ir.invariantOrdinals();
        final boolean[] covered = new boolean[configured.length];
        for (int ordinal : compiled) {
            if (ordinal < 0 || ordinal >= configured.length
                    || covered[ordinal]) {
                return Invariants.failed("invalid compiled invariant ordinal "
                        + ordinal);
            }
            covered[ordinal] = true;
        }
        int snapshot = SNAPSHOT_NONE;
        for (int ordinal = 0; ordinal < configured.length; ordinal++) {
            if (covered[ordinal]) continue;
            final String name = configured[ordinal].getName().toString();
            if (!"SnapshotIsolation".equals(name) || snapshot >= 0) {
                return Invariants.failed("invariant " + name
                        + " is neither Extended-IR compiled nor the exact "
                        + "SnapshotIsolation specialization");
            }
            snapshot = ordinal;
        }
        int ops = -1;
        int noVal = -1;
        if (snapshot >= 0) {
            final String proofFailure = GpuCheckedSemanticSpecializations.trustedKvsnapFailure(tool);
            if (proofFailure != null) return Invariants.failed(proofFailure);
            if (configured[snapshot].pred.getTreeNode() == null
                    || !"CC!SnapshotIsolation(InitialState,Range(ops))".equals(
                        configured[snapshot].pred.getTreeNode().getHumanReadableImage())) {
                return Invariants.failed("SnapshotIsolation is not the specialized KVsnap predicate");
            }
            for (int i = 0; i < initial.variableNames.length; i++) {
                if ("ops".equals(initial.variableNames[i])) {
                    ops = i;
                    break;
                }
            }
            if (ops < 0) {
                return Invariants.failed(
                        "SnapshotIsolation specialization requires state variable ops");
            }
            for (int i = 0; i < ModelValue.mvs.length; i++) {
                final ModelValue model = ModelValue.mvs[i];
                if (model != null && "NoVal".equals(model.val.toString())) {
                    noVal = i;
                    break;
                }
            }
            if (noVal < 0) {
                return Invariants.failed(
                        "SnapshotIsolation specialization requires model value NoVal");
            }
        }
        return new Invariants(compiled, snapshot, ops, noVal, null);
    }

    private static GpuCheckedSemanticDescriptor disabled(
            final boolean requested, final String reason) {
        final GpuCheckedSemanticDescriptor descriptor =
                new GpuCheckedSemanticDescriptor(requested, false, reason,
                        0, 0, new int[0], new long[0], new int[0],
                        new long[0], new int[0], new int[] { 0 }, new char[0],
                        new int[0], SNAPSHOT_NONE, -1, -1);
        descriptor.report();
        return descriptor;
    }

    static GpuCheckedSemanticDescriptor runtimeFallback(final String reason) {
        return disabled(true, reason == null ? "GPU semantic runtime unavailable"
                : reason);
    }

    private void report() {
        if (!requested && !Boolean.getBoolean(
                GpuCheckedExecutionPlan.REPORT_PROPERTY)) return;
        if (requested) {
            System.out.println("GPU semantic backend: requested="
                    + (GpuCheckedExecutionPlan.isUnifiedRequested() ? "unified" : "gpu") + ", enabled="
                    + enabled + (enabled
                            ? ", permutations=" + permutationCount
                                    + ", modelValues=" + modelCount
                                    + ", compiledInvariants="
                                    + Arrays.toString(invariantOrdinals)
                                    + ", unified=" + unified
                                    + ", hostInvariants=" + Arrays.toString(hostInvariantOrdinals)
                                    + ", gpuActionProperties=" + Arrays.toString(gpuActionPropertyOrdinals)
                                    + ", hostActionProperties=" + Arrays.toString(hostActionPropertyOrdinals)
                                    + ", liveLabels=" + (gpuLivenessLabels ? "gpu" : "cpu")
                                    + ", identity=GPU-semantic-visited, identityMode=" + identity.option
                                    + ", snapshotIsolation="
                                    + (snapshotInvariantOrdinal >= 0)
                            : (GpuCheckedExecutionPlan.isUnifiedRequested()
                                    ? ", rejected=" : ", fallback=") + fallbackReason));
        }
    }

    boolean requested() { return requested; }
    boolean enabled() { return enabled; }
    boolean unified() { return unified; }
    GpuCheckedIdentity identity() { return identity; }
    boolean gpuLivenessLabels() { return gpuLivenessLabels; }
    int[] hostInvariantOrdinals() { return hostInvariantOrdinals.clone(); }
    String fallbackReason() { return fallbackReason; }
    int modelCount() { return modelCount; }
    int permutationCount() { return permutationCount; }
    int[] permutationMap() { return permutationMap.clone(); }
    long[] modelStringIds() { return modelStringIds.clone(); }
    int[] modelTypes() { return modelTypes.clone(); }
    long[] stringIds() { return stringIds.clone(); }
    int[] stringTokens() { return stringTokens.clone(); }
    int[] stringOffsets() { return stringOffsets.clone(); }
    char[] stringChars() { return stringChars.clone(); }
    long fpPolynomial() { return FP64.getIrredPoly(); }
    int visitedPageShift() {
        return Math.max(12, Math.min(24, Integer.getInteger(
                "tlc.gpu.checked.semantic.visited.page.shift", 20)));
    }
    int[] invariantOrdinals() { return invariantOrdinals.clone(); }
    int snapshotInvariantOrdinal() { return snapshotInvariantOrdinal; }
    int opsVariable() { return opsVariable; }
    int noValModelIndex() { return noValModelIndex; }
    int snapshotCacheEntries() {
        final int requested = Integer.getInteger(
                "tlc.gpu.checked.invariant.cache.entries", 32768);
        if (requested <= 0) return 0;
        int capacity = 1;
        while (capacity < requested && capacity < (1 << 24)) capacity <<= 1;
        return capacity;
    }
    long operationFieldId() {
        return CheckedValueEncoder.registerSemanticString("op");
    }
    long keyFieldId() {
        return CheckedValueEncoder.registerSemanticString("key");
    }
    long valueFieldId() {
        return CheckedValueEncoder.registerSemanticString("value");
    }
    long readStringId() {
        return CheckedValueEncoder.registerSemanticString("read");
    }
    long writeStringId() {
        return CheckedValueEncoder.registerSemanticString("write");
    }

    private static final class Symmetry {
        private final int modelCount;
        private final int count;
        private final int[] map;
        private final String failure;

        private Symmetry(final int modelCount, final int count,
                final int[] map, final String failure) {
            this.modelCount = modelCount;
            this.count = count;
            this.map = map;
            this.failure = failure;
        }

        private static Symmetry failed(final String reason) {
            return new Symmetry(0, 0, new int[0], reason);
        }
    }

    private static final class Invariants {
        private final int[] compiledOrdinals;
        private final int snapshotOrdinal;
        private final int opsVariable;
        private final int noValModelIndex;
        private final String failure;

        private Invariants(final int[] compiledOrdinals,
                final int snapshotOrdinal, final int opsVariable,
                final int noValModelIndex, final String failure) {
            this.compiledOrdinals = compiledOrdinals;
            this.snapshotOrdinal = snapshotOrdinal;
            this.opsVariable = opsVariable;
            this.noValModelIndex = noValModelIndex;
            this.failure = failure;
        }

        private static Invariants failed(final String reason) {
            return new Invariants(new int[0], SNAPSHOT_NONE, -1, -1, reason);
        }
    }
}
