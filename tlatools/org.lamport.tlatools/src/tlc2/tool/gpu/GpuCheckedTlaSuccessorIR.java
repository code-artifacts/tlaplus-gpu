package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.Arrays;

public final class GpuCheckedTlaSuccessorIR {
    public static final int OP_ASSIGN = 1;
    public static final int OP_ENUM = 2;
    public static final int OP_FILTER = 3;
    public static final int OP_ENUM_LOCAL = 4;
    public static final int OP_ENUM_LOCAL_NESTED = 5;
    public static final int OP_RELATION_EXISTS = 6;
    public static final int OP_ENUM_NESTED = 7;

    private static final int LEGACY_MAX_SUCCESSOR_OPCODE = OP_ENUM_LOCAL;
    private static final int LEGACY_MAX_EXPRESSION_OPCODE = GpuCheckedTlaIR.OP_CARTESIAN;

    public static final int STATUS_OK = 0;
    public static final int STATUS_CAPACITY_EXCEEDED = 1;
    public static final int STATUS_BAD_PROGRAM = 2;
    public static final int STATUS_UNSUPPORTED_ENUM = 3;
    public static final int STATUS_EVAL_FAILED = 4;
    public static final int STATUS_HEAP_OVERFLOW = 5;
    public static final int STATUS_SHARE_OVERFLOW = 6;
    public static final int STATUS_ARITHMETIC_ERROR = 7;
    public static final int STATUS_RELATION_CAPACITY_EXCEEDED = 8;
    public static final int STATUS_VALUE_CAPACITY_EXCEEDED = 9;
    public static final int STATUS_INVARIANT_VIOLATED = 10;
    public static final int STATUS_ACTION_PROPERTY_VIOLATED = 11;
    public static final int STATUS_EDGE_CAPACITY_EXCEEDED = 12;

    public static final long RELATION_PACKAGE_MAGIC = 0x47505552454c3031L;
    public static final int RELATION_PACKAGE_VERSION = 1;
    public static final int RELATION_HEADER_WORDS = 8;

    private final long[] branchTable;
    private final long[] opTable;
    private final long[] exprProgram;
    private final long[] exprStarts;
    private final long[] exprLens;
    private final long[] constantHeap;
    private final String[] variableNames;
    private final int invariantExprFirst;
    private final int[] invariantOrdinals;
    private final int actionPropertyExprFirst;
    private final int[] actionPropertyOrdinals;
    private final int[] hostActionPropertyOrdinals;
    private final int livenessActionExprFirst;
    private final int[] livenessCheckerActionOffsets;
    private final long livenessWeakFairMask;
    private final int[] livenessStateLabelKinds;
    private final int[] livenessStateLabelOperands;
    private final int[] livenessCheckerStateOffsets;
    private final long[][] livenessTableauNodeMasks;
    private final boolean compactLiveness;
    private final GpuCheckedView view;
    private final int viewExpression;

    GpuCheckedTlaSuccessorIR(final long[] branchTable, final long[] opTable, final long[] exprProgram,
            final long[] exprStarts, final long[] exprLens, final long[] constantHeap,
            final String[] variableNames, final int invariantExprFirst,
            final int[] invariantOrdinals, final int actionPropertyExprFirst,
            final int[] actionPropertyOrdinals,
            final int[] hostActionPropertyOrdinals,
            final int livenessActionExprFirst,
            final int[] livenessCheckerActionOffsets,
            final long livenessWeakFairMask,
            final int[] livenessStateLabelKinds,
            final int[] livenessStateLabelOperands,
            final int[] livenessCheckerStateOffsets,
            final long[][] livenessTableauNodeMasks,
            final boolean compactLiveness, final GpuCheckedView view,
            final int viewExpression) {
        this.branchTable = branchTable;
        this.opTable = opTable;
        this.exprProgram = exprProgram;
        this.exprStarts = exprStarts;
        this.exprLens = exprLens;
        this.constantHeap = constantHeap;
        this.variableNames = variableNames;
        this.invariantExprFirst = invariantExprFirst;
        this.invariantOrdinals = invariantOrdinals;
        this.actionPropertyExprFirst = actionPropertyExprFirst;
        this.actionPropertyOrdinals = actionPropertyOrdinals;
        this.hostActionPropertyOrdinals = hostActionPropertyOrdinals;
        this.livenessActionExprFirst = livenessActionExprFirst;
        this.livenessCheckerActionOffsets = livenessCheckerActionOffsets;
        this.livenessWeakFairMask = livenessWeakFairMask;
        this.livenessStateLabelKinds = livenessStateLabelKinds;
        this.livenessStateLabelOperands = livenessStateLabelOperands;
        this.livenessCheckerStateOffsets = livenessCheckerStateOffsets;
        this.livenessTableauNodeMasks = clone2d(livenessTableauNodeMasks);
        this.compactLiveness = compactLiveness;
        this.view = view;
        this.viewExpression = viewExpression;
    }

    GpuCheckedView view() { return view; }
    int viewExpression() { return viewExpression; }

    public long[] branchTable() {
        return branchTable;
    }

    public long[] opTable() {
        return opTable;
    }

    public long[] exprProgram() {
        return exprProgram;
    }

    public long[] exprStarts() {
        return exprStarts;
    }

    public long[] exprLens() {
        return exprLens;
    }

    long[] semanticDeviceExprLens() {
        final long[] lengths = exprLens.clone();
        // The low word is the original length, including for older JNI callers.
        for (int i = 0; i < lengths.length; i++) {
            final int start = (int) exprStarts[i], length = (int) lengths[i];
            if (!GpuCheckedTlaIR.requiresCallInterpreter(exprProgram, start, length)) {
                lengths[i] |= 1L << 32; // GPU_TLA_EXPR_PLAIN
                if (GpuCheckedTlaIR.canReuseAcrossChoices(exprProgram, start, length)) {
                    lengths[i] |= 1L << 40; // GPU_TLA_EXPR_REUSE
                }
            } else {
                final int prefix = GpuCheckedTlaIR.callLocalPrefix(exprProgram, start, length);
                lengths[i] |= (long) (prefix + 1) << 33; // Zero means copy all for bare lengths.
            }
        }
        for (int i = invariantExprFirst; i < invariantExprFirst + invariantOrdinals.length; ++i) {
            final int start = (int) exprStarts[i];
            final int length = (int) exprLens[i];
            lengths[i] |= GpuCheckedTlaIR.invariantDependencyDescriptor(exprProgram, start, length);
            // Invariant program entries cannot also be enumeration domains.
            if (GpuCheckedTlaIR.incrementalFunctionInvariant(exprProgram, start, length)) {
                lengths[i] |= 1L << 41;
            }
        }
        // Mark a leading, side-effect-free domain load. Only nested cursors or
        // a single flat domain are split; all dependent inner loops keep their bindings.
        if (branchTable.length > 0 && branchTable[0] != RELATION_PACKAGE_MAGIC) {
            for (int branch = 0; branch < branchTable.length; branch += 2) {
                final int first = (int)branchTable[branch], count = (int)branchTable[branch + 1];
                if (count == 0) continue;
                final int op = (int)opTable[3 * first];
                if (!enumeration(op)) continue;
                final int expr = (int)opTable[3 * first + 2];
                final int start = (int)exprStarts[expr];
                if (exprLens[expr] != 4 || exprProgram[start + 2] != GpuCheckedTlaIR.OP_RETURN
                        || (exprProgram[start] != GpuCheckedTlaIR.OP_LOAD_CONST
                        && exprProgram[start] != GpuCheckedTlaIR.OP_LOAD_VAR)) continue;
                boolean nested = false;
                int domains = 0;
                for (int i = first; i < first + count; ++i) {
                    final int k = (int)opTable[3 * i];
                    if (enumeration(k)) domains++;
                    nested |= k == OP_ENUM_NESTED || k == OP_ENUM_LOCAL_NESTED;
                }
                if (nested || domains == 1) lengths[expr] |= 1L << 41;
            }
        }
        return lengths;
    }

    private static boolean enumeration(final int op) {
        return op == OP_ENUM || op == OP_ENUM_LOCAL || op == OP_ENUM_NESTED
                || op == OP_ENUM_LOCAL_NESTED;
    }

    public long[] constantHeap() {
        return constantHeap;
    }

    public int invariantExprFirst() {
        return invariantExprFirst;
    }

    public int[] invariantOrdinals() {
        return invariantOrdinals.clone();
    }

    public int actionPropertyExprFirst() {
        return actionPropertyExprFirst;
    }

    public int[] actionPropertyOrdinals() {
        return actionPropertyOrdinals.clone();
    }

    public int[] hostActionPropertyOrdinals() {
        return hostActionPropertyOrdinals.clone();
    }

    public int livenessActionExprFirst() {
        return livenessActionExprFirst;
    }

    public int livenessActionExprCount() {
        return livenessCheckerActionOffsets.length == 0 ? 0
                : livenessCheckerActionOffsets[livenessCheckerActionOffsets.length - 1];
    }

    public int[] livenessCheckerActionOffsets() {
        return livenessCheckerActionOffsets.clone();
    }

    /** Returns whether all TLC liveness action labels are evaluated by the GPU. */
    public boolean hasGpuLivenessActionLabels() {
        return livenessCheckerActionOffsets.length > 0;
    }

    public long livenessWeakFairMask() {
        return livenessWeakFairMask;
    }

    public int[] livenessStateLabelKinds() {
        return livenessStateLabelKinds.clone();
    }

    public int[] livenessStateLabelOperands() {
        return livenessStateLabelOperands.clone();
    }

    public int[] livenessCheckerStateOffsets() {
        return livenessCheckerStateOffsets.clone();
    }

    public long[][] livenessTableauNodeMasks() {
        return clone2d(livenessTableauNodeMasks);
    }

    public int livenessStateLabelCount() {
        return livenessStateLabelKinds.length;
    }

    public boolean hasGpuLivenessStateLabels() {
        return livenessStateLabelKinds.length > 0
                && livenessStateLabelKinds.length
                        == livenessStateLabelOperands.length;
    }

    public boolean supportsCompactLiveness() {
        return compactLiveness;
    }

    private static long[][] clone2d(final long[][] values) {
        final long[][] clone = new long[values.length][];
        for (int i = 0; i < values.length; i++) {
            clone[i] = values[i] == null ? null : values[i].clone();
        }
        return clone;
    }

    public boolean isRelationPackage() {
        return branchTable.length >= RELATION_HEADER_WORDS
                && branchTable[0] == RELATION_PACKAGE_MAGIC;
    }

    /**
     * Returns whether this program can be consumed by the historical
     * {@code libtlc_gpu.so}. Keep this check data-driven so extended lowering
     * cannot accidentally send a new opcode to the benchmark backend.
     */
    public boolean isLegacyCompatible() {
        if (isRelationPackage() || branchTable.length == 0
                || branchTable.length % 2 != 0 || opTable.length % 3 != 0
                || exprProgram.length % 2 != 0) {
            return false;
        }
        final int opCount = opTable.length / 3;
        for (int i = 0; i < branchTable.length; i += 2) {
            final long first = branchTable[i];
            final long count = branchTable[i + 1];
            if (first < 0L || count < 0L || first > opCount - count) return false;
        }
        for (int i = 0; i < opTable.length; i += 3) {
            final long opcode = opTable[i];
            if (opcode < OP_ASSIGN || opcode > LEGACY_MAX_SUCCESSOR_OPCODE) return false;
        }
        for (int i = 0; i < exprProgram.length; i += 2) {
            final long opcode = exprProgram[i];
            if (opcode < GpuCheckedTlaIR.OP_LOAD_CONST
                    || opcode > LEGACY_MAX_EXPRESSION_OPCODE) return false;
        }
        return true;
    }

    public ExpansionInput prepare(final CheckedValueEncoder.EncodedSemanticState current,
            final int maxSuccessors) {
        if (!Arrays.equals(current.variableNames, variableNames)) {
            throw new IllegalArgumentException(
                    "successor IR variable order does not match encoded state variable order");
        }
        final int constBase = current.heap.length;
        final long[] heap = new long[current.heap.length + constantHeap.length];
        CheckedValueEncoder.copySemanticHeap(current.heap, heap, 0);
        CheckedValueEncoder.copySemanticHeap(constantHeap, heap, constBase);

        final long[] roots = new long[current.roots.length];
        for (int i = 0; i < current.roots.length; i++) {
            roots[i] = current.roots[i];
        }

        final long[] rebasedExprProgram = new long[exprProgram.length];
        for (int i = 0; i < exprProgram.length; i += 2) {
            final long op = exprProgram[i];
            long operand = exprProgram[i + 1];
            if (op == GpuCheckedTlaIR.OP_LOAD_CONST) operand += constBase;
            rebasedExprProgram[i] = op;
            rebasedExprProgram[i + 1] = operand;
        }
        return new ExpansionInput(branchTable, opTable, rebasedExprProgram, exprStarts,
                exprLens, heap, roots, maxSuccessors);
    }

    public static final class ExpansionInput {
        public final long[] branchTable;
        public final long[] opTable;
        public final long[] exprProgram;
        public final long[] exprStarts;
        public final long[] exprLens;
        public final long[] heap;
        public final long[] currentRoots;
        public final int maxSuccessors;

        private ExpansionInput(final long[] branchTable, final long[] opTable,
                final long[] exprProgram, final long[] exprStarts, final long[] exprLens,
                final long[] heap, final long[] currentRoots, final int maxSuccessors) {
            this.branchTable = branchTable;
            this.opTable = opTable;
            this.exprProgram = exprProgram;
            this.exprStarts = exprStarts;
            this.exprLens = exprLens;
            this.heap = heap;
            this.currentRoots = currentRoots;
            this.maxSuccessors = maxSuccessors;
        }
    }

    static final class Builder {
        private final ArrayList<Long> relationTable = new ArrayList<Long>();
        private final ArrayList<Long> pathTable = new ArrayList<Long>();
        private final ArrayList<Long> stageTable = new ArrayList<Long>();
        private final ArrayList<Long> branchRecords = new ArrayList<Long>();
        private final ArrayList<Long> opTable = new ArrayList<Long>();
        private final ArrayList<Long> exprProgram = new ArrayList<Long>();
        private final ArrayList<Long> exprStarts = new ArrayList<Long>();
        private final ArrayList<Long> exprLens = new ArrayList<Long>();
        private final ArrayList<Long> constantHeap = new ArrayList<Long>();
        private final ArrayList<Integer> invariantOrdinals = new ArrayList<Integer>();
        private final ArrayList<Integer> actionPropertyOrdinals = new ArrayList<Integer>();
        private final ArrayList<Integer> hostActionPropertyOrdinals = new ArrayList<Integer>();
        private int livenessActionExprFirst = -1;
        private int livenessActionExprCount = 0;
        private int[] livenessCheckerActionOffsets = new int[0];
        private long livenessWeakFairMask = 0L;
        private boolean compactActionEligible = false;
        private final ArrayList<Integer> livenessStateLabelKinds =
                new ArrayList<Integer>();
        private final ArrayList<Integer> livenessStateLabelOperands =
                new ArrayList<Integer>();
        private int[] livenessCheckerStateOffsets = new int[0];
        private long[][] livenessTableauNodeMasks = new long[0][];
        private boolean compactLiveness = false;
        private boolean requiresRelationPackage = false;
        private final String[] variableNames;
        private final GpuCheckedTlaIR.LocalSlots locals;
        private int rootRelation = -1;
        private int invariantExprFirst = -1;
        private GpuCheckedView view;
        private int viewExpression = -1;
        private int actionPropertyExprFirst = -1;
        private final int maxRelationPaths = Math.max(1,
                Integer.getInteger("tlc.gpu.generic.relation.program.max.paths", 65536));
        private final int maxRelationStages = Math.min(8, Math.max(1,
                Integer.getInteger("tlc.gpu.generic.relation.max.stages", 8)));
        private final int intermediateCapacity = Math.max(1,
                Integer.getInteger("tlc.gpu.generic.relation.intermediate.max.states", 1048576));

        Builder(final String[] variableNames) {
            this(variableNames, new GpuCheckedTlaIR.LocalSlots());
        }

        Builder(final String[] variableNames, final GpuCheckedTlaIR.LocalSlots locals) {
            this.variableNames = variableNames;
            this.locals = locals;
        }

        GpuCheckedTlaIR.LocalSlots locals() {
            return locals;
        }

        int beginBranch() {
            final int start = opTable.size() / 3;
            branchRecords.add(Long.valueOf(start));
            branchRecords.add(Long.valueOf(0L));
            return branchRecords.size() / 2 - 1;
        }

        void endBranch(final int branchIndex) {
            final int record = branchIndex * 2;
            final int start = branchRecords.get(record).intValue();
            final int end = opTable.size() / 3;
            branchRecords.set(record + 1, Long.valueOf(end - start));
        }

        int branchCount() {
            return branchRecords.size() / 2;
        }

        void addOp(final int op, final int varIndex, final int exprIndex) {
            opTable.add(Long.valueOf(op));
            opTable.add(Long.valueOf(varIndex));
            opTable.add(Long.valueOf(exprIndex));
        }

        int addBasicRelation(final int firstBranch, final int branchCount) {
            if (firstBranch < 0 || branchCount < 0
                    || firstBranch + branchCount > branchCount()) {
                throw new IllegalArgumentException("invalid basic GPU relation branch range");
            }
            final int firstPath = pathTable.size() / 2;
            for (int i = 0; i < branchCount; i++) appendPath(new int[] { firstBranch + i });
            return appendRelation(firstPath, branchCount);
        }

        int addUnionRelation(final int left, final int right) {
            requireRelation(left);
            requireRelation(right);
            final int firstPath = pathTable.size() / 2;
            copyRelationPaths(left);
            copyRelationPaths(right);
            return appendRelation(firstPath, pathTable.size() / 2 - firstPath);
        }

        int addComposeRelation(final int left, final int right) {
            requireRelation(left);
            requireRelation(right);
            final int leftStart = relationTable.get(left * 2).intValue();
            final int leftCount = relationTable.get(left * 2 + 1).intValue();
            final int rightStart = relationTable.get(right * 2).intValue();
            final int rightCount = relationTable.get(right * 2 + 1).intValue();
            final long product = (long) leftCount * (long) rightCount;
            if (product > maxRelationPaths) {
                throw new UnsupportedOperationException(
                        "GPU TLA+ relation composition expands to " + product
                        + " paths; increase -Dtlc.gpu.generic.relation.program.max.paths if intentional");
            }
            final int firstPath = pathTable.size() / 2;
            for (int l = 0; l < leftCount; l++) {
                final int[] leftStages = pathStages(leftStart + l);
                for (int r = 0; r < rightCount; r++) {
                    final int[] rightStages = pathStages(rightStart + r);
                    if (leftStages.length + rightStages.length > maxRelationStages) {
                        throw new UnsupportedOperationException(
                                "GPU TLA+ relation composition requires "
                                + (leftStages.length + rightStages.length)
                                + " stages; the current device relation cursor supports at most "
                                + maxRelationStages);
                    }
                    final int[] combined = new int[leftStages.length + rightStages.length];
                    System.arraycopy(leftStages, 0, combined, 0, leftStages.length);
                    System.arraycopy(rightStages, 0, combined, leftStages.length,
                            rightStages.length);
                    appendPath(combined);
                }
            }
            return appendRelation(firstPath, pathTable.size() / 2 - firstPath);
        }

        void setRootRelation(final int relation) {
            requireRelation(relation);
            rootRelation = relation;
        }

        int addExpr(final GpuCheckedTlaIR ir) {
            final int constBase = constantHeap.size();
            final long[] rebasedConstants =
                    CheckedValueEncoder.rebasedSemanticHeap(ir.constantHeap(), constBase);
            for (long word : rebasedConstants) constantHeap.add(Long.valueOf(word));
            final int start = exprProgram.size();
            final long[] program = ir.program();
            for (int i = 0; i < program.length; i += 2) {
                exprProgram.add(Long.valueOf(program[i]));
                long operand = program[i + 1];
                if (program[i] == GpuCheckedTlaIR.OP_LOAD_CONST) operand += constBase;
                exprProgram.add(Long.valueOf(operand));
            }
            exprStarts.add(Long.valueOf(start));
            exprLens.add(Long.valueOf(program.length));
            return exprStarts.size() - 1;
        }

        void setView(final GpuCheckedView prepared) {
            view = prepared;
            if (view != null && view.mode == GpuCheckedView.EXPRESSION) {
                viewExpression = addExpr(view.expression);
            }
        }

        void addInvariant(final GpuCheckedTlaIR ir, final int ordinal) {
            final int expr = addExpr(ir);
            if (invariantExprFirst < 0) invariantExprFirst = expr;
            if (expr != invariantExprFirst + invariantOrdinals.size()) {
                throw new IllegalStateException(
                        "GPU invariant expressions must be contiguous");
            }
            invariantOrdinals.add(Integer.valueOf(ordinal));
        }

        void addActionProperty(final GpuCheckedTlaIR ir, final int ordinal) {
            final int expr = addExpr(ir);
            if (actionPropertyExprFirst < 0) actionPropertyExprFirst = expr;
            if (expr != actionPropertyExprFirst + actionPropertyOrdinals.size()) {
                throw new IllegalStateException(
                        "GPU action-property expressions must be contiguous");
            }
            actionPropertyOrdinals.add(Integer.valueOf(ordinal));
        }

        void addHostActionProperty(final int ordinal) {
            hostActionPropertyOrdinals.add(Integer.valueOf(ordinal));
        }

        void addLivenessAction(final GpuCheckedTlaIR ir) {
            final int expr = addExpr(ir);
            if (livenessActionExprFirst < 0) livenessActionExprFirst = expr;
            if (expr != livenessActionExprFirst + livenessActionExprCount) {
                throw new IllegalStateException(
                        "GPU liveness action expressions must be contiguous");
            }
            livenessActionExprCount++;
        }

        void setLivenessLayout(final int[] checkerActionOffsets,
                final long weakFairMask, final boolean compactEligible) {
            if (checkerActionOffsets == null || checkerActionOffsets.length == 0
                    || checkerActionOffsets[0] != 0
                    || checkerActionOffsets[checkerActionOffsets.length - 1]
                            != livenessActionExprCount) {
                throw new IllegalArgumentException(
                        "invalid GPU liveness action-label layout");
            }
            if (livenessActionExprCount < Long.SIZE
                    && (weakFairMask >>> livenessActionExprCount) != 0L) {
                throw new IllegalArgumentException(
                        "GPU weak-fairness mask exceeds the action-label layout");
            }
            this.livenessCheckerActionOffsets = checkerActionOffsets.clone();
            this.livenessWeakFairMask = weakFairMask;
            this.compactActionEligible = compactEligible;
        }

        void addLivenessStateExpression(final GpuCheckedTlaIR ir) {
            livenessStateLabelKinds.add(Integer.valueOf(0));
            livenessStateLabelOperands.add(Integer.valueOf(addExpr(ir)));
        }

        void addLivenessStateRelation(final int relation,
                final boolean negate) {
            requireRelation(relation);
            livenessStateLabelKinds.add(Integer.valueOf(negate ? 2 : 1));
            livenessStateLabelOperands.add(Integer.valueOf(relation));
            requiresRelationPackage = true;
        }

        void setLivenessStateLayout(final int[] checkerStateOffsets,
                final long[][] tableauNodeMasks,
                final boolean compactEligible) {
            if (checkerStateOffsets == null || checkerStateOffsets.length == 0
                    || checkerStateOffsets[0] != 0
                    || checkerStateOffsets[checkerStateOffsets.length - 1]
                            > livenessStateLabelKinds.size()) {
                throw new IllegalArgumentException(
                        "invalid GPU liveness state-label layout");
            }
            if (livenessStateLabelKinds.size() > Long.SIZE) {
                throw new IllegalArgumentException(
                        "GPU liveness state labels exceed 64 bits");
            }
            this.livenessCheckerStateOffsets = checkerStateOffsets.clone();
            this.livenessTableauNodeMasks = clone2d(tableauNodeMasks);
            this.compactLiveness = compactActionEligible && compactEligible;
        }

        void clearLivenessStateLabels() {
            livenessStateLabelKinds.clear();
            livenessStateLabelOperands.clear();
            livenessCheckerStateOffsets = new int[0];
            livenessTableauNodeMasks = new long[0][];
            compactLiveness = false;
        }

        GpuCheckedTlaSuccessorIR build() {
            if (rootRelation < 0) {
                throw new IllegalStateException(
                        "GPU TLA+ successor program has no root relation");
            }
            final long[] legacyBranches = legacyRootBranches();
            if (legacyBranches != null) {
                return new GpuCheckedTlaSuccessorIR(legacyBranches, toArray(opTable),
                        toArray(exprProgram), toArray(exprStarts), toArray(exprLens),
                        toArray(constantHeap), variableNames, invariantExprFirst,
                        toIntArray(invariantOrdinals), actionPropertyExprFirst,
                        toIntArray(actionPropertyOrdinals),
                        toIntArray(hostActionPropertyOrdinals),
                        livenessActionExprFirst,
                        livenessCheckerActionOffsets.clone(),
                        livenessWeakFairMask,
                        toIntArray(livenessStateLabelKinds),
                        toIntArray(livenessStateLabelOperands),
                        livenessCheckerStateOffsets.clone(),
                        clone2d(livenessTableauNodeMasks), compactLiveness, view, viewExpression);
            }

            final ArrayList<Long> packed = new ArrayList<Long>();
            packed.add(Long.valueOf(RELATION_PACKAGE_MAGIC));
            packed.add(Long.valueOf(RELATION_PACKAGE_VERSION));
            packed.add(Long.valueOf(rootRelation));
            packed.add(Long.valueOf(intermediateCapacity));
            packed.add(Long.valueOf(relationTable.size() / 2));
            packed.add(Long.valueOf(pathTable.size() / 2));
            packed.add(Long.valueOf(stageTable.size()));
            packed.add(Long.valueOf(branchRecords.size() / 2));
            packed.addAll(relationTable);
            packed.addAll(pathTable);
            packed.addAll(stageTable);
            packed.addAll(branchRecords);
            return new GpuCheckedTlaSuccessorIR(toArray(packed), toArray(opTable),
                    toArray(exprProgram), toArray(exprStarts), toArray(exprLens),
                    toArray(constantHeap), variableNames, invariantExprFirst,
                    toIntArray(invariantOrdinals), actionPropertyExprFirst,
                    toIntArray(actionPropertyOrdinals),
                    toIntArray(hostActionPropertyOrdinals),
                    livenessActionExprFirst,
                    livenessCheckerActionOffsets.clone(),
                    livenessWeakFairMask,
                    toIntArray(livenessStateLabelKinds),
                    toIntArray(livenessStateLabelOperands),
                    livenessCheckerStateOffsets.clone(),
                    clone2d(livenessTableauNodeMasks), compactLiveness, view, viewExpression);
        }

        private long[] legacyRootBranches() {
            if (requiresRelationPackage) return null;
            for (int i = 0; i < opTable.size(); i += 3) {
                if (opTable.get(i).intValue() == OP_RELATION_EXISTS) return null;
            }
            final int firstPath = relationTable.get(rootRelation * 2).intValue();
            final int pathCount = relationTable.get(rootRelation * 2 + 1).intValue();
            final long[] result = new long[pathCount * 2];
            for (int i = 0; i < pathCount; i++) {
                final int path = firstPath + i;
                final int stageStart = pathTable.get(path * 2).intValue();
                final int stageCount = pathTable.get(path * 2 + 1).intValue();
                if (stageCount != 1) return null;
                final int branch = stageTable.get(stageStart).intValue();
                result[2 * i] = branchRecords.get(2 * branch).longValue();
                result[2 * i + 1] = branchRecords.get(2 * branch + 1).longValue();
            }
            return result;
        }

        private int appendRelation(final int firstPath, final int pathCount) {
            if (pathCount < 0 || firstPath < 0
                    || firstPath + pathCount > pathTable.size() / 2) {
                throw new IllegalArgumentException("invalid GPU relation path range");
            }
            final int relation = relationTable.size() / 2;
            relationTable.add(Long.valueOf(firstPath));
            relationTable.add(Long.valueOf(pathCount));
            return relation;
        }

        private void appendPath(final int[] branches) {
            if (branches.length == 0 || branches.length > maxRelationStages) {
                throw new UnsupportedOperationException(
                        "GPU TLA+ relation path has " + branches.length
                        + " stages; supported range is 1.." + maxRelationStages);
            }
            if (pathTable.size() / 2 >= maxRelationPaths) {
                throw new UnsupportedOperationException(
                        "GPU TLA+ relation program exceeds " + maxRelationPaths + " paths");
            }
            final int start = stageTable.size();
            for (int branch : branches) {
                if (branch < 0 || branch >= branchCount()) {
                    throw new IllegalArgumentException(
                            "invalid GPU relation branch index " + branch);
                }
                stageTable.add(Long.valueOf(branch));
            }
            pathTable.add(Long.valueOf(start));
            pathTable.add(Long.valueOf(branches.length));
        }

        private void copyRelationPaths(final int relation) {
            final int start = relationTable.get(relation * 2).intValue();
            final int count = relationTable.get(relation * 2 + 1).intValue();
            if (pathTable.size() / 2 + count > maxRelationPaths) {
                throw new UnsupportedOperationException(
                        "GPU TLA+ relation union exceeds " + maxRelationPaths + " paths");
            }
            for (int i = 0; i < count; i++) appendPath(pathStages(start + i));
        }

        private int[] pathStages(final int path) {
            if (path < 0 || path >= pathTable.size() / 2) {
                throw new IllegalArgumentException(
                        "invalid GPU relation path index " + path);
            }
            final int start = pathTable.get(path * 2).intValue();
            final int count = pathTable.get(path * 2 + 1).intValue();
            final int[] result = new int[count];
            for (int i = 0; i < count; i++) {
                result[i] = stageTable.get(start + i).intValue();
            }
            return result;
        }

        private void requireRelation(final int relation) {
            if (relation < 0 || relation >= relationTable.size() / 2) {
                throw new IllegalArgumentException(
                        "invalid GPU relation index " + relation);
            }
        }

        private static long[] toArray(final ArrayList<Long> values) {
            final long[] result = new long[values.size()];
            for (int i = 0; i < values.size(); i++) {
                result[i] = values.get(i).longValue();
            }
            return result;
        }

        private static int[] toIntArray(final ArrayList<Integer> values) {
            final int[] result = new int[values.size()];
            for (int i = 0; i < values.size(); i++) {
                result[i] = values.get(i).intValue();
            }
            return result;
        }
    }
}
