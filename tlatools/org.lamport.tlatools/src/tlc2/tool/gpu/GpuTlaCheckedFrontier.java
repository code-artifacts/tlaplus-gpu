package tlc2.tool.gpu;

import java.io.IOException;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashMap;
import java.util.Map;

import tlc2.tool.Action;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.fp.FPSet;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Requirement;
import tlc2.tool.liveness.ILiveCheck;

public final class GpuTlaCheckedFrontier {
    public static final class InvariantViolationException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        private final TLCState state;
        private final int invariantOrdinal;

        InvariantViolationException(final TLCState state, final int invariantOrdinal) {
            super("checked GPU invariant " + invariantOrdinal + " is violated");
            this.state = state;
            this.invariantOrdinal = invariantOrdinal;
        }

        public TLCState state() { return state; }
        public int invariantOrdinal() { return invariantOrdinal; }
    }

    public static final class ActionPropertyViolationException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        private final TLCState source;
        private final TLCState target;
        private final int propertyOrdinal;

        ActionPropertyViolationException(final TLCState source, final TLCState target,
                final int propertyOrdinal) {
            super("checked GPU action property " + propertyOrdinal + " is violated");
            this.source = source;
            this.target = target;
            this.propertyOrdinal = propertyOrdinal;
        }

        public TLCState source() { return source; }
        public TLCState target() { return target; }
        public int propertyOrdinal() { return propertyOrdinal; }
    }

    public static final class DeadlockException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        private final TLCState state;

        DeadlockException(final TLCState state) {
            super("checked GPU deadlock detected");
            this.state = state;
        }

        public TLCState state() { return state; }
    }

    public static final class SemanticCheckException extends RuntimeException {
        private static final long serialVersionUID = 1L;

        SemanticCheckException(final String message, final Throwable cause) {
            super(message, cause);
        }
    }

    private static int variableCount = 0;
    private static int maxStates = Integer.getInteger("tlc.gpu.generic.max.states", 1000000);
    private static int hashCapacity = Integer.getInteger("tlc.gpu.generic.hash.capacity", 2097152);
    private static int baseHeapWords = 0;
    private static GpuCheckedTlaSuccessorIR cachedIR = null;
    private static long[] cachedExprProgram = null;
    private static long[] cachedExprLens = null;
    private static long[] cachedConstantHeap = null;
    private static boolean segmented = false;
    private static boolean gpuSegmented = false;
    private static int segmentMaxStates = 0;
    private static int segmentBatchStates = 32768;
    private static int generationMaxStates = 0;
    private static boolean sizeGenerationByCapacity;
    private static int gpuJavaBatchBytes = 67108864;
    private static int nativeHeapWords = 0;
    private static Deque<HostSegment> currentSegments = new ArrayDeque<HostSegment>();
    private static Deque<HostSegment> nextSegments = new ArrayDeque<HostSegment>();
    private static Deque<GpuHostBatch> gpuCurrentSegments = new ArrayDeque<GpuHostBatch>();
    private static Deque<GpuHostBatch> gpuNextSegments = new ArrayDeque<GpuHostBatch>();
    private static long currentFrontierSize = 0L;
    private static int frontierDepth = 0;
    private static String[] variableNames = new String[0];
    private static CheckedValueEncoder.EncodedSemanticState semanticTemplate = null;
    private static InitialBatchBuilder initialBatchBuilder = null;
    private static boolean fingerprintTraversalTrace;
    private static GpuHostBatchBuilder initialTransferBuilder = null;
    private static boolean initialFinished = false;
    private static ITool propertyTool = null;
    private static GpuCheckedSemanticSidecar semanticSidecar = null;
    private static GpuCsrEdgePipeline csrPipeline = null;
    private static GpuCheckedSemanticDescriptor semanticDescriptor = null;
    private static GpuCheckedInvariantChecker symmetryInvariantChecker = null;
    private static AcceptedBatchChecker acceptedBatchChecker = GpuTlaCheckedFrontier::checkUnfilteredBatch;

    private interface AcceptedBatchChecker {
        GpuHostBatch check(GpuHostBatch batch, int depth);
    }

    private GpuTlaCheckedFrontier() {
    }

    public static void init(final int maxStatesHint, final int varCount,
            final int heapWords, final GpuCheckedTlaSuccessorIR ir,
            final GpuCheckedExecutionPlan plan,
            final GpuCheckedSemanticDescriptor descriptor) {
        if (descriptor == null || !descriptor.enabled() || !descriptor.unified()) {
            throw new IllegalArgumentException("checked frontier requires an active unified descriptor");
        }
        variableCount = varCount;
        cachedIR = null;
        cachedExprProgram = null;
        cachedExprLens = null;
        cachedConstantHeap = null;
        final String frontierMode = System.getProperty("tlc.gpu.generic.frontier", "resident");
        segmented = "host-segmented".equalsIgnoreCase(frontierMode);
        gpuSegmented = "gpu-segmented".equalsIgnoreCase(frontierMode);
        if (!segmented && !gpuSegmented && !"resident".equalsIgnoreCase(frontierMode)) {
            throw new IllegalArgumentException("unknown generic GPU frontier mode: " + frontierMode);
        }
        currentSegments.clear();
        nextSegments.clear();
        currentFrontierSize = 0L;
        gpuCurrentSegments.clear();
        gpuNextSegments.clear();
        frontierDepth = 0;
        variableNames = new String[0];
        initialBatchBuilder = null;
        initialTransferBuilder = null;
        initialFinished = false;
        propertyTool = null;
        semanticSidecar = null;
        semanticDescriptor = descriptor;
        // The dispatcher marks the backend active after initialization succeeds.
        symmetryInvariantChecker = null;
        acceptedBatchChecker = GpuTlaCheckedFrontier::checkUnfilteredBatch;
        if (csrPipeline != null) csrPipeline.close();
        csrPipeline = null;
        maxStates = Integer.getInteger("tlc.gpu.generic.max.states", maxStatesHint > 0 ? maxStatesHint : maxStates);
        semanticTemplate = null;
        hashCapacity = Integer.getInteger("tlc.gpu.generic.hash.capacity", hashCapacity);
        final int extraHeapWords = Integer.getInteger("tlc.gpu.generic.heap.extra.words", 1048576);
        // The generic IR now carries local bindings and bounded-loop frames. The
        // former 32 KiB default can overflow on valid TwoPhase successor kernels.
        final int stackBytes = Integer.getInteger("tlc.gpu.generic.stack.bytes", 65536);
        final boolean gcEnabled = Boolean.getBoolean("tlc.gpu.generic.gc.enabled");
        final int gcThresholdPercent = Integer.getInteger("tlc.gpu.generic.gc.threshold.percent", 70);
        final int gcMaxSkippedLayers = Integer.getInteger("tlc.gpu.generic.gc.max.skip.layers", 4);
        final int batchStates = Integer.getInteger("tlc.gpu.generic.batch.states", 32768);
        segmentBatchStates = Math.max(1024, batchStates);
        // Optional pre-generation partition. Zero preserves the original descriptors.
        generationMaxStates = Integer.getInteger(
                "tlc.gpu.generic.gpu.segment.generation.max.states", 0);
        if (generationMaxStates < 0 || (generationMaxStates > 0 && !gpuSegmented)) {
            throw new IllegalArgumentException("generation source limit requires gpu-segmented mode and a nonnegative value");
        }
        segmentMaxStates = Integer.getInteger("tlc.gpu.generic.frontier.segment.max.states",
                Math.max(262144, Math.min(maxStates, 1048576)));
        final long defaultAcceptedStates = Math.min(4194304L,
                Math.max((long) segmentMaxStates, (long) segmentMaxStates * 4L));
        final int gpuAcceptedMaxStates = Integer.getInteger(
                "tlc.gpu.generic.gpu.segment.accepted.max.states", (int) defaultAcceptedStates);
        if (gpuAcceptedMaxStates < segmentMaxStates) {
            throw new IllegalArgumentException("gpu-segmented accepted staging capacity must be at least "
                    + "the input segment capacity (accepted=" + gpuAcceptedMaxStates
                    + ", segment=" + segmentMaxStates + ")");
        }
        final int nativeMaxStates = segmented ? segmentMaxStates
                : (gpuSegmented ? Math.max(segmentMaxStates, gpuAcceptedMaxStates) : maxStates);
        final int requestedHeapWords = heapWords + Math.max(0, extraHeapWords);
        nativeHeapWords = requestedHeapWords;
        final int gpuOutputHeapWords = Math.max(1024, Integer.getInteger(
                "tlc.gpu.generic.gpu.segment.output.heap.words",
                Math.max(1048576, Math.min(requestedHeapWords, 16777216))));
        final int gpuOutputMaxStates = Math.max(1, Integer.getInteger(
                "tlc.gpu.generic.gpu.segment.output.max.states",
                Math.min(segmentMaxStates, Math.max(262144, batchStates))));
        if (gpuOutputMaxStates > segmentMaxStates) {
            throw new IllegalArgumentException("gpu-segmented output capacity must not exceed "
                    + "the logical segment capacity (output=" + gpuOutputMaxStates
                    + ", segment=" + segmentMaxStates + ")");
        }
        final int gpuShareCapacity = Math.max(1024, Integer.getInteger(
                "tlc.gpu.generic.gpu.segment.share.capacity",
                Math.min(4194304, Math.max(1048576, gpuOutputMaxStates * 4))));
        gpuJavaBatchBytes = Math.max(1048576, Integer.getInteger(
                "tlc.gpu.generic.gpu.segment.java.batch.bytes", 67108864));
        final boolean captureStuttering = plan != null
                && plan.requirements().contains(Requirement.LIVENESS);
        final boolean viewHostChecks = ir.view() != null && descriptor != null
                && descriptor.hostInvariantOrdinals().length > 0;
        final boolean captureEdges = captureStuttering || (ir != null
                && ir.hostActionPropertyOrdinals().length > 0) || viewHostChecks;
        final boolean unified = descriptor != null && descriptor.unified();
        final boolean cpuLiveLabels = unified && !descriptor.gpuLivenessLabels();
        final boolean compactEdges = !viewHostChecks && !cpuLiveLabels && captureStuttering && ir != null
                && ir.hostActionPropertyOrdinals().length == 0
                && ir.supportsCompactLiveness()
                && (plan == null || !plan.requirements()
                        .contains(Requirement.SYMMETRY)
                        || (descriptor != null && descriptor.enabled()));
        final boolean checkDeadlock = plan != null
                && plan.requirements().contains(Requirement.DEADLOCK_CHECKING);
        final long defaultEdgeCapacity = Math.min(4194304L,
                Math.max((long) segmentMaxStates * 8L,
                        (long) gpuOutputMaxStates));
        final int edgeCapacity = Math.max(segmentMaxStates,
                Integer.getInteger("tlc.gpu.checked.edge.max.states",
                        (int) defaultEdgeCapacity));
        final int actionPropertyExprFirst = ir == null
                ? -1 : ir.actionPropertyExprFirst();
        final int actionPropertyExprCount = ir == null
                ? 0 : ir.actionPropertyOrdinals().length;
        final int livenessActionExprFirst = ir == null
                ? -1 : ir.livenessActionExprFirst();
        final int livenessActionExprCount = ir == null || cpuLiveLabels
                ? 0 : ir.livenessActionExprCount();
        final int nativeMode = gpuSegmented ? 2 : (segmented ? 1 : 0);
        final boolean gpuSemantic = descriptor != null && descriptor.enabled();
        final boolean presort = plan != null && plan.usesFingerprintPresort();
        final boolean traceTraversal = gpuSemantic && Boolean.getBoolean("tlc.gpu.checked.fingerprint.trace");
        fingerprintTraversalTrace = traceTraversal;
        final int sortWords = presort ? Integer.parseInt(
                System.getProperty("tlc.gpu.checked.fingerprint.presort.words", "256")) : 0;
        if (presort && (!gpuSemantic || !gpuSegmented || sortWords < 1 || sortWords > (1 << 20))) {
            throw new IllegalArgumentException("GPU fingerprint presort requires gpu-segmented semantics and 1..1048576 workspace words per lane");
        }
        GPUCheckedKernel.semanticBackendPrepare(true,
                descriptor.modelCount(),
                descriptor.permutationCount(),
                descriptor.permutationMap(),
                descriptor.modelStringIds(),
                descriptor.modelTypes(),
                descriptor.stringIds(),
                descriptor.stringTokens(),
                descriptor.stringOffsets(),
                descriptor.stringChars(),
                descriptor.fpPolynomial(),
                descriptor.visitedPageShift(),
                ir.invariantExprFirst(),
                descriptor.invariantOrdinals(),
                descriptor.snapshotInvariantOrdinal(),
                descriptor.opsVariable(),
                descriptor.noValModelIndex(),
                descriptor.snapshotCacheEntries(),
                descriptor.operationFieldId(),
                descriptor.keyFieldId(),
                descriptor.valueFieldId(),
                descriptor.readStringId(),
                descriptor.writeStringId());
        if (gpuSemantic) {
            final GpuCheckedIdentity identity = descriptor.identity();
            final boolean singleKey = identity == GpuCheckedIdentity.NORMALIZED64
                    || identity == GpuCheckedIdentity.NEW_LEGACY64;
            GPUCheckedKernel.semanticIdentityPrepare(1, identity.nativeCode, singleKey ? 2 : 1);
            if (presort || traceTraversal) GPUCheckedKernel.semanticTraversalPrepare(sortWords, traceTraversal);
        }
        GPUCheckedKernel.genericFrontierInit(nativeMaxStates, varCount, requestedHeapWords, hashCapacity,
                Math.max(4096, stackBytes), gcEnabled, gcThresholdPercent, gcMaxSkippedLayers,
                Math.max(1024, batchStates), nativeMode, gpuOutputHeapWords,
                Math.min(nativeMaxStates, gpuOutputMaxStates),
                Math.min(nativeMaxStates, segmentMaxStates), gpuShareCapacity,
                gpuJavaBatchBytes, edgeCapacity, actionPropertyExprFirst,
                actionPropertyExprCount, livenessActionExprFirst,
                livenessActionExprCount,
                ir == null || cpuLiveLabels ? 0L : ir.livenessWeakFairMask(),
                ir == null || cpuLiveLabels ? new int[0] : ir.livenessStateLabelKinds(),
                ir == null || cpuLiveLabels ? new int[0] : ir.livenessStateLabelOperands(),
                captureEdges, compactEdges,
                captureStuttering, checkDeadlock);
        if (Boolean.getBoolean(GpuCheckedExecutionPlan.REPORT_PROPERTY)) {
            System.out.println("GPU checked native library: backend=semantic, library=libtlc_gpu_checked_semantic.so");
        }
        final boolean eligible = gpuSegmented && unified && ir.view() == null && !captureStuttering
                && plan != null && !plan.requirements().contains(Requirement.SYMMETRY);
        final String layout = System.getProperty("tlc.gpu.checked.next.layout", "baseline");
        final int layoutCode;
        switch (layout) {
        case "baseline": layoutCode = 0; break;
        case "sources": layoutCode = 1; break;
        case "auto":
            // GPU invariants are evaluated inside the generation kernel.
            layoutCode = unified && descriptor.invariantOrdinals().length == 0 ? 2 : 0;
            break;
        default: throw new IllegalArgumentException("unknown checked Next layout " + layout);
        }
        sizeGenerationByCapacity = eligible && Boolean.getBoolean("tlc.gpu.checked.generation.adaptive");
        if (eligible && (layoutCode != 0 || sizeGenerationByCapacity)) {
            GPUCheckedKernel.configureGeneration(layoutCode, sizeGenerationByCapacity);
        }
        if (Boolean.getBoolean("tlc.gpu.checked.visited.resume")
                && gpuSegmented && unified && ir.view() == null
                && (descriptor.identity() == GpuCheckedIdentity.LEGACY64
                        || descriptor.identity() == GpuCheckedIdentity.NEW_LEGACY64)
                && plan != null && plan.usesCheckedPath()
                && !plan.requirements().contains(Requirement.SYMMETRY)) {
            GPUCheckedKernel.enableResumableVisitedProbe();
            System.out.println("GPU visited: resumable probe enabled");
        }
        if (gpuSemantic && (descriptor.identity() == GpuCheckedIdentity.NEW_LEGACY64
                && Boolean.getBoolean(GpuCheckedExecutionPlan.REPORT_PROPERTY)
                || Boolean.getBoolean("tlc.gpu.checked.visited.layout.report"))) {
            System.out.println("GPU visited layout v1: "
                    + Arrays.toString(GPUCheckedKernel.semanticVisitedLayout(1)));
        }
        if (presort || traceTraversal) {
            final long[] workspace = GPUCheckedKernel.semanticTraversalStats();
            System.out.println("GPU fingerprint traversal: mode=" + (presort ? "presort" : "cursor")
                    + ", slots=" + workspace[1] + ", wordsPerLane=" + workspace[2]
                    + ", workspaceBytes=" + workspace[3] + ", trace=" + traceTraversal);
        }
    }

    public static void loadInitial(final CheckedValueEncoder.EncodedSemanticState initial,
            final TLCState initialState, final GpuCheckedTlaSuccessorIR ir) {
        baseHeapWords = initial.heap.length;
        variableNames = initial.variableNames.clone();
        semanticTemplate = initial;
        if (ir.view() != null) {
            cacheProgram(ir);
            final GpuCheckedView view = ir.view();
            GPUCheckedKernel.semanticViewConfigure(GpuCheckedView.VERSION, view.mode,
                    variableCount, view.variables, view.program(ir, cachedExprProgram),
                    view.mode == GpuCheckedView.EXPRESSION ? cachedConstantHeap : new long[0]);
            System.out.println("GPU VIEW identity: mode=" + view.mode
                    + ", variables=" + Arrays.toString(view.variables)
                    + ", fingerprint+digest=VIEW, state=complete");
        }
        GPUCheckedKernel.genericFrontierLoadInitial(initial.heap, toLongRoots(initial.roots));
        // CPU validates initial properties. In unified mode only GPU visited
        // registers identities; CPU FPSet is not consulted for initial deduplication.
        if (GpuStateSetRecorder.enabled()) {
            recordValidationStates(0, initial.heap, toLongRoots(initial.roots));
        }
        if (segmented) {
            currentSegments.addLast(HostSegment.fromEncoded(initial));
            currentFrontierSize = 1L;
        } else if (gpuSegmented) {
            initialTransferBuilder = new GpuHostBatchBuilder(gpuJavaBatchBytes);
            enqueueInitialTransfer(GpuHostBatch.initial(initial));
            currentFrontierSize = 1L;
        }
    }

    public static void configureSemanticChecks(final ITool tool,
            final GpuCheckedExecutionPlan plan, final FPSet fpSet,
            final ILiveCheck liveCheck, final GpuCheckedTlaSuccessorIR ir,
            final GpuCheckedSemanticDescriptor descriptor) {
        propertyTool = tool;
        final GpuCheckedSemanticSidecar.CanonicalFingerprintSet canonicalSet =
                fpSet == null ? null
                        : new GpuCheckedSemanticSidecar.CanonicalFingerprintSet() {
                            @Override
                            public boolean put(final long fingerprint)
                                    throws IOException {
                                return fpSet.put(fingerprint);
                            }

                            @Override
                            public long size() {
                                return fpSet.size();
                            }
                        };
        semanticSidecar = new GpuCheckedSemanticSidecar(tool, plan,
                canonicalSet, liveCheck, ir, descriptor);
        final boolean gpuSemantic = gpuSegmented && descriptor != null
                && descriptor.enabled();
        if (gpuSemantic) {
            acceptedBatchChecker = GpuTlaCheckedFrontier::checkGpuSemanticBatch;
            if (descriptor.unified() && ir.view() == null && descriptor.hostInvariantOrdinals().length > 0) {
                symmetryInvariantChecker = GpuCheckedInvariantChecker.hostOnly(
                        tool, descriptor.hostInvariantOrdinals());
                symmetryInvariantChecker.report(false);
            }
        } else if (gpuSegmented && semanticSidecar.needsStateFiltering()) {
            symmetryInvariantChecker = new GpuCheckedInvariantChecker(tool,
                    ir == null ? new int[0] : ir.invariantOrdinals());
            symmetryInvariantChecker.report(false);
            acceptedBatchChecker = GpuTlaCheckedFrontier::checkSymmetricBatch;
        }
        if (gpuSegmented && semanticSidecar.usesCompactLiveness()
                && ir != null) {
            csrPipeline = new GpuCsrEdgePipeline(semanticSidecar, ir);
        }
    }

    public static void appendInitial(final CheckedValueEncoder.EncodedSemanticState initial,
            final GpuCheckedTlaSuccessorIR ir) {
        if (!gpuSegmented) {
            throw new UnsupportedOperationException(
                    "checked GPU multi-initial loading requires gpu-segmented mode");
        }
        if (initialFinished) {
            throw new IllegalStateException("checked GPU initial frontier is already finalized");
        }
        if (!Arrays.equals(variableNames, initial.variableNames)
                || initial.roots.length != variableCount) {
            throw new IllegalArgumentException(
                    "checked GPU initial state has a different variable layout");
        }
        cacheProgram(ir);
        if (initialBatchBuilder == null) {
            final int dynamicHeapWords = nativeHeapWords - fixedPrefixWords();
            if (dynamicHeapWords <= 0) {
                throw new IllegalStateException(
                        "checked GPU initial segment has no dynamic heap capacity");
            }
            initialBatchBuilder = new InitialBatchBuilder(segmentMaxStates,
                    dynamicHeapWords, fixedPrefixWords(), variableCount);
        }
        if (!initialBatchBuilder.canFit(initial)) flushInitialBatch();
        initialBatchBuilder.add(initial);
        if (initialBatchBuilder.isFull()) flushInitialBatch();
    }

    public static void finishInitial() {
        if (initialFinished) return;
        flushInitialBatch();
        flushInitialTransfer();
        if (currentFrontierSize <= 0L) {
            throw new IllegalStateException("checked GPU frontier has no accepted initial states");
        }
        if (currentFrontierSize > Integer.MAX_VALUE) {
            throw new IllegalStateException(
                    "checked GPU initial frontier exceeds Java state count range");
        }
        GPUCheckedKernel.genericFrontierFinishInitial((int) currentFrontierSize);
        initialFinished = true;
        traceFingerprintTraversal(0);
    }

    private static void traceFingerprintTraversal(final int depth) {
        if (!fingerprintTraversalTrace) return;
        final long[] stats = GPUCheckedKernel.semanticTraversalStats();
        System.out.println("GPU fingerprint traversal hits: depth=" + depth
                + ", cursor=" + stats[4] + ", presort=" + stats[5]);
    }

    private static void flushInitialBatch() {
        if (initialBatchBuilder == null || initialBatchBuilder.isEmpty()) return;
        final GpuHostBatch accepted = initialBatchBuilder.flush();
        if (accepted == null) return;
        enqueueInitialTransfer(accepted);
        currentFrontierSize += accepted.stateCount();
        if (GpuStateSetRecorder.enabled()) recordGpuBatch(0, accepted);
    }

    private static void enqueueInitialTransfer(final GpuHostBatch batch) {
        if (initialTransferBuilder == null) {
            initialTransferBuilder = new GpuHostBatchBuilder(gpuJavaBatchBytes);
        }
        for (int descriptor = 0; descriptor < batch.segmentDescriptors.length;
                descriptor += 4) {
            final int heapOffset = batch.segmentDescriptors[descriptor];
            final int heapLength = batch.segmentDescriptors[descriptor + 1];
            final int rootsOffset = batch.segmentDescriptors[descriptor + 2];
            final int rootsLength = batch.segmentDescriptors[descriptor + 3];
            if (!initialTransferBuilder.canFit(heapLength, rootsLength)) {
                flushInitialTransfer();
            }
            initialTransferBuilder.append(batch, heapOffset, heapLength,
                    rootsOffset, rootsLength);
        }
    }

    private static void flushInitialTransfer() {
        if (initialTransferBuilder == null || initialTransferBuilder.isEmpty()) return;
        gpuCurrentSegments.addLast(initialTransferBuilder.flush());
    }

    public static int step(final GpuCheckedTlaSuccessorIR ir) {
        GpuCheckedSemanticRuntime.requireNotFailed();
        if (segmented) {
            return stepSegmented(ir);
        }
        cacheProgram(ir);
        if (gpuSegmented) {
            return stepGpuSegmented(ir);
        }
        final int frontier = GPUCheckedKernel.genericFrontierStep(ir.branchTable(), ir.opTable(), cachedExprProgram,
                ir.exprStarts(), cachedExprLens, cachedConstantHeap);
        if (GpuStateSetRecorder.enabled() && frontier > 0) {
            recordResidentSnapshot();
        }
        return frontier;
    }

    public static int drain(final GpuCheckedTlaSuccessorIR ir) {
        GpuCheckedSemanticRuntime.requireNotFailed();
        if (segmented) {
            final int maxDepth = Integer.getInteger("tlc.gpu.generic.max.depth", 1000000);
            int frontier = currentFrontierSize > Integer.MAX_VALUE ? Integer.MAX_VALUE
                    : (int) currentFrontierSize;
            int depth = 0;
            while (frontier > 0 && depth < maxDepth) {
                frontier = stepSegmented(ir);
                depth++;
            }
            return frontier;
        }
        if (gpuSegmented) {
            final int maxDepth = Integer.getInteger("tlc.gpu.generic.max.depth", 1000000);
            int frontier = currentFrontierSize > Integer.MAX_VALUE ? Integer.MAX_VALUE
                    : (int) currentFrontierSize;
            int depth = 0;
            while (frontier > 0 && depth < maxDepth) {
                frontier = stepGpuSegmented(ir);
                depth++;
            }
            return frontier;
        }
        cacheProgram(ir);
        if (GpuStateSetRecorder.enabled()) {
            int frontier = currentFrontierSize > Integer.MAX_VALUE ? Integer.MAX_VALUE
                    : (int) currentFrontierSize;
            int depth = 0;
            final int maxDepth = Integer.getInteger("tlc.gpu.generic.max.depth", 1000000);
            while (frontier > 0 && depth < maxDepth) {
                frontier = step(ir);
                depth++;
            }
            return frontier;
        }
        final int maxDepth = Integer.getInteger("tlc.gpu.generic.max.depth", 1000000);
        return GPUCheckedKernel.genericFrontierDrain(ir.branchTable(), ir.opTable(), cachedExprProgram,
                ir.exprStarts(), cachedExprLens, cachedConstantHeap, maxDepth);
    }

    private static void recordResidentSnapshot() {
        final long[] packet = GPUCheckedKernel.genericFrontierSnapshot();
        final HostSegment snapshot = HostSegment.fromPacket(packet, GpuCheckedTlaSuccessorIR.STATUS_OK);
        if (snapshot == null || snapshot.stateCount() == 0) {
            throw new IllegalStateException("generic GPU resident validation snapshot is empty");
        }
        final long[] stats = GPUCheckedKernel.genericFrontierStats();
        final long expected = stats.length >= 3 ? stats[2] : -1L;
        if (expected != snapshot.stateCount()) {
            throw new IllegalStateException("generic GPU resident validation snapshot contains "
                    + snapshot.stateCount() + " states, expected " + expected);
        }
        final long depth = stats.length >= 4 ? stats[3] : -1L;
        if (depth < 0 || depth > Integer.MAX_VALUE) {
            throw new IllegalStateException("invalid generic GPU resident validation depth: " + depth);
        }
        recordValidationStates((int) depth, snapshot.heap, snapshot.roots);
    }

    private static int stepSegmented(final GpuCheckedTlaSuccessorIR ir) {
        if (currentSegments.isEmpty()) {
            currentFrontierSize = 0L;
            GPUCheckedKernel.genericFrontierCommitLayer(0);
            return 0;
        }
        cacheProgram(ir);
        nextSegments.clear();
        final int nextDepth = frontierDepth + 1;
        long nextSize = 0L;
        while (!currentSegments.isEmpty()) {
            final HostSegment input = currentSegments.removeFirst();
            final int vars = variableCount;
            final int inputStates = input.stateCount();
            for (int first = 0; first < inputStates; first += segmentBatchStates) {
                final int count = Math.min(segmentBatchStates, inputStates - first);
                final long[] inputRoots = Arrays.copyOfRange(input.roots, first * vars, (first + count) * vars);
                final HostSegment inputBatch = new HostSegment(input.heap, inputRoots);
                final int prefix = fixedPrefixWords();
                final long[] gpuHeap = CheckedValueEncoder.rebasedSemanticHeap(inputBatch.heap, prefix);
                final long[] gpuRoots = rebaseRoots(inputBatch.roots, prefix);
                GPUCheckedKernel.genericFrontierLoadSegment(gpuHeap, gpuRoots, prefix);
                final long[] packet = GPUCheckedKernel.genericFrontierRunSegment(ir.branchTable(), ir.opTable(),
                        cachedExprProgram, ir.exprStarts(), cachedExprLens, cachedConstantHeap);
                final HostSegment output = HostSegment.fromPacket(packet, GpuCheckedTlaSuccessorIR.STATUS_OK);
                if (output != null && output.stateCount() > 0) {
                    recordValidationStates(nextDepth, output.heap, output.roots);
                    final int states = output.stateCount();
                    for (int outputFirst = 0; outputFirst < states; outputFirst += segmentMaxStates) {
                        final int outputCount = Math.min(segmentMaxStates, states - outputFirst);
                        final long[] roots = Arrays.copyOfRange(output.roots,
                                outputFirst * vars, (outputFirst + outputCount) * vars);
                        // The heap is immutable for this output packet; root-only splits avoid
                        // copying the complete semantic value graph in CPU RAM.
                        nextSegments.addLast(new HostSegment(output.heap, roots));
                    }
                    nextSize += states;
                }
            }
        }
        currentSegments = nextSegments;
        nextSegments = new ArrayDeque<HostSegment>();
        currentFrontierSize = nextSize;
        if (nextSize > Integer.MAX_VALUE) {
            throw new IllegalStateException("CPU frontier size exceeds the current Java progress counter range");
        }
        frontierDepth = nextDepth;
        GPUCheckedKernel.genericFrontierCommitLayer((int) nextSize);
        return (int) nextSize;
    }

    private static int stepGpuSegmented(final GpuCheckedTlaSuccessorIR ir) {
        if (gpuCurrentSegments.isEmpty()) {
            return 0;
        }
        cacheProgram(ir);
        final boolean timings = Boolean.getBoolean("tlc.gpu.checked.performance.report");
        final long layerStarted = timings ? System.nanoTime() : 0L;
        long nativeNanos = 0L, checkNanos = 0L;
        int inputSegments = 0;
        gpuNextSegments.clear();
        final int nextDepth = frontierDepth + 1;
        long nextSize = 0L;
        if (csrPipeline != null) csrPipeline.beginDepth(frontierDepth);
        while (!gpuCurrentSegments.isEmpty()) {
            final GpuHostBatch queuedInput = gpuCurrentSegments.removeFirst();
            int limit = generationMaxStates;
            if (sizeGenerationByCapacity) {
                // Slices share their descriptor's complete immutable input heap.
                int largestHeap = 0;
                for (int d = 1; d < queuedInput.segmentDescriptors.length; d += 4) {
                    largestHeap = Math.max(largestHeap, queuedInput.segmentDescriptors[d]);
                }
                final int capacityLimit = GPUCheckedKernel.generationSourceLimit(fixedPrefixWords(), largestHeap);
                limit = limit == 0 ? capacityLimit : Math.min(limit, capacityLimit);
            }
            final GpuHostBatch input = limit == 0 ? queuedInput
                    : new GpuHostBatch(queuedInput.dynamicHeap, queuedInput.absoluteRoots,
                            splitSourceDescriptors(queuedInput.segmentDescriptors,
                                    variableCount, limit));
            final long nativeStarted = timings ? System.nanoTime() : 0L;
            final Object[] output = GPUCheckedKernel.genericFrontierRunGpuSegment(input.dynamicHeap,
                    input.absoluteRoots, input.segmentDescriptors, fixedPrefixWords(),
                    ir.branchTable(), ir.opTable(), cachedExprProgram, ir.exprStarts(),
                    cachedExprLens, cachedConstantHeap, csrPipeline);
            if (timings) nativeNanos += System.nanoTime() - nativeStarted;
            inputSegments++;
            if (output == null || output.length == 0
                    || !(output[0] instanceof int[])) {
                throw new IllegalStateException("generic GPU device-segmented output has invalid shape");
            }
            final int[] resultHeader = (int[]) output[0];
            if (resultHeader.length != 2 || resultHeader[0] < 0
                    || resultHeader[1] < 0
                    || output.length != 1 + resultHeader[0] * 4
                            + resultHeader[1] * 3) {
                throw new IllegalStateException(
                        "generic GPU device-segmented result header is invalid");
            }
            final GpuEdgeBatch[] edgeBatches = new GpuEdgeBatch[resultHeader[0]];
            int item = 1;
            for (int edgeBatch = 0; edgeBatch < edgeBatches.length;
                    edgeBatch++, item += 4) {
                if (!(output[item] instanceof long[])
                        || !(output[item + 1] instanceof int[])
                        || !(output[item + 2] instanceof long[])
                        || !(output[item + 3] instanceof int[])) {
                    throw new IllegalStateException(
                            "generic GPU edge output has invalid types");
                }
                edgeBatches[edgeBatch] = new GpuEdgeBatch(
                        (long[]) output[item], (int[]) output[item + 1],
                        (long[]) output[item + 2],
                        (int[]) output[item + 3]);
            }
            if (csrPipeline == null) {
                processEdgeBatches(input, edgeBatches, frontierDepth);
            } else if (edgeBatches.length != 0) {
                throw new IllegalStateException(
                        "checked GPU CSR mode returned legacy edge arrays");
            }
            for (int acceptedBatch = 0; acceptedBatch < resultHeader[1];
                    acceptedBatch++, item += 3) {
                if (!(output[item] instanceof long[]) || !(output[item + 1] instanceof int[])
                        || !(output[item + 2] instanceof int[])) {
                    throw new IllegalStateException("generic GPU device-segmented output has invalid types");
                }
                GpuHostBatch segment = new GpuHostBatch((long[]) output[item],
                        (int[]) output[item + 1], (int[]) output[item + 2]);
                final long checkStarted = timings ? System.nanoTime() : 0L;
                segment = acceptedBatchChecker.check(segment, nextDepth);
                if (timings) checkNanos += System.nanoTime() - checkStarted;
                if (segment == null) continue;
                if (GpuStateSetRecorder.enabled()) {
                    recordGpuBatch(nextDepth, segment);
                }
                final int states = segment.stateCount();
                gpuNextSegments.addLast(segment);
                nextSize += states;
            }
        }
        final long drainStarted = timings ? System.nanoTime() : 0L;
        if (csrPipeline != null) csrPipeline.awaitDrained();
        final long drainNanos = timings ? System.nanoTime() - drainStarted : 0L;
        if (nextSize > Integer.MAX_VALUE) {
            throw new IllegalStateException("CPU frontier size exceeds the current Java progress counter range");
        }
        final Deque<GpuHostBatch> empty = new ArrayDeque<GpuHostBatch>();
        GPUCheckedKernel.genericFrontierCommitLayer((int) nextSize);
        // All checks and CSR ingestion completed. Publish Java ownership only
        // after JNI returns successfully; any exception is terminal, not rollback.
        gpuCurrentSegments = gpuNextSegments;
        gpuNextSegments = empty;
        currentFrontierSize = nextSize;
        frontierDepth = nextDepth;
        if (timings) {
            System.out.println("GPU checked layer timing: depth=" + nextDepth
                    + ", segments=" + inputSegments + ", nativeWallMs=" + nativeNanos / 1.0e6
                    + ", acceptedCheckWallMs=" + checkNanos / 1.0e6
                    + ", csrWaitWallMs=" + drainNanos / 1.0e6
                    + ", layerWallMs=" + (System.nanoTime() - layerStarted) / 1.0e6);
        }
        traceFingerprintTraversal(nextDepth);
        if (nextSize == 0L && symmetryInvariantChecker != null) symmetryInvariantChecker.report(true);
        return (int) nextSize;
    }

    static void abortLayer(final Throwable primary) {
        gpuNextSegments.clear();
        if (csrPipeline != null) {
            try { csrPipeline.close(); }
            catch (RuntimeException | Error cleanup) {
                if (cleanup != primary) primary.addSuppressed(cleanup);
            }
        }
    }

    private static void processEdgeBatches(final GpuHostBatch input,
            final GpuEdgeBatch[] batches, final int depth) {
        if (batches.length == 0) {
            if (semanticSidecar != null && semanticSidecar.needsStutteringEdges()) {
                throw new IllegalStateException(
                        "checked GPU semantic checks require an edge stream");
            }
            return;
        }
        if (semanticSidecar != null
                && semanticSidecar.usesCompactLiveness()) {
            processCompactEdgeBatches(input, batches, depth);
            return;
        }
        int activeSourceBase = -1;
        int activeSourceCount = -1;
        TLCState[] sources = null;
        GpuCheckedSemanticSidecar.EdgeBatch semanticBatch = null;
        Map<Long, TLCState> targetCache = null;
        final long[] prefix = fixedPrefixHeap();
        final int vars = variableCount;

        for (GpuEdgeBatch batch : batches) {
            for (int descriptor = 0; descriptor < batch.descriptors.length;
                    descriptor += GpuEdgeBatch.DESCRIPTOR_WORDS) {
                final int heapOffset = batch.descriptors[descriptor];
                final int heapLength = batch.descriptors[descriptor + 1];
                final int rootsOffset = batch.descriptors[descriptor + 2];
                final int edgeCount = batch.descriptors[descriptor + 3];
                final int recordOffset = batch.descriptors[descriptor + 4];
                final int sourceBase = batch.descriptors[descriptor + 5];
                final int sourceCount = batch.descriptors[descriptor + 6];
                if (sourceBase != activeSourceBase) {
                    if (semanticBatch != null) {
                        semanticSidecar.finishEdgeBatch(semanticBatch);
                    }
                    sources = decodeInputSources(input, sourceBase, sourceCount,
                            depth + 1);
                    if (depth == 0 && semanticSidecar != null && !isUnified()) {
                        semanticSidecar.addInitialSources(sources);
                    }
                    semanticBatch = semanticSidecar == null ? null
                            : semanticSidecar.beginEdgeBatch(sources, depth);
                    targetCache = new HashMap<Long, TLCState>();
                    activeSourceBase = sourceBase;
                    activeSourceCount = sourceCount;
                } else if (sourceCount != activeSourceCount) {
                    throw new IllegalStateException(
                            "checked GPU edge chunks disagree on source range");
                }

                final long[] heap = Arrays.copyOf(prefix,
                        prefix.length + heapLength);
                System.arraycopy(batch.heap, heapOffset, heap, prefix.length,
                        heapLength);
                for (int edge = 0; edge < edgeCount; edge++) {
                    final int record = recordOffset
                            + edge * GpuEdgeBatch.RECORD_WORDS;
                    final long sourceOrdinalWord = batch.records[record];
                    final long sourceId = batch.records[record + 1];
                    final long targetId = batch.records[record + 2];
                    final long targetFingerprint = batch.records[record + 3];
                    final long flags = batch.records[record + 4];
                    final long actionLabelBits = batch.records[record + 5];
                    if (sourceOrdinalWord < 0L
                            || sourceOrdinalWord >= activeSourceCount
                            || sourceId <= 0L || targetId <= 0L
                            || (flags & ~GpuEdgeBatch.FLAG_STUTTERING) != 0L) {
                        throw new IllegalStateException(
                                "checked GPU edge record is invalid");
                    }
                    final int sourceOrdinal = (int) sourceOrdinalWord;
                    final boolean stuttering = (flags
                            & GpuEdgeBatch.FLAG_STUTTERING) != 0L;
                    final TLCState target;
                    if (stuttering) {
                        target = sources[sourceOrdinal];
                        target.setGpuFingerprint(targetFingerprint);
                    } else {
                        final Long stableId = Long.valueOf(targetId);
                        TLCState decoded = isUnified() ? null : targetCache.get(stableId);
                        if (decoded == null) {
                            decoded = CheckedValueEncoder.decodeSemanticState(
                                    semanticTemplate, heap, batch.roots,
                                    rootsOffset + edge * vars, depth + 2);
                            decoded.setGpuFingerprint(targetFingerprint);
                            if (!isUnified()) targetCache.put(stableId, decoded);
                        }
                        target = decoded;
                    }
                    if (semanticBatch != null) {
                        if (isUnified()) {
                            semanticSidecar.checkCanonicalEdge(semanticBatch, sourceOrdinal,
                                    sourceId, targetId, targetFingerprint, target,
                                    stuttering, actionLabelBits);
                        } else {
                            semanticSidecar.checkEdge(semanticBatch,
                                    sourceOrdinal, target, stuttering, actionLabelBits);
                        }
                    }
                }
            }
        }
        if (semanticBatch != null) {
            semanticSidecar.finishEdgeBatch(semanticBatch);
        }
    }

    private static void processCompactEdgeBatches(final GpuHostBatch input,
            final GpuEdgeBatch[] batches, final int depth) {
        final Map<Integer, CompactSourceEdges> groups =
                new HashMap<Integer, CompactSourceEdges>();
        for (GpuEdgeBatch batch : batches) {
            if (!batch.isCompact()) {
                throw new IllegalStateException(
                        "compact GPU liveness received full-state edge payload");
            }
            for (int descriptor = 0; descriptor < batch.descriptors.length;
                    descriptor += GpuEdgeBatch.DESCRIPTOR_WORDS) {
                final int edgeCount = batch.descriptors[descriptor + 3];
                final int recordOffset = batch.descriptors[descriptor + 4];
                final int sourceBase = batch.descriptors[descriptor + 5];
                final int sourceCount = batch.descriptors[descriptor + 6];
                CompactSourceEdges group = groups.get(Integer.valueOf(sourceBase));
                if (group == null) {
                    group = new CompactSourceEdges(sourceBase, sourceCount,
                            decodeInputSources(input, sourceBase, sourceCount,
                                    depth + 1));
                    groups.put(Integer.valueOf(sourceBase), group);
                } else if (group.sources.length != sourceCount) {
                    throw new IllegalStateException(
                            "compact GPU edge chunks disagree on source range");
                }
                for (int edge = 0; edge < edgeCount; edge++) {
                    final int record = recordOffset
                            + edge * GpuEdgeBatch.RECORD_WORDS;
                    final int source = validateCompactEdgeRecord(batch,
                            record, sourceCount);
                    group.edgeCounts[source]++;
                    group.edgeCount++;
                    final long flags = batch.records[record + 4];
                    if ((flags & GpuEdgeBatch.FLAG_STUTTERING) != 0L) {
                        final long fingerprint = batch.records[record + 3];
                        if (group.hasSourceFingerprint[source]
                                && group.sourceFingerprints[source]
                                        != fingerprint) {
                            throw new IllegalStateException(
                                    "GPU source fingerprint changed within one segment");
                        }
                        group.sourceFingerprints[source] = fingerprint;
                        group.hasSourceFingerprint[source] = true;
                    }
                }
            }
        }

        for (CompactSourceEdges group : groups.values()) {
            group.allocateEdges();
        }
        for (GpuEdgeBatch batch : batches) {
            for (int descriptor = 0; descriptor < batch.descriptors.length;
                    descriptor += GpuEdgeBatch.DESCRIPTOR_WORDS) {
                final int edgeCount = batch.descriptors[descriptor + 3];
                final int recordOffset = batch.descriptors[descriptor + 4];
                final int sourceBase = batch.descriptors[descriptor + 5];
                final CompactSourceEdges group = groups.get(
                        Integer.valueOf(sourceBase));
                for (int edge = 0; edge < edgeCount; edge++) {
                    final int record = recordOffset
                            + edge * GpuEdgeBatch.RECORD_WORDS;
                    final int source = (int) batch.records[record];
                    final int output = group.nextEdge[source]++;
                    group.targetFingerprints[output] = batch.records[record + 3];
                    group.actionLabelBits[output] = batch.records[record + 5];
                }
            }
        }
        for (CompactSourceEdges group : groups.values()) {
            for (int source = 0; source < group.sources.length; source++) {
                if (!group.hasSourceFingerprint[source]) {
                    throw new IllegalStateException(
                            "compact GPU edge stream omitted a stuttering source edge");
                }
                group.sources[source].setGpuFingerprint(
                        group.sourceFingerprints[source]);
            }
            if (depth == 0) semanticSidecar.addInitialSources(group.sources);
            semanticSidecar.addCompactEdges(group.sources,
                    group.sourceFingerprints, group.edgeOffsets,
                    group.targetFingerprints, group.actionLabelBits);
        }
    }

    private static int validateCompactEdgeRecord(final GpuEdgeBatch batch,
            final int record, final int sourceCount) {
        final long sourceOrdinal = batch.records[record];
        final long sourceId = batch.records[record + 1];
        final long targetId = batch.records[record + 2];
        final long flags = batch.records[record + 4];
        if (sourceOrdinal < 0L || sourceOrdinal >= sourceCount
                || sourceId <= 0L || targetId <= 0L
                || (flags & ~GpuEdgeBatch.FLAG_STUTTERING) != 0L
                || ((flags & GpuEdgeBatch.FLAG_STUTTERING) != 0L
                        && sourceId != targetId)) {
            throw new IllegalStateException(
                    "checked GPU compact edge record is invalid");
        }
        return (int) sourceOrdinal;
    }

    private static TLCState[] decodeInputSources(final GpuHostBatch input,
            final int requestedBase, final int requestedCount,
            final int level) {
        int sourceBase = 0;
        final int vars = variableCount;
        final long[] prefix = fixedPrefixHeap();
        for (int descriptor = 0; descriptor < input.segmentDescriptors.length;
                descriptor += 4) {
            final int heapOffset = input.segmentDescriptors[descriptor];
            final int heapLength = input.segmentDescriptors[descriptor + 1];
            final int rootsOffset = input.segmentDescriptors[descriptor + 2];
            final int rootsLength = input.segmentDescriptors[descriptor + 3];
            final int stateCount = rootsLength / vars;
            if (sourceBase == requestedBase) {
                if (stateCount != requestedCount) {
                    throw new IllegalStateException(
                            "checked GPU edge source count does not match input segment");
                }
                final long[] heap = Arrays.copyOf(prefix,
                        prefix.length + heapLength);
                System.arraycopy(input.dynamicHeap, heapOffset, heap,
                        prefix.length, heapLength);
                final TLCState[] states = new TLCState[stateCount];
                for (int state = 0; state < stateCount; state++) {
                    states[state] = CheckedValueEncoder.decodeSemanticState(
                            semanticTemplate, heap, input.absoluteRoots,
                            rootsOffset + state * vars, level);
                }
                return states;
            }
            sourceBase += stateCount;
        }
        throw new IllegalStateException(
                "checked GPU edge source range is absent from input batch");
    }

    private static GpuHostBatch checkUnfilteredBatch(final GpuHostBatch batch, final int depth) {
        checkInvariants(batch, depth);
        return batch;
    }

    private static GpuHostBatch checkGpuSemanticBatch(final GpuHostBatch batch,
            final int depth) {
        if (symmetryInvariantChecker != null) checkInvariants(batch, depth);
        return batch;
    }

    private static boolean isUnified() {
        return semanticDescriptor != null && semanticDescriptor.unified();
    }

    private static GpuHostBatch checkSymmetricBatch(final GpuHostBatch batch, final int depth) {
        return observeAndFilterBatch(batch, depth, false);
    }

    private static GpuHostBatch observeAndFilterBatch(final GpuHostBatch batch,
            final int depth, final boolean initial) {
        if (batch == null || semanticSidecar == null) return batch;
        final boolean observe = initial
                ? semanticSidecar.needsInitialObservation()
                : semanticSidecar.needsStateFiltering();
        if (!observe) return batch;

        final int vars = variableCount;
        final int[] rootsOut = new int[batch.absoluteRoots.length];
        final int[] descriptorsOut = new int[batch.segmentDescriptors.length];
        final long[] prefix = fixedPrefixHeap();
        int rootsOutLength = 0;
        int descriptorOutLength = 0;

        for (int descriptor = 0; descriptor < batch.segmentDescriptors.length;
                descriptor += 4) {
            final int heapOffset = batch.segmentDescriptors[descriptor];
            final int heapLength = batch.segmentDescriptors[descriptor + 1];
            final int rootsOffset = batch.segmentDescriptors[descriptor + 2];
            final int rootsLength = batch.segmentDescriptors[descriptor + 3];
            final long[] heap = Arrays.copyOf(prefix, prefix.length + heapLength);
            System.arraycopy(batch.dynamicHeap, heapOffset, heap, prefix.length,
                    heapLength);
            final int acceptedRootsFirst = rootsOutLength;

            for (int roots = rootsOffset; roots < rootsOffset + rootsLength;
                    roots += vars) {
                final TLCState state = CheckedValueEncoder.decodeSemanticState(
                        semanticTemplate, heap, batch.absoluteRoots, roots, depth + 1);
                if (semanticSidecar.acceptState(state, initial)) {
                    if (!initial) symmetryInvariantChecker.check(state);
                    System.arraycopy(batch.absoluteRoots, roots, rootsOut,
                            rootsOutLength, vars);
                    rootsOutLength += vars;
                }
            }
            if (rootsOutLength > acceptedRootsFirst) {
                descriptorsOut[descriptorOutLength++] = heapOffset;
                descriptorsOut[descriptorOutLength++] = heapLength;
                descriptorsOut[descriptorOutLength++] = acceptedRootsFirst;
                descriptorsOut[descriptorOutLength++] =
                        rootsOutLength - acceptedRootsFirst;
            }
        }
        if (rootsOutLength == 0) return null;
        return new GpuHostBatch(batch.dynamicHeap,
                Arrays.copyOf(rootsOut, rootsOutLength),
                Arrays.copyOf(descriptorsOut, descriptorOutLength));
    }

    private static void checkInvariants(final GpuHostBatch batch, final int level) {
        if (propertyTool == null || propertyTool.getInvariants().length == 0) return;
        final Action[] invariants = propertyTool.getInvariants();
        final int vars = variableCount;
        final long[] prefix = fixedPrefixHeap();
        for (int descriptor = 0; descriptor < batch.segmentDescriptors.length;
                descriptor += 4) {
            final int heapOffset = batch.segmentDescriptors[descriptor];
            final int heapLength = batch.segmentDescriptors[descriptor + 1];
            final int rootsOffset = batch.segmentDescriptors[descriptor + 2];
            final int rootsLength = batch.segmentDescriptors[descriptor + 3];
            final long[] heap = Arrays.copyOf(prefix, prefix.length + heapLength);
            System.arraycopy(batch.dynamicHeap, heapOffset, heap, prefix.length,
                    heapLength);
            for (int roots = rootsOffset; roots < rootsOffset + rootsLength;
                    roots += vars) {
                if (isUnified()) {
                    symmetryInvariantChecker.checkEncoded(semanticTemplate, heap,
                            batch.absoluteRoots, roots, level + 1);
                    continue;
                }
                final TLCState state = CheckedValueEncoder.decodeSemanticState(
                        semanticTemplate, heap, batch.absoluteRoots, roots, level + 1);
                for (int invariant = 0; invariant < invariants.length; invariant++) {
                    if (!propertyTool.isValid(invariants[invariant], state)) {
                        throw new GpuTlaCheckedFrontier.InvariantViolationException(state, invariant);
                    }
                }
            }
        }
    }

    private static void recordGpuBatch(final int depth, final GpuHostBatch batch) {
        final long[] prefix = fixedPrefixHeap();
        for (int descriptor = 0; descriptor < batch.segmentDescriptors.length; descriptor += 4) {
            final int heapOffset = batch.segmentDescriptors[descriptor];
            final int heapLength = batch.segmentDescriptors[descriptor + 1];
            final int rootsOffset = batch.segmentDescriptors[descriptor + 2];
            final int rootsLength = batch.segmentDescriptors[descriptor + 3];
            final long[] heap = Arrays.copyOf(prefix, prefix.length + heapLength);
            System.arraycopy(batch.dynamicHeap, heapOffset, heap, prefix.length, heapLength);
            final int[] roots = Arrays.copyOfRange(batch.absoluteRoots,
                    rootsOffset, rootsOffset + rootsLength);
            recordValidationStates(depth, heap, toLongRoots(roots));
        }
    }

    private static void recordValidationStates(final int depth, final long[] heap,
            final long[] roots) {
        if (!GpuStateSetRecorder.fingerprintsEnabled()) {
            GpuStateSetRecorder.recordGpu(depth, variableNames, heap, roots);
            return;
        }
        if (semanticDescriptor != null && semanticDescriptor.enabled()) {
            GpuStateSetRecorder.recordFingerprints(depth,
                    GPUCheckedKernel.semanticValidationFingerprints(
                            heap, roots, variableCount));
            return;
        }
        final int[] offsets = new int[roots.length];
        for (int root = 0; root < roots.length; root++) offsets[root] = Math.toIntExact(roots[root]);
        final long[] fingerprints = new long[roots.length / variableCount];
        for (int state = 0; state < fingerprints.length; state++) {
            fingerprints[state] = CheckedValueEncoder.decodeSemanticState(semanticTemplate,
                    heap, offsets, state * variableCount, depth + TLCState.INIT_LEVEL)
                    .fingerPrint(propertyTool);
        }
        GpuStateSetRecorder.recordFingerprints(depth, fingerprints);
    }

    private static long[] fixedPrefixHeap() {
        if (semanticTemplate == null || cachedConstantHeap == null) {
            throw new IllegalStateException("generic GPU fixed prefix is not initialized");
        }
        final long[] prefix = Arrays.copyOf(semanticTemplate.heap,
                semanticTemplate.heap.length + cachedConstantHeap.length);
        System.arraycopy(cachedConstantHeap, 0, prefix, semanticTemplate.heap.length,
                cachedConstantHeap.length);
        return prefix;
    }

    private static int fixedPrefixWords() {
        if (cachedConstantHeap == null) {
            throw new IllegalStateException("generic GPU IR is not cached before loading a frontier segment");
        }
        return baseHeapWords + cachedConstantHeap.length;
    }

    private static long[] rebaseRoots(final long[] roots, final int base) {
        final long[] out = roots.clone();
        for (int i = 0; i < out.length; i++) out[i] += base;
        return out;
    }

    private static void cacheProgram(final GpuCheckedTlaSuccessorIR ir) {
        if (cachedIR == ir) {
            return;
        }
        cachedIR = ir;
        cachedExprProgram = rebaseConstants(ir.exprProgram());
        cachedExprLens = ir.semanticDeviceExprLens();
        cachedConstantHeap = CheckedValueEncoder.rebasedSemanticHeap(ir.constantHeap(), baseHeapWords);
    }

    private static long[] rebaseConstants(final long[] program) {
        final long[] out = new long[program.length];
        for (int i = 0; i < program.length; i += 2) {
            out[i] = program[i];
            out[i + 1] = program[i] == GpuCheckedTlaIR.OP_LOAD_CONST ? program[i + 1] + baseHeapWords : program[i + 1];
        }
        return out;
    }

    public static long[] stats() {
        final long[] stats = GPUCheckedKernel.genericFrontierStats();
        if (stats.length >= 3) stats[2] = currentFrontierSize;
        if (stats.length >= 2 && semanticSidecar != null
                && semanticSidecar.needsStateFiltering()) {
            stats[1] = semanticSidecar.canonicalDistinctCount();
        }
        return stats;
    }

    public static long[] transferStats() {
        return GPUCheckedKernel.genericFrontierTransferStats();
    }

    public static String frontierMode() {
        return gpuSegmented ? "gpu-segmented" : (segmented ? "host-segmented" : "resident");
    }

    private static long[] toLongRoots(final int[] roots) {
        final long[] out = new long[roots.length];
        for (int i = 0; i < roots.length; i++) out[i] = roots[i];
        return out;
    }

    private static final class GpuEdgeBatch {
        private static final int RECORD_WORDS = 6;
        private static final int DESCRIPTOR_WORDS = 7;
        private static final long FLAG_STUTTERING = 1L;

        private final long[] heap;
        private final int[] roots;
        private final long[] records;
        private final int[] descriptors;

        private GpuEdgeBatch(final long[] heap, final int[] roots,
                final long[] records, final int[] descriptors) {
            this.heap = heap;
            this.roots = roots;
            this.records = records;
            this.descriptors = descriptors;
            validate();
        }

        private boolean isCompact() {
            return heap.length == 0 && roots.length == 0;
        }

        private void validate() {
            if (descriptors.length == 0
                    || descriptors.length % DESCRIPTOR_WORDS != 0) {
                throw new IllegalStateException(
                        "checked GPU edge batch has invalid descriptors");
            }
            for (int descriptor = 0; descriptor < descriptors.length;
                    descriptor += DESCRIPTOR_WORDS) {
                final int heapOffset = descriptors[descriptor];
                final int heapLength = descriptors[descriptor + 1];
                final int rootsOffset = descriptors[descriptor + 2];
                final int edgeCount = descriptors[descriptor + 3];
                final int recordOffset = descriptors[descriptor + 4];
                final int sourceBase = descriptors[descriptor + 5];
                final int sourceCount = descriptors[descriptor + 6];
                final long rootWords = (long) edgeCount * variableCount;
                final long recordWords = (long) edgeCount * RECORD_WORDS;
                final boolean compact = heap.length == 0 && roots.length == 0;
                if (heapOffset < 0 || heapLength < 0
                        || heapOffset > heap.length - heapLength
                        || rootsOffset < 0 || edgeCount <= 0
                        || (!compact && rootWords > roots.length - rootsOffset)
                        || (compact && (heapLength != 0 || rootsOffset != 0))
                        || recordOffset < 0
                        || recordWords > records.length - recordOffset
                        || sourceBase < 0 || sourceCount <= 0) {
                    throw new IllegalStateException(
                            "checked GPU edge batch contains an invalid chunk");
                }
            }
        }
    }

    private static final class CompactSourceEdges {
        private final TLCState[] sources;
        private final long[] sourceFingerprints;
        private final boolean[] hasSourceFingerprint;
        private final int[] edgeCounts;
        private int[] edgeOffsets;
        private int[] nextEdge;
        private long[] targetFingerprints;
        private long[] actionLabelBits;
        private int edgeCount;

        private CompactSourceEdges(final int sourceBase,
                final int sourceCount, final TLCState[] sources) {
            if (sourceBase < 0 || sourceCount <= 0
                    || sources.length != sourceCount) {
                throw new IllegalArgumentException(
                        "invalid compact GPU source group");
            }
            this.sources = sources;
            this.sourceFingerprints = new long[sourceCount];
            this.hasSourceFingerprint = new boolean[sourceCount];
            this.edgeCounts = new int[sourceCount];
        }

        private void allocateEdges() {
            edgeOffsets = new int[sources.length + 1];
            for (int source = 0; source < sources.length; source++) {
                edgeOffsets[source + 1] = edgeOffsets[source]
                        + edgeCounts[source];
            }
            if (edgeOffsets[sources.length] != edgeCount) {
                throw new IllegalStateException(
                        "compact GPU edge count mismatch");
            }
            nextEdge = Arrays.copyOf(edgeOffsets, sources.length);
            targetFingerprints = new long[edgeCount];
            actionLabelBits = new long[edgeCount];
        }
    }

    /** Partition only source root ranges before any generation side effects.
     * Each slice retains the original immutable value heap and source order.
     * Native consumes/compacts each slice before resetting its temporary heap.
     * No failed generation is retried and stable IDs remain session-wide.
     */
    static int[] splitSourceDescriptors(final int[] descriptors, final int vars,
            final int limit) {
        if (vars <= 0 || limit <= 0 || descriptors.length == 0
                || descriptors.length % 4 != 0) {
            throw new IllegalArgumentException("invalid generation source partition");
        }
        long count = 0;
        for (int d = 0; d < descriptors.length; d += 4) {
            final int roots = descriptors[d + 3];
            if (descriptors[d] < 0 || descriptors[d + 1] < 0 || descriptors[d + 2] < 0
                    || roots <= 0 || roots % vars != 0
                    || descriptors[d + 2] > Integer.MAX_VALUE - roots) {
                throw new IllegalArgumentException("invalid generation source descriptor");
            }
            count += ((long) roots / vars + limit - 1L) / limit;
        }
        if (count > Integer.MAX_VALUE / 4) {
            throw new IllegalArgumentException("generation descriptor count exceeds Java array range");
        }
        if (count == descriptors.length / 4) return descriptors;
        final int[] result = new int[(int) count * 4];
        int out = 0;
        for (int d = 0; d < descriptors.length; d += 4) {
            final int states = descriptors[d + 3] / vars;
            for (int first = 0; first < states;) {
                final int n = Math.min(limit, states - first);
                result[out++] = descriptors[d];
                result[out++] = descriptors[d + 1];
                result[out++] = descriptors[d + 2] + first * vars;
                result[out++] = n * vars;
                first += n;
            }
        }
        return result;
    }

    private static final class GpuHostBatch {
        private final long[] dynamicHeap;
        private final int[] absoluteRoots;
        private final int[] segmentDescriptors;

        private GpuHostBatch(final long[] dynamicHeap, final int[] absoluteRoots,
                final int[] segmentDescriptors) {
            this.dynamicHeap = dynamicHeap;
            this.absoluteRoots = absoluteRoots;
            this.segmentDescriptors = segmentDescriptors;
            validate();
        }

        private static GpuHostBatch initial(final CheckedValueEncoder.EncodedSemanticState state) {
            return new GpuHostBatch(new long[0], state.roots.clone(),
                    new int[] { 0, 0, 0, state.roots.length });
        }

        private int stateCount() {
            final int vars = variableCount;
            long states = 0L;
            for (int descriptor = 0; descriptor < segmentDescriptors.length; descriptor += 4) {
                states += segmentDescriptors[descriptor + 3] / vars;
            }
            if (states > Integer.MAX_VALUE) {
                throw new IllegalStateException("CPU GPU-segmented batch exceeds Java state count range");
            }
            return (int) states;
        }

        private void validate() {
            final int vars = variableCount;
            if (vars <= 0 || segmentDescriptors.length == 0
                    || segmentDescriptors.length % 4 != 0) {
                throw new IllegalStateException("CPU GPU-segmented batch has invalid descriptors");
            }
            for (int descriptor = 0; descriptor < segmentDescriptors.length; descriptor += 4) {
                final int heapOffset = segmentDescriptors[descriptor];
                final int heapLength = segmentDescriptors[descriptor + 1];
                final int rootsOffset = segmentDescriptors[descriptor + 2];
                final int rootsLength = segmentDescriptors[descriptor + 3];
                if (heapOffset < 0 || heapLength < 0
                        || heapOffset > dynamicHeap.length - heapLength
                        || rootsOffset < 0 || rootsLength <= 0
                        || rootsOffset > absoluteRoots.length - rootsLength
                        || rootsLength % vars != 0
                        || rootsLength / vars > segmentMaxStates) {
                    throw new IllegalStateException("CPU GPU-segmented batch contains an invalid segment");
                }
            }
        }
    }

    /**
     * Groups independent logical segments into one JNI transfer batch. Heap
     * offsets inside each descriptor stay local to that segment; native code
     * uploads descriptors one at a time at the fixed-prefix boundary.
     */
    private static final class GpuHostBatchBuilder {
        private final int maxBytes;
        private long[] heap = new long[0];
        private int[] roots = new int[0];
        private int[] descriptors = new int[16];
        private int heapWords;
        private int rootWords;
        private int descriptorWords;

        private GpuHostBatchBuilder(final int maxBytes) {
            this.maxBytes = Math.max(1, maxBytes);
        }

        private boolean isEmpty() {
            return descriptorWords == 0;
        }

        private boolean canFit(final int additionalHeapWords,
                final int additionalRootWords) {
            if (isEmpty()) return true;
            final long bytes = ((long) heapWords + additionalHeapWords)
                    * Long.BYTES
                    + ((long) rootWords + additionalRootWords
                            + descriptorWords + 4L) * Integer.BYTES;
            return bytes <= maxBytes;
        }

        private void append(final GpuHostBatch source, final int heapOffset,
                final int heapLength, final int rootsOffset,
                final int rootsLength) {
            ensureHeapCapacity(heapWords + heapLength);
            ensureRootCapacity(rootWords + rootsLength);
            ensureDescriptorCapacity(descriptorWords + 4);
            System.arraycopy(source.dynamicHeap, heapOffset, heap, heapWords,
                    heapLength);
            System.arraycopy(source.absoluteRoots, rootsOffset, roots, rootWords,
                    rootsLength);
            descriptors[descriptorWords++] = heapWords;
            descriptors[descriptorWords++] = heapLength;
            descriptors[descriptorWords++] = rootWords;
            descriptors[descriptorWords++] = rootsLength;
            heapWords += heapLength;
            rootWords += rootsLength;
        }

        private GpuHostBatch flush() {
            if (isEmpty()) {
                throw new IllegalStateException(
                        "checked GPU transfer batch is empty");
            }
            final GpuHostBatch result = new GpuHostBatch(
                    Arrays.copyOf(heap, heapWords),
                    Arrays.copyOf(roots, rootWords),
                    Arrays.copyOf(descriptors, descriptorWords));
            heapWords = 0;
            rootWords = 0;
            descriptorWords = 0;
            return result;
        }

        private void ensureHeapCapacity(final int capacity) {
            if (capacity <= heap.length) return;
            heap = Arrays.copyOf(heap, grow(heap.length, capacity));
        }

        private void ensureRootCapacity(final int capacity) {
            if (capacity <= roots.length) return;
            roots = Arrays.copyOf(roots, grow(roots.length, capacity));
        }

        private void ensureDescriptorCapacity(final int capacity) {
            if (capacity <= descriptors.length) return;
            descriptors = Arrays.copyOf(descriptors,
                    grow(descriptors.length, capacity));
        }

        private static int grow(final int current, final int required) {
            long next = Math.max(16L, current);
            while (next < required) next = Math.min(Integer.MAX_VALUE, next * 2L);
            if (next < required) {
                throw new OutOfMemoryError(
                        "checked GPU transfer batch exceeds Java array capacity");
            }
            return (int) next;
        }
    }

    private static final class InitialBatchBuilder {
        private final int maxStates;
        private final int maxHeapWords;
        private final int fixedPrefixWords;
        private final int vars;
        private long[] heap;
        private int[] roots;
        private int heapWords;
        private int stateCount;

        private InitialBatchBuilder(final int maxStates, final int maxHeapWords,
                final int fixedPrefixWords, final int vars) {
            this.maxStates = maxStates;
            this.maxHeapWords = maxHeapWords;
            this.fixedPrefixWords = fixedPrefixWords;
            this.vars = vars;
            this.heap = new long[Math.min(maxHeapWords, 65536)];
            this.roots = new int[Math.min(maxStates, 4096) * vars];
        }

        private boolean isEmpty() {
            return stateCount == 0;
        }

        private boolean isFull() {
            return stateCount >= maxStates || heapWords >= maxHeapWords;
        }

        private boolean canFit(final CheckedValueEncoder.EncodedSemanticState state) {
            if (state.heap.length > maxHeapWords) {
                throw new IllegalStateException("one checked GPU initial state requires "
                        + state.heap.length + " dynamic heap words, capacity is "
                        + maxHeapWords);
            }
            return stateCount == 0 || (stateCount < maxStates
                    && heapWords <= maxHeapWords - state.heap.length);
        }

        private void add(final CheckedValueEncoder.EncodedSemanticState state) {
            if (!canFit(state)) {
                throw new IllegalStateException(
                        "checked GPU initial segment capacity was not flushed");
            }
            ensureHeapCapacity(heapWords + state.heap.length);
            ensureRootCapacity((stateCount + 1) * vars);
            final int absoluteBase = fixedPrefixWords + heapWords;
            CheckedValueEncoder.copySemanticHeap(state.heap, heap, heapWords, absoluteBase);
            for (int i = 0; i < vars; i++) {
                roots[stateCount * vars + i] = state.roots[i] + absoluteBase;
            }
            heapWords += state.heap.length;
            stateCount++;
        }

        private GpuHostBatch flush() {
            if (stateCount == 0) return null;
            final long[] dynamicHeap = Arrays.copyOf(heap, heapWords);
            final int[] absoluteRoots = Arrays.copyOf(roots, stateCount * vars);
            final int[] accepted = GPUCheckedKernel.genericFrontierAppendInitialGpuSegment(
                    dynamicHeap, absoluteRoots, fixedPrefixWords);
            if (accepted == null) {
                throw new IllegalStateException(
                        "checked GPU initial segment returned no acceptance result");
            }
            final int[] acceptedRoots = new int[accepted.length * vars];
            for (int i = 0; i < accepted.length; i++) {
                final int state = accepted[i];
                if (state < 0 || state >= stateCount) {
                    throw new IllegalStateException(
                            "checked GPU initial segment returned an invalid state index");
                }
                System.arraycopy(absoluteRoots, state * vars, acceptedRoots,
                        i * vars, vars);
            }
            heapWords = 0;
            stateCount = 0;
            if (accepted.length == 0) return null;
            return new GpuHostBatch(dynamicHeap, acceptedRoots,
                    new int[] { 0, dynamicHeap.length, 0, acceptedRoots.length });
        }

        private void ensureHeapCapacity(final int capacity) {
            if (capacity <= heap.length) return;
            int next = Math.max(capacity, Math.min(maxHeapWords, heap.length * 2));
            if (next > maxHeapWords) next = maxHeapWords;
            heap = Arrays.copyOf(heap, next);
        }

        private void ensureRootCapacity(final int capacity) {
            if (capacity <= roots.length) return;
            final int maxRoots = maxStates * vars;
            int next = Math.max(capacity, Math.min(maxRoots, roots.length * 2));
            if (next > maxRoots) next = maxRoots;
            roots = Arrays.copyOf(roots, next);
        }
    }

    private static final class HostSegment {
        private final long[] heap;
        private final long[] roots;

        private HostSegment(final long[] heap, final long[] roots) {
            this.heap = heap;
            this.roots = roots;
        }

        private static HostSegment fromEncoded(final CheckedValueEncoder.EncodedSemanticState state) {
            return new HostSegment(state.heap.clone(), toLongRoots(state.roots));
        }

        private int stateCount() {
            final int vars = variableCount;
            if (vars <= 0 || roots.length % vars != 0) {
                throw new IllegalStateException("CPU frontier segment has invalid root count");
            }
            return roots.length / vars;
        }

        private static HostSegment fromPacket(final long[] packet, final int expectedStatus) {
            if (packet == null || packet.length < 5) {
                throw new IllegalStateException("generic GPU segmented frontier returned an invalid packet");
            }
            final int status = (int) packet[0];
            final int count = (int) packet[1];
            final int heapWords = (int) packet[2];
            final int vars = (int) packet[3];
            if (status != expectedStatus) {
                if (status == GpuCheckedTlaSuccessorIR.STATUS_HEAP_OVERFLOW) {
                    throw new IllegalStateException("generic GPU segmented heap capacity exceeded; increase -Dtlc.gpu.generic.heap.extra.words");
                }
                throw new IllegalStateException("generic GPU segmented frontier failed with status " + status);
            }
            if (count <= 0) return null;
            if (vars != variableCount || heapWords < 0
                    || packet.length != 5L + heapWords + (long) count * vars) {
                throw new IllegalStateException("generic GPU segmented frontier packet shape is invalid");
            }
            final long[] heap = Arrays.copyOfRange(packet, 5, 5 + heapWords);
            final long[] roots = Arrays.copyOfRange(packet, 5 + heapWords, packet.length);
            return new HostSegment(heap, roots);
        }
    }
}
