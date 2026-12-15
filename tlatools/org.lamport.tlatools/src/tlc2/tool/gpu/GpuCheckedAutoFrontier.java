package tlc2.tool.gpu;

import tlc2.tool.Action;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.fp.FPSet;
import tlc2.tool.liveness.ILiveCheck;

/** Independent checked-auto dispatcher built on the gpu-segmented data path. */
public final class GpuCheckedAutoFrontier {
    private static int maxStates;
    private static int variableCount;
    private static ITool tool;
    private static GpuCheckedExecutionPlan plan;
    private static GpuCheckedTlaSuccessorIR ir;
    private static GpuCheckedSemanticDescriptor semanticDescriptor;
    private static GpuFiniteStateDomain.Plan finiteDomain;
    private static GpuFiniteStateDictionary finiteDictionary;
    private static long initialStates;
    private static long[] lastStats = new long[12];
    private static ILiveCheck liveCheck;

    private GpuCheckedAutoFrontier() {
    }

    public static boolean requested() {
        return GpuCheckedExecutionPlan.isCheckedAutoRequested();
    }

    public static void init(final int maxStatesHint, final int varCount,
            final ITool modelTool, final GpuCheckedExecutionPlan executionPlan,
            final FPSet modelFPSet, final ILiveCheck modelLiveCheck) {
        final String frontier = System.getProperty(
                "tlc.gpu.generic.frontier", "resident");
        if (!"gpu-segmented".equalsIgnoreCase(frontier)) {
            throw new IllegalArgumentException(
                    "checked-auto requires -Dtlc.gpu.generic.frontier=gpu-segmented");
        }
        if (modelTool == null || executionPlan == null
                || !executionPlan.usesCheckedPath()) {
            throw new IllegalArgumentException(
                    "checked-auto requires a checked execution plan and TLC tool");
        }
        final Action[] actions = modelTool.getActions();
        if (actions == null || actions.length == 0) {
            throw new UnsupportedOperationException(
                    "checked-auto requires at least one Next action");
        }
        maxStates = maxStatesHint > 0 ? maxStatesHint
                : Integer.getInteger("tlc.gpu.generic.max.states", 1000000);
        variableCount = varCount;
        tool = modelTool;
        plan = executionPlan;
        ir = null;
        semanticDescriptor = null;
        finiteDomain = GpuCheckedIdentity.configured() == GpuCheckedIdentity.NEW_LEGACY64
                ? GpuFiniteStateDomain.analyze(modelTool) : null;
        finiteDictionary = null;
        if (finiteDomain != null && finiteDomain.reason == null
                && Boolean.parseBoolean(System.getProperty("tlc.gpu.checked.finite.domain", "true"))) {
            try {
                finiteDictionary = GpuFiniteStateDictionary.from(finiteDomain);
            } catch (UnsupportedOperationException | IllegalArgumentException e) {
                finiteDomain = new GpuFiniteStateDomain.Plan(java.util.List.of(), 0,
                        e.getMessage(), finiteDomain.elapsedNanos);
            }
        }

        initialStates = 0L;
        lastStats = new long[12];
        liveCheck = modelLiveCheck;
        GpuCheckedSemanticRuntime.beginInitialization();
    }

    public static void appendInitial(final TLCState state) {
        if (state == null) {
            throw new IllegalArgumentException("checked-auto initial state is null");
        }
        final CheckedValueEncoder.EncodedSemanticState encoded =
                CheckedValueEncoder.encodeSemanticState(state);
        if (finiteDictionary != null) finiteDomain.encode(state);
        if (initialStates == 0L) {
            initializeUnified(state, encoded);
        } else {
            GpuTlaCheckedFrontier.appendInitial(encoded, ir);
        }
        initialStates++;
    }

    private static void initializeUnified(final TLCState state,
            final CheckedValueEncoder.EncodedSemanticState encoded) {
        try {
            ir = GpuCheckedTlaSuccessorCompiler.compileActions(tool, state,
                    tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), liveCheck, true);
            semanticDescriptor = GpuCheckedSemanticDescriptor.select(tool, plan, ir, encoded, liveCheck);
            if (!semanticDescriptor.enabled()) {
                throw new UnsupportedOperationException("unified canonical identity unavailable: "
                        + semanticDescriptor.fallbackReason());
            }
            if (liveCheck != null && !semanticDescriptor.gpuLivenessLabels()) {
                liveCheck.setGpuProvenFalseActionLabels(0L);
            }
            GpuTlaCheckedFrontier.init(maxStates, encoded.roots.length,
                    encoded.heap.length + ir.constantHeap().length, ir, plan, semanticDescriptor);
            if (finiteDomain != null) {
                if (finiteDictionary != null) {
                    GPUCheckedKernel.finiteStateDomainConfigure(finiteDictionary.heap, finiteDictionary.roots,
                            finiteDictionary.starts);
                }
                System.out.println(finiteDomain.describe(finiteDictionary != null));
            }
            GpuTlaCheckedFrontier.configureSemanticChecks(tool, plan, null, liveCheck, ir, semanticDescriptor);
            GpuTlaCheckedFrontier.loadInitial(encoded, state, ir);
            GpuCheckedSemanticRuntime.activate();
        } catch (RuntimeException | UnsatisfiedLinkError failure) {
            GpuCheckedSemanticRuntime.fail("unified initialization failed: " + failure.getMessage());
            throw failure;
        }
    }

    public static void finishInitial() {
        if (initialStates == 0L || ir == null) {
            throw new IllegalStateException(
                    "checked-auto received no initial states");
        }
        GpuTlaCheckedFrontier.finishInitial();
        lastStats = GpuTlaCheckedFrontier.stats();
        checkStatus();
    }

    public static int step() {
        ensureReady();
        if (lastStats.length >= 3 && lastStats[2] == 0L) return 0;
        final long previousDepth = lastStats.length >= 4 ? lastStats[3] : -1L;
        try {
            final int frontier = GpuTlaCheckedFrontier.step(ir);
            lastStats = GpuTlaCheckedFrontier.stats();
            checkStatus();
            if (lastStats.length >= 4 && lastStats[3] <= previousDepth) {
                throw new IllegalStateException(
                        "checked-auto did not commit a BFS layer");
            }
            return frontier;
        } catch (RuntimeException | Error failure) {
            failActive(failure);
            throw failure;
        }
    }

    public static int drain() {
        ensureReady();
        try {
            final int frontier = GpuTlaCheckedFrontier.drain(ir);
            lastStats = GpuTlaCheckedFrontier.stats();
            checkStatus();
            return frontier;
        } catch (RuntimeException | Error failure) {
            failActive(failure);
            throw failure;
        }
    }

    private static void ensureReady() {
        GpuCheckedSemanticRuntime.requireNotFailed();
        if (ir == null || initialStates == 0L) {
            throw new IllegalStateException("checked-auto is not initialized");
        }
    }

    private static void checkStatus() {
        if (lastStats.length >= 5 && lastStats[4] != 0L) {
            final String message = "checked-auto frontier capacity exceeded ("
                    + GpuCheckedSemanticRuntime.describeStatus(1L) + ")";
            failActive(new IllegalStateException(message));
            throw new IllegalStateException(message);
        }
        if (lastStats.length >= 6 && lastStats[5] != 0L) {
            final long status = lastStats[5];
            final String message = "checked-auto GPU status error: "
                    + GpuCheckedSemanticRuntime.describeStatus(status);
            failActive(new IllegalStateException(message));
            throw new IllegalStateException(message);
        }
    }

    private static void failActive(final Throwable failure) {
        if (GpuCheckedSemanticRuntime.isActive()) {
            GpuCheckedSemanticRuntime.fail(failure.getMessage());
        }
        GpuTlaCheckedFrontier.abortLayer(failure);
    }

    public static long[] stats() {
        return lastStats.clone();
    }

    public static long[] transferStats() {
        return GpuTlaCheckedFrontier.transferStats();
    }

    public static String backendName() {
        return "CHECKED_AUTO_UNIFIED";
    }

    public static boolean usesGpuSemanticBackend() {
        return semanticDescriptor != null && semanticDescriptor.enabled();
    }

    public static String frontierMode() {
        return GpuTlaCheckedFrontier.frontierMode();
    }

    public static long initialStates() {
        return initialStates;
    }

    static int variableCount() {
        return variableCount;
    }
}
