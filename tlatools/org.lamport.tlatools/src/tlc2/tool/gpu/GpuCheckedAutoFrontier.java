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
    private static long initialStates;
    private static long[] lastStats = new long[12];
    private static FPSet fpSet;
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
        initialStates = 0L;
        lastStats = new long[12];
        fpSet = modelFPSet;
        liveCheck = modelLiveCheck;
    }

    public static void appendInitial(final TLCState state) {
        if (state == null) {
            throw new IllegalArgumentException("checked-auto initial state is null");
        }
        final CheckedValueEncoder.EncodedSemanticState encoded =
                CheckedValueEncoder.encodeSemanticState(state);
        if (initialStates == 0L) {
            ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, state, tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), liveCheck);
            GpuTlaCheckedFrontier.init(maxStates, encoded.roots.length,
                    encoded.heap.length + ir.constantHeap().length, ir, plan);
            GpuTlaCheckedFrontier.configureSemanticChecks(
                    tool, plan, fpSet, liveCheck, ir);
            GpuTlaCheckedFrontier.loadInitial(encoded, state);
        } else {
            GpuTlaCheckedFrontier.appendInitial(encoded, ir);
        }
        initialStates++;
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
        final long previousDepth = lastStats.length >= 4 ? lastStats[3] : -1L;
        final int frontier = GpuTlaCheckedFrontier.step(ir);
        lastStats = GpuTlaCheckedFrontier.stats();
        checkStatus();
        if (lastStats.length >= 4 && lastStats[3] <= previousDepth) {
            throw new IllegalStateException(
                    "checked-auto did not commit a BFS layer");
        }
        return frontier;
    }

    public static int drain() {
        ensureReady();
        final int frontier = GpuTlaCheckedFrontier.drain(ir);
        lastStats = GpuTlaCheckedFrontier.stats();
        checkStatus();
        return frontier;
    }

    private static void ensureReady() {
        if (ir == null || initialStates == 0L) {
            throw new IllegalStateException("checked-auto is not initialized");
        }
    }

    private static void checkStatus() {
        if (lastStats.length >= 5 && lastStats[4] != 0L) {
            throw new IllegalStateException(
                    "checked-auto frontier capacity exceeded");
        }
        if (lastStats.length >= 6 && lastStats[5] != 0L) {
            throw new IllegalStateException(
                    "checked-auto GPU status error: " + lastStats[5]);
        }
    }

    public static long[] stats() {
        return lastStats.clone();
    }

    public static long[] transferStats() {
        return GpuTlaCheckedFrontier.transferStats();
    }

    public static String backendName() {
        return "CHECKED_AUTO";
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
