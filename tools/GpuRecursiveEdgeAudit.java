package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.Context;
import tlc2.util.FP64;
import tlc2.value.impl.Value;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Observation-only hook for the existing full-state edge sidecar, never an execution policy. */
public final class GpuRecursiveEdgeAudit {
    private static FastTool tool;
    private static Map<String, TLCState> pendingSources;
    private static Map<String, Map<String, Integer>> remaining;
    private static Set<String> completed;
    private static final Map<Long, String> idViews = new HashMap<>();
    private static final Map<String, Long> viewIds = new HashMap<>();
    private static long cpuEdges, gpuEdges, stutteringEdges;

    private static String view(TLCState s) {
        Value v = (Value) tool.eval(tool.getViewSpec(), Context.Empty, s);
        v.deepNormalize();
        return GpuCurrentFrontierOracle.value(v);
    }

    private static void identity(TLCState s, long id) {
        if (id <= 0) throw new AssertionError("nonpositive stable ID");
        String v = view(s), old = idViews.putIfAbsent(id, v);
        if (old != null && !old.equals(v)) throw new AssertionError("ID changed VIEW");
        Long previous = viewIds.putIfAbsent(v, id);
        if (previous != null && previous.longValue() != id)
            throw new AssertionError("one VIEW has multiple stable IDs");
    }

    private static Map<String, Integer> expected(TLCState source) {
        Map<String, Integer> counts = new HashMap<>();
        for (Action action : tool.getActions()) {
            StateVec states = tool.getNextStates(action, source);
            for (int i = 0; i < states.size(); i++) {
                String key = GpuCurrentFrontierOracle.plain(states.elementAt(i));
                counts.merge(key, 1, Integer::sum);
                cpuEdges++;
            }
        }
        return counts;
    }

    public static void observe(TLCState source, long sourceId, TLCState target,
            long targetId, long fingerprint, boolean stuttering) {
        identity(source, sourceId); identity(target, targetId);
        Value value = (Value) tool.eval(tool.getViewSpec(), Context.Empty, target);
        value.deepNormalize();
        if (value.fingerPrint(FP64.New()) != fingerprint)
            throw new AssertionError("GPU VIEW fingerprint differs from CPU");
        String sourceKey = GpuCurrentFrontierOracle.plain(source);
        if (!pendingSources.containsKey(sourceKey))
            throw new AssertionError("edge source is outside the committed frontier");
        if (stuttering) {
            stutteringEdges++;
            if (sourceId != targetId || !sourceKey.equals(GpuCurrentFrontierOracle.plain(target)))
                throw new AssertionError("synthetic stuttering changed state or identity");
            return;
        }
        if (completed.contains(sourceKey)) throw new AssertionError("extra GPU successor");
        Map<String, Integer> candidates = remaining.get(sourceKey);
        if (candidates == null) {
            candidates = expected(source);
            remaining.put(sourceKey, candidates);
        }
        String targetKey = GpuCurrentFrontierOracle.plain(target);
        Integer count = candidates.get(targetKey);
        if (count == null) throw new AssertionError("GPU full successor is not a CPU successor");
        if (count == 1) candidates.remove(targetKey); else candidates.put(targetKey, count - 1);
        gpuEdges++;
        if (candidates.isEmpty()) {
            remaining.remove(sourceKey); completed.add(sourceKey);
        }
    }

    public static void main(String[] args) throws Exception {
        Path model = Paths.get(args[0]);
        ToolIO.setUserDir(model.toString()); FP64.Init(80);
        tool = new FastTool("", args[1], args[2],
                new SimpleFilenameToStream(new String[]{model.toString()}), Tool.Mode.MC);
        if (tool.hasSymmetry() || tool.getViewSpec() == null || !tool.livenessIsTrue())
            throw new IllegalArgumentException("audit supports nonsymmetric VIEW without temporal properties");
        StateVec init = tool.getInitStates();
        GpuCheckedAutoFrontier.init(131072, init.first().getVars().length, tool,
                GpuCheckedExecutionPlan.select(tool, init.size(), tool.getModelConfig().getCheckDeadlock(), false), null, null);
        for (int i = 0; i < init.size(); i++) GpuCheckedAutoFrontier.appendInitial(init.elementAt(i));
        GpuCheckedAutoFrontier.finishInitial();
        int depth = 0;
        while (GpuCheckedAutoFrontier.stats()[2] > 0) {
            List<TLCState> current = GpuRecursiveFrontierOracle.frontier(init.first(), depth);
            pendingSources = new HashMap<>(); remaining = new HashMap<>(); completed = new HashSet<>();
            for (TLCState s : current) {
                if (pendingSources.put(GpuCurrentFrontierOracle.plain(s), s) != null)
                    throw new AssertionError("duplicate full frontier source");
            }
            GpuCheckedAutoFrontier.step();
            if (!remaining.isEmpty()) throw new AssertionError("GPU is missing CPU successors");
            for (Map.Entry<String, TLCState> entry : pendingSources.entrySet()) {
                if (!completed.contains(entry.getKey()) && !expected(entry.getValue()).isEmpty())
                    throw new AssertionError("source has no GPU edges but CPU has successors");
            }
            System.out.printf("RECURSION_EDGE_AUDIT depth=%d sources=%d cpu_edges=%d gpu_edges=%d ids=%d stuttering=%d exact_full_successors=true%n",
                    ++depth, current.size(), cpuEdges, gpuEdges, idViews.size(), stutteringEdges);
        }
        long distinct = GpuCheckedAutoFrontier.stats()[1];
        if (distinct != idViews.size() || idViews.size() != viewIds.size())
            throw new AssertionError("stable ID mapping does not cover all visited states");
        for (long id = 1; id <= distinct; id++)
            if (!idViews.containsKey(id)) throw new AssertionError("stable ID gap");
        System.out.printf("RECURSION_EDGE_AUDIT_COMPLETE depth=%d distinct=%d cpu_edges=%d gpu_edges=%d stuttering=%d stable_id_bijection=true%n",
                depth, distinct, cpuEdges, gpuEdges, stutteringEdges);
        System.exit(0);
    }
}
