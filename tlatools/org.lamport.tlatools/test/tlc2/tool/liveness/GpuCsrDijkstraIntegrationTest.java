package tlc2.tool.liveness;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tlc2.output.EC;
import tlc2.tool.Action;
import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.gpu.GpuCheckedTlaSuccessorCompiler;
import tlc2.tool.gpu.GpuCheckedTlaSuccessorIR;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.FP64;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuCsrDijkstraIntegrationTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test public void checksPerProcessFairnessWithoutMaterializingDiskGraphs() throws Exception {
        final String[] settings = { "tlc.gpu.checked.live.gpu.trim",
            "tlc.gpu.checked.live.direct", "tlc.gpu.checked.csr.file.grow.bytes" };
        final String[] old = new String[settings.length];
        final String oldUserDir = ToolIO.getUserDir();
        for (int i = 0; i < settings.length; i++) old[i] = System.getProperty(settings[i]);
        System.setProperty(settings[0], "false");
        System.setProperty(settings[1], "true");
        System.setProperty(settings[2], "1048576");
        try {
            checkDijkstra();
        } finally {
            ToolIO.setUserDir(oldUserDir);
            for (int i = 0; i < settings.length; i++) {
                if (old[i] == null) System.clearProperty(settings[i]);
                else System.setProperty(settings[i], old[i]);
            }
        }
    }

    private void checkDijkstra() throws Exception {
        Path repository = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        while (repository != null && !Files.isDirectory(repository.resolve("experiment/simple"))) {
            repository = repository.getParent();
        }
        assertNotNull(repository);
        final Path probes = repository.resolve("gpu_support_probes");
        ToolIO.setUserDir(probes.toString());
        FP64.Init(80);
        final FastTool tool = new FastTool("", "MC", "DijkstraChecked",
                new SimpleFilenameToStream(new String[] {
                    repository.resolve("experiment/simple/Dijkstra").toString(),
                    probes.toString(), repository.toString()
                }), Tool.Mode.MC);
        final StateVec initial = tool.getInitStates();
        assertEquals(2, initial.size());
        final LiveCheck standard = new LiveCheck(tool,
                temporary.newFolder("standard").toString(), new DummyBucketStatistics());
        final LiveCheck direct = new LiveCheck(tool,
                temporary.newFolder("direct").toString(), new DummyBucketStatistics());
        try {
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, initial.first(), tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), direct);
            assertTrue(ir.supportsCompactLiveness());
            assertEquals(4, Long.bitCount(ir.livenessWeakFairMask()));
            final int[] actionOffsets = ir.livenessCheckerActionOffsets();
            final int[] stateOffsets = ir.livenessCheckerStateOffsets();
            final long[][] tableauMasks = ir.livenessTableauNodeMasks();
            final List<LNAction> rawLabels = new ArrayList<LNAction>();
            for (int checker = 0; checker < direct.getNumChecker(); checker++) {
                for (LiveExprNode label : direct.getChecker(checker).getSolution().getCheckAction()) {
                    final GpuActionLabelDescriptor descriptor = GpuActionLabelDescriptor.classify(label);
                    assertNotNull(descriptor);
                    assertEquals(GpuActionLabelDescriptor.Kind.WEAK_FAIR, descriptor.kind());
                    rawLabels.add(new LNAction(descriptor.body(), descriptor.context(),
                            descriptor.subscript(), descriptor.isBoxAction()));
                }
            }

            final List<TLCState> states = new ArrayList<TLCState>();
            final Map<Long, Integer> ids = new HashMap<Long, Integer>();
            for (int i = 0; i < initial.size(); i++) {
                final TLCState state = initial.elementAt(i);
                final long fp = state.fingerPrint(tool);
                ids.put(fp, states.size());
                states.add(state);
                standard.addInitState(tool, state, fp);
            }
            final List<Long> stateMasks = new ArrayList<Long>();
            final List<Long> selfMasks = new ArrayList<Long>();
            final List<Long> enabledMasks = new ArrayList<Long>();
            final List<Integer> offsets = new ArrayList<Integer>();
            final List<Integer> targets = new ArrayList<Integer>();
            final List<Long> actions = new ArrayList<Long>();
            offsets.add(0);
            long disabled = 0L, enabled = 0L;
            for (int sourceId = 0; sourceId < states.size(); sourceId++) {
                assertTrue("the reference model must remain small", states.size() < 100000);
                final TLCState source = states.get(sourceId);
                final SetOfStates successors = new SetOfStates(8);
                final Map<Integer, TLCState> unique = new LinkedHashMap<Integer, TLCState>();
                for (Action action : tool.getActions()) {
                    final StateVec generated = tool.getNextStates(action, source);
                    for (int j = 0; j < generated.size(); j++) {
                        final TLCState target = generated.elementAt(j);
                        final long fp = target.fingerPrint(tool);
                        Integer id = ids.get(fp);
                        if (id == null) {
                            id = states.size();
                            ids.put(fp, id);
                            states.add(target);
                        }
                        unique.put(id, target);
                        successors.put(target, tool);
                    }
                }
                successors.put(source, tool);
                standard.addNextState(tool, source, source.fingerPrint(tool), successors);

                long enabledMask = 0L;
                for (TLCState target : unique.values()) enabledMask |= rawMask(rawLabels, tool, source, target);
                enabled |= enabledMask;
                disabled |= ir.livenessWeakFairMask() & ~enabledMask;
                enabledMasks.add(enabledMask);
                final long selfMask = rawMask(rawLabels, tool, source, source)
                        | (ir.livenessWeakFairMask() & ~enabledMask);
                assertEquals(referenceMask(direct, tool, source, source, actionOffsets), selfMask);
                selfMasks.add(selfMask);
                for (Map.Entry<Integer, TLCState> edge : unique.entrySet()) {
                    if (edge.getKey().intValue() == sourceId) continue;
                    final long mask = rawMask(rawLabels, tool, source, edge.getValue())
                            | (ir.livenessWeakFairMask() & ~enabledMask);
                    assertEquals("edge-derived enabled/taken labels must match TLC ENABLED",
                            referenceMask(direct, tool, source, edge.getValue(), actionOffsets), mask);
                    targets.add(edge.getKey());
                    actions.add(mask);
                }
                offsets.add(targets.size());

                long stateMask = 0L;
                for (int checker = 0; checker < direct.getNumChecker(); checker++) {
                    final OrderOfSolution solution = direct.getChecker(checker).getSolution();
                    final boolean[] labels = solution.checkState(tool, source);
                    for (int bit = 0; bit < labels.length; bit++) {
                        if (labels[bit]) stateMask |= 1L << (stateOffsets[checker] + bit);
                    }
                    for (int q = 0; q < tableauMasks[checker].length; q++) {
                        if (solution.getTableau().getNode(q).isConsistent(source, tool)) {
                            stateMask |= tableauMasks[checker][q];
                        }
                    }
                }
                stateMasks.add(stateMask);
            }
            assertEquals("exercise enabled and disabled states for every fairness bit",
                    ir.livenessWeakFairMask(), enabled & disabled);
            final int count = states.size();
            final long[] fingerprints = new long[count];
            final int[] stableIds = new int[count];
            final byte[] presence = new byte[count];
            for (int i = 0; i < count; i++) {
                fingerprints[i] = states.get(i).fingerPrint(tool);
                stableIds[i] = i + 1;
                presence[i] = 1;
            }
            final int[] targetIds = ints(targets);
            for (int i = 0; i < targetIds.length; i++) targetIds[i]++;
            final long[] stateLabels = longs(stateMasks), selfLabels = longs(selfMasks);
            final long[] actionLabels = longs(actions), fairnessEnabled = longs(enabledMasks);
            final int[] edgeOffsets = ints(offsets);
            // Only depth-zero sources are initial roots in the shared CSR.
            final int[] boundaries = { 0, initial.size(), count };
            for (int batch = 0; batch < boundaries.length - 1; batch++) {
                final int first = boundaries[batch], limit = boundaries[batch + 1];
                final int firstEdge = edgeOffsets[first], limitEdge = edgeOffsets[limit];
                final int[] localOffsets = Arrays.copyOfRange(edgeOffsets, first, limit + 1);
                for (int i = 0; i < localOffsets.length; i++) localOffsets[i] -= firstEdge;
                direct.addNextGpuCsr(GpuOffHeapCsrGraphTest.packet(
                        Arrays.copyOfRange(fingerprints, first, limit),
                        Arrays.copyOfRange(stableIds, first, limit),
                        Arrays.copyOfRange(stateLabels, first, limit),
                        Arrays.copyOfRange(selfLabels, first, limit),
                        Arrays.copyOfRange(presence, first, limit), localOffsets,
                        Arrays.copyOfRange(targetIds, firstEdge, limitEdge),
                        Arrays.copyOfRange(actionLabels, firstEdge, limitEdge),
                        Arrays.copyOfRange(fairnessEnabled, first, limit)), batch,
                        actionOffsets, stateOffsets, tableauMasks);
            }
            assertEquals(EC.NO_ERROR, standard.finalCheck(tool));
            assertEquals(EC.NO_ERROR, direct.finalCheck(tool));
            for (int checker = 0; checker < direct.getNumChecker(); checker++) {
                assertEquals("compact Dijkstra checking must not materialize a DiskGraph", 0L,
                        direct.getChecker(checker).getDiskGraph().size());
            }
        } finally {
            direct.close();
            standard.close();
        }
    }

    private static long rawMask(final List<LNAction> labels, final FastTool tool,
            final TLCState source, final TLCState target) {
        long mask = 0L;
        for (int bit = 0; bit < labels.size(); bit++) {
            if (labels.get(bit).eval(tool, source, target)) mask |= 1L << bit;
        }
        return mask;
    }

    private static long referenceMask(final LiveCheck live, final FastTool tool,
            final TLCState source, final TLCState target, final int[] offsets) {
        long mask = 0L;
        for (int checker = 0; checker < live.getNumChecker(); checker++) {
            final boolean[] labels = live.getChecker(checker).getSolution().checkAction(tool, source, target);
            for (int bit = 0; bit < labels.length; bit++) {
                if (labels[bit]) mask |= 1L << (offsets[checker] + bit);
            }
        }
        return mask;
    }

    private static int[] ints(final List<Integer> values) {
        return values.stream().mapToInt(Integer::intValue).toArray();
    }

    private static long[] longs(final List<Long> values) {
        return values.stream().mapToLong(Long::longValue).toArray();
    }
}
