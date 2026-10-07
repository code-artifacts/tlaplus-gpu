package tlc2.tool.liveness;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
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

public class GpuCsrCoffeeCanIntegrationTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test public void checksActualTlcTableauxWithoutMaterializingDiskGraphs() throws Exception {
        final String[] settings = { "tlc.gpu.checked.live.gpu.trim",
            "tlc.gpu.checked.live.direct", "tlc.gpu.checked.csr.file.grow.bytes" };
        final String[] old = new String[settings.length];
        final String oldUserDir = ToolIO.getUserDir();
        for (int i = 0; i < settings.length; i++) old[i] = System.getProperty(settings[i]);
        System.setProperty(settings[0], "false");
        System.setProperty(settings[1], "true");
        System.setProperty(settings[2], "1048576");
        try {
            runCoffeeCan();
        } finally {
            ToolIO.setUserDir(oldUserDir);
            for (int i = 0; i < settings.length; i++) {
                if (old[i] == null) System.clearProperty(settings[i]);
                else System.setProperty(settings[i], old[i]);
            }
        }
    }

    private void runCoffeeCan() throws Exception {
        Path repository = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        while (repository != null && !Files.isDirectory(repository.resolve("experiment/simple"))) {
            repository = repository.getParent();
        }
        assertNotNull(repository);
        final Path probes = repository.resolve("gpu_support_probes");
        ToolIO.setUserDir(probes.toString());
        FP64.Init(80);
        final FastTool tool = new FastTool("", "CoffeeCan", "CoffeeCanChecked",
                new SimpleFilenameToStream(new String[] {
                    repository.resolve("experiment/simple/CoffeeCan").toString(),
                    probes.toString(), repository.toString()
                }), Tool.Mode.MC);
        final StateVec initial = tool.getInitStates();
        assertEquals(560, initial.size());
        final LiveCheck standard = new LiveCheck(tool,
                temporary.newFolder("standard").toString(), new DummyBucketStatistics());
        final LiveCheck direct = new LiveCheck(tool,
                temporary.newFolder("direct").toString(), new DummyBucketStatistics());
        try {
            assertEquals(5, direct.getNumChecker());
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, initial.first(), tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), direct);
            assertTrue(ir.hasGpuLivenessStateLabels());
            final int[] actionOffsets = ir.livenessCheckerActionOffsets();
            final int[] stateOffsets = ir.livenessCheckerStateOffsets();
            final long[][] tableauMasks = ir.livenessTableauNodeMasks();
            final int count = initial.size();
            final long[] fingerprints = new long[count], labels = new long[count], self = new long[count];
            final int[] ids = new int[count], offsets = new int[count + 1];
            final byte[] presence = new byte[count];
            final Map<Long, Integer> byFingerprint = new HashMap<Long, Integer>();
            for (int i = 0; i < count; i++) {
                final TLCState state = initial.elementAt(i);
                fingerprints[i] = state.fingerPrint(tool);
                ids[i] = i * 17 + 3;
                presence[i] = 1;
                byFingerprint.put(fingerprints[i], ids[i]);
                standard.addInitState(tool, state, fingerprints[i]);
            }
            final List<Integer> targets = new ArrayList<Integer>();
            final List<Long> actions = new ArrayList<Long>();
            for (int i = 0; i < count; i++) {
                final TLCState source = initial.elementAt(i);
                final SetOfStates successors = new SetOfStates(8);
                final Map<Integer, TLCState> unique = new LinkedHashMap<Integer, TLCState>();
                for (Action action : tool.getActions()) {
                    final StateVec generated = tool.getNextStates(action, source);
                    for (int j = 0; j < generated.size(); j++) {
                        final TLCState target = generated.elementAt(j);
                        final Integer id = byFingerprint.get(target.fingerPrint(tool));
                        assertNotNull("successor outside CoffeeCan's initial state universe", id);
                        unique.put(id, target);
                        successors.put(target, tool);
                    }
                }
                successors.put(source, tool);
                standard.addNextState(tool, source, fingerprints[i], successors);
                for (int checker = 0; checker < direct.getNumChecker(); checker++) {
                    final OrderOfSolution solution = direct.getChecker(checker).getSolution();
                    final boolean[] stateChecks = solution.checkState(tool, source);
                    for (int bit = 0; bit < stateChecks.length; bit++) {
                        if (stateChecks[bit]) labels[i] |= 1L << (stateOffsets[checker] + bit);
                    }
                    for (int q = 0; q < tableauMasks[checker].length; q++) {
                        if (solution.getTableau().getNode(q).isConsistent(source, tool)) {
                            labels[i] |= tableauMasks[checker][q];
                        }
                    }
                    self[i] |= actionLabels(solution, tool, source, source, actionOffsets[checker]);
                }
                for (Map.Entry<Integer, TLCState> edge : unique.entrySet()) {
                    if (edge.getKey().intValue() == ids[i]) continue;
                    long mask = 0L;
                    for (int checker = 0; checker < direct.getNumChecker(); checker++) {
                        mask |= actionLabels(direct.getChecker(checker).getSolution(),
                                tool, source, edge.getValue(), actionOffsets[checker]);
                    }
                    targets.add(edge.getKey());
                    actions.add(mask);
                }
                offsets[i + 1] = targets.size();
            }
            final int[] targetIds = targets.stream().mapToInt(Integer::intValue).toArray();
            final long[] actionMasks = actions.stream().mapToLong(Long::longValue).toArray();
            direct.addNextGpuCsr(GpuOffHeapCsrGraphTest.packet(fingerprints, ids, labels,
                    self, presence, offsets, targetIds, actionMasks), 0,
                    actionOffsets, stateOffsets, tableauMasks);
            assertEquals(EC.NO_ERROR, standard.finalCheck(tool));
            assertEquals(EC.NO_ERROR, direct.finalCheck(tool));
            assertEquals(EC.NO_ERROR, direct.finalCheck(tool));
            for (int checker = 0; checker < direct.getNumChecker(); checker++) {
                assertEquals("direct CSR checking must not materialize a DiskGraph", 0L,
                        direct.getChecker(checker).getDiskGraph().size());
            }
        } finally {
            direct.close();
            standard.close();
        }
    }

    private static long actionLabels(final OrderOfSolution solution, final FastTool tool,
            final TLCState source, final TLCState target, final int offset) {
        final boolean[] labels = solution.checkAction(tool, source, target);
        long result = 0L;
        for (int bit = 0; bit < labels.length; bit++) {
            if (labels[bit]) result |= 1L << (offset + bit);
        }
        return result;
    }
}
