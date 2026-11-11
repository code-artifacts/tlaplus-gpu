package tlc2.tool.liveness;

import static org.junit.Assert.*;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import tlc2.output.EC;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.FP64;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuCsrWideActionTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test public void boundariesPreserveIndependentHighBitsAndStuttering() throws Exception {
        tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
        final TLCState state = TLCState.Empty.createEmpty();
        for (int count : new int[] {63, 64, 65, 127, 128, 129, 156, 240, 513}) {
            final OrderOfSolution[] solutions = new OrderOfSolution[] {
                solution(31, -1), solution(count - 31, count - 32)
            };
            final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(solutions);
            final ByteBuffer packet = builder.build(null, new TLCState[] {state},
                    new int[] {17}, new long[] {999}, new int[] {0, 0},
                    new TLCState[] {state, state}, new int[] {17, 17}, new boolean[] {false, true});
            assertEquals(count <= 64 ? 2 : 4, packet.getLong(8));
            try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                    temporary.newFolder().toString(), builder.actionOffsets,
                    builder.stateOffsets, builder.tableauMasks)) {
                graph.append(packet, 0);
                final GpuOffHeapCsrGraph.DirectView view = graph.directView();
                for (int bit = 0; bit < count; bit++) {
                    assertEquals("ordinary bit " + bit, bit != count - 1,
                            (view.actionWord(1, 0, bit >>> 6) & (1L << (bit & 63))) != 0);
                    assertTrue("self bit " + bit,
                            (view.selfActionWord(1, bit >>> 6) & (1L << (bit & 63))) != 0);
                }
                if (count > 64) {
                    try { view.actionLabels(1, 0); fail("wide labels were silently truncated"); }
                    catch (IllegalStateException expected) { }
                    final int[] high = {count - 1};
                    final GpuCsrActionMask mask = new GpuCsrActionMask(high, 0, builder.actionWordCount);
                    assertFalse(mask.matches(view, 1, 0, false));
                    assertTrue(mask.matches(view, 1, 0, true));
                }
            }
        }
    }

    @Test public void highEaAndAeActionsDoNotAliasProvenFalseLowBits() throws Exception {
        tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
        final TLCState state = TLCState.Empty.createEmpty();
        for (boolean eventualAlways : new boolean[] {false, true}) {
            for (boolean truth : new boolean[] {false, true}) {
                final OrderOfSolution solution = solution(129, -1);
                solution.getCheckAction()[128] = new LNBool(truth);
                solution.setPems(new PossibleErrorModel[] {new PossibleErrorModel(
                        eventualAlways ? new int[0] : new int[] {128}, new int[0],
                        eventualAlways ? new int[] {128} : new int[0])});
                final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(new OrderOfSolution[] {solution});
                try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(temporary.newFolder().toString(),
                        builder.actionOffsets, builder.stateOffsets, builder.tableauMasks)) {
                    graph.append(builder.build(null, new TLCState[] {state}, new int[] {17},
                            new long[] {9}, new int[] {0}, new TLCState[] {state},
                            new int[] {17}, new boolean[] {true}), 0);
                    assertEquals(truth ? GpuDirectLiveCheck.Result.VIOLATION : GpuDirectLiveCheck.Result.NO_ERROR,
                            GpuDirectLiveCheck.check(graph, new OrderOfSolution[] {solution}, 1L));
                }
            }
        }
    }

    @Test public void completeWfSfTableauMatchesCpuWithWideLabels() throws Exception { compare(false); }
    @Test public void realTemporalViolationMatchesCpuWithWideLabels() throws Exception { compare(true); }

    @Test public void actualTlcModelAgreesWithCompactAndPaddedWideLabels() throws Exception {
        for (boolean violation : new boolean[] {false, true}) {
            compare(violation, true, false);
            compare(violation, true, true);
        }
    }

    @Test public void rejectsUnsupportedGpuPlacementWithoutChangingIt() throws Exception {
        tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
        final TLCState state = TLCState.Empty.createEmpty();
        final OrderOfSolution[] solutions = {solution(65, -1)};
        final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(solutions);
        final String scc = System.getProperty("tlc.gpu.checked.live.scc");
        final String trim = System.getProperty("tlc.gpu.checked.live.trim");
        try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(temporary.newFolder().toString(),
                builder.actionOffsets, builder.stateOffsets, builder.tableauMasks)) {
            graph.append(builder.build(null, new TLCState[] {state}, new int[] {17},
                    new long[] {9}, new int[] {0}, new TLCState[] {state},
                    new int[] {17}, new boolean[] {true}), 0);
            for (boolean gpuScc : new boolean[] {false, true}) {
                System.setProperty("tlc.gpu.checked.live.scc", gpuScc ? "gpu" : "cpu");
                System.setProperty("tlc.gpu.checked.live.trim", gpuScc ? "cpu" : "gpu");
                assertEquals(GpuDirectLiveCheck.Result.UNSUPPORTED, GpuDirectLiveCheck.check(graph, solutions));
                assertEquals(gpuScc ? "gpu" : "cpu", System.getProperty("tlc.gpu.checked.live.scc"));
                assertEquals(gpuScc ? "cpu" : "gpu", System.getProperty("tlc.gpu.checked.live.trim"));
            }
        } finally {
            if (scc == null) System.clearProperty("tlc.gpu.checked.live.scc"); else System.setProperty("tlc.gpu.checked.live.scc", scc);
            if (trim == null) System.clearProperty("tlc.gpu.checked.live.trim"); else System.setProperty("tlc.gpu.checked.live.trim", trim);
        }
    }

    @Test public void malformedWidthsAndTruncatedSectionsAreRejected() throws Exception {
        tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
        final TLCState state = TLCState.Empty.createEmpty();
        final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(new OrderOfSolution[] {solution(65, -1)});
        for (int corruption = 0; corruption < 3; corruption++) {
            final ByteBuffer packet = builder.build(null, new TLCState[] {state}, new int[] {17},
                    new long[] {9}, new int[] {0}, new TLCState[] {state}, new int[] {17}, new boolean[] {true});
            if (corruption == 0) packet.putLong(136, 1);
            if (corruption == 1) packet.putLong(9 * 8, packet.capacity() - 8);
            if (corruption == 2) packet.putLong(128, 129);
            try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(temporary.newFolder().toString(),
                    builder.actionOffsets, builder.stateOffsets, builder.tableauMasks)) {
                try { graph.append(packet, 0); fail("invalid CSR accepted"); }
                catch (IllegalArgumentException expected) { }
            }
        }
    }

    @Test public void compactAndWideLayoutsGiveEquivalentDecisions() throws Exception {
        tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
        final TLCState state = TLCState.Empty.createEmpty();
        for (boolean required : new boolean[] {false, true}) {
            for (int count : new int[] {1, 65, 129}) {
                final OrderOfSolution solution = solution(count, -1);
                solution.getCheckAction()[count - 1] = new LNBool(required);
                solution.setPems(new PossibleErrorModel[] {
                        new PossibleErrorModel(new int[0], new int[0], new int[] {count - 1})});
                final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(new OrderOfSolution[] {solution});
                try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(temporary.newFolder().toString(),
                        builder.actionOffsets, builder.stateOffsets, builder.tableauMasks)) {
                    graph.append(builder.build(null, new TLCState[] {state}, new int[] {17},
                            new long[] {9}, new int[] {0}, new TLCState[] {state},
                            new int[] {17}, new boolean[] {true}), 0);
                    assertEquals(required ? GpuDirectLiveCheck.Result.VIOLATION : GpuDirectLiveCheck.Result.NO_ERROR,
                            GpuDirectLiveCheck.check(graph, new OrderOfSolution[] {solution}));
                }
            }
        }
    }

    private void compare(final boolean violation) throws Exception {
        compare(violation, false, false);
    }

    private void compare(final boolean violation, final boolean compact, final boolean pad) throws Exception {
        final String userDir = ToolIO.getUserDir();
        final String trim = System.getProperty("tlc.gpu.checked.live.trim");
        final String scc = System.getProperty("tlc.gpu.checked.live.scc");
        // CPU LiveWorker retains this process-wide flag after a counterexample.
        // Each comparison models a fresh TLC invocation, including the CPU oracle.
        final java.lang.reflect.Field error = LiveWorker.class.getDeclaredField("errFoundByThread");
        error.setAccessible(true);
        final int previousError = error.getInt(null);
        error.setInt(null, -1);
        try {
            System.setProperty("tlc.gpu.checked.live.trim", "cpu");
            System.setProperty("tlc.gpu.checked.live.scc", "cpu");
            final Path directory = Paths.get("gpu_generic_tests").toAbsolutePath();
            ToolIO.setUserDir(directory.toString()); FP64.Init(80);
            String config = violation ? "GGpuWideActionsViolation" : "GGpuWideActions";
            if (compact) {
                final Path file = java.nio.file.Files.createTempFile(
                        temporary.getRoot().toPath(), "compact-", ".cfg");
                java.nio.file.Files.write(file, ("CONSTANTS LabelCount = 1 GoalValue = "
                        + (violation ? 2 : 1) + "\nSPECIFICATION Spec\nPROPERTY Goal\n")
                        .getBytes(java.nio.charset.StandardCharsets.UTF_8));
                config = file.toString().substring(0, file.toString().length() - 4);
            }
            final FastTool tool = new FastTool("", "GGpuWideActions",
                    config,
                    new SimpleFilenameToStream(new String[] {directory.toString()}), Tool.Mode.MC);
            final OrderOfSolution[] solutions = Liveness.processLiveness(tool);
            if (pad) {
                // Unreferenced predicates change the representation, not the property.
                final LiveExprNode[] original = solutions[0].getCheckAction();
                final LiveExprNode[] padded = java.util.Arrays.copyOf(original, 129);
                java.util.Arrays.fill(padded, original.length, padded.length, new LNBool(false));
                solutions[0].setCheckAction(padded);
            }
            final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(solutions);
            if (!compact || pad) assertTrue("fixture must exercise wide labels", builder.actionBitCount > 128);
            else assertEquals("fixture must exercise compact labels", 1, builder.actionWordCount);
            assertTrue("fixture must exercise multiple branches", solutions.length > 1);
            final TLCState first = tool.getInitStates().first();
            final TLCState second = tool.getNextStates(tool.getActions()[0], first).first();
            final TLCState[] states = {first, second};
            try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(temporary.newFolder().toString(),
                    builder.actionOffsets, builder.stateOffsets, builder.tableauMasks)) {
                final LiveCheck cpu = new LiveCheck(tool, solutions,
                        temporary.newFolder().toString(), new DummyBucketStatistics());
                try {
                    cpu.addInitState(tool, first, first.fingerPrint(tool));
                    for (int i = 0; i < 2; i++) {
                        final SetOfStates successors = new SetOfStates(2);
                        successors.put(states[1-i], tool); successors.put(states[i], tool);
                        cpu.addNextState(tool, states[i], states[i].fingerPrint(tool), successors);
                        graph.append(builder.build(tool, new TLCState[] {states[i]},
                                new int[] {17 + i}, new long[] {states[i].fingerPrint(tool)},
                                new int[] {0, 0}, new TLCState[] {states[1-i], states[i]},
                                new int[] {18 - i, 17 + i}, new boolean[] {false, true}), i);
                    }
                    assertEquals(violation ? EC.TLC_TEMPORAL_PROPERTY_VIOLATED : EC.NO_ERROR,
                            cpu.finalCheck(tool));
                    assertEquals(violation ? GpuDirectLiveCheck.Result.VIOLATION : GpuDirectLiveCheck.Result.NO_ERROR,
                            GpuDirectLiveCheck.check(graph, solutions));
                } finally { cpu.close(); }
            }
        } finally {
            error.setInt(null, previousError);
            ToolIO.setUserDir(userDir);
            if (trim == null) System.clearProperty("tlc.gpu.checked.live.trim"); else System.setProperty("tlc.gpu.checked.live.trim", trim);
            if (scc == null) System.clearProperty("tlc.gpu.checked.live.scc"); else System.setProperty("tlc.gpu.checked.live.scc", scc);
        }
    }

    private static OrderOfSolution solution(final int count, final int falseOrdinary) {
        final OrderOfSolution solution = new OrderOfSolution(new LNEven[0]);
        final LiveExprNode[] checks = new LiveExprNode[count];
        for (int i = 0; i < count; i++) {
            final boolean conditional = i == falseOrdinary;
            checks[i] = new LiveExprNode() {
                int calls;
                public int getLevel() { return 2; }
                public boolean containAction() { return true; }
                public boolean eval(ITool tool, TLCState s, TLCState t) { return !conditional || ++calls % 2 == 0; }
                public void toString(StringBuffer out, String padding) { out.append("probe"); }
                public boolean equals(LiveExprNode other) { return this == other; }
            };
        }
        solution.setCheckAction(checks); solution.setCheckState(new LiveExprNode[0]);
        solution.setPems(new PossibleErrorModel[] {new PossibleErrorModel(new int[0], new int[0], new int[0])});
        return solution;
    }
}
