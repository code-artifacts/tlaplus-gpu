package tlc2.tool.liveness;

import static org.junit.Assert.*;

import java.nio.ByteBuffer;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tlc2.tool.ITool;
import tlc2.tool.TLCState;

public class GpuHostCsrBuilderTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test public void retainsStableIdsAndParallelMasksEvenWhenFingerprintsCollide() throws Exception {
        final CountingExpr state = new CountingExpr(1, true);
        final CountingExpr action = new CountingExpr(2, false);
        final OrderOfSolution solution = new OrderOfSolution(new LNEven[0]);
        solution.setCheckState(new LiveExprNode[] { state });
        solution.setCheckAction(new LiveExprNode[] { action });
        solution.setPems(new PossibleErrorModel[] {
                new PossibleErrorModel(new int[0], new int[0], new int[0]) });
        final GpuHostCsrBuilder builder = new GpuHostCsrBuilder(new OrderOfSolution[] { solution });
        tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
        final TLCState s = TLCState.Empty.createEmpty();
        final ByteBuffer packet = builder.build(null, new TLCState[] { s, s },
                new int[] { 17, 23 }, new long[] { 99L, 99L },
                new int[] { 0, 0, 0, 1 }, new TLCState[] { s, s, s, s },
                new int[] { 23, 23, 17, 23 }, new boolean[] { false, false, true, true });
        assertEquals(2, state.calls);
        assertEquals(4, action.calls);
        try (GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                temporary.getRoot().getAbsolutePath(), builder.actionOffsets,
                builder.stateOffsets, builder.tableauMasks)) {
            graph.append(packet, 0);
            assertEquals(2, graph.sourceCount());
            assertEquals(2, graph.edgeCount());
            final GpuOffHeapCsrGraph.Chunk chunk = graph.chunks().get(0);
            assertEquals(17, chunk.sourceId(0));
            assertEquals(23, chunk.sourceId(1));
            assertEquals(23, chunk.targetId(0));
            assertEquals(23, chunk.targetId(1));
            assertNotEquals(chunk.actionLabels(0), chunk.actionLabels(1));
            assertNotNull(graph.source(17));
            assertNotNull(graph.source(23));
            final String previousTrim = System.getProperty("tlc.gpu.checked.live.gpu.trim");
            System.setProperty("tlc.gpu.checked.live.gpu.trim", "false");
            try {
                assertEquals(GpuDirectLiveCheck.Result.VIOLATION,
                        GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { solution }));
            } finally {
                if (previousTrim == null) System.clearProperty("tlc.gpu.checked.live.gpu.trim");
                else System.setProperty("tlc.gpu.checked.live.gpu.trim", previousTrim);
            }
        }
    }

    @Test public void rejectsMissingStutteringRatherThanCommittingAnIncompleteGraph() {
        final GpuHostCsrBuilder builder = empty();
        try {
            tlc2.tool.TLCStateMut.setVariables(new tla2sany.semantic.OpDeclNode[0]);
            final TLCState s = TLCState.Empty.createEmpty();
            builder.build(null, new TLCState[] { s }, new int[] { 11 }, new long[] { 1 },
                    new int[] { 0 }, new TLCState[] { s }, new int[] { 11 }, new boolean[] { false });
            fail("missing stuttering must not be silently repaired");
        } catch (IllegalStateException expected) {
            assertTrue(expected.getMessage().contains("stuttering"));
        }
    }

    @Test public void rejectsLabelOverflowWithoutTruncatingBits() {
        final OrderOfSolution solution = new OrderOfSolution(new LNEven[0]);
        solution.setCheckState(new LiveExprNode[65]);
        solution.setCheckAction(new LiveExprNode[0]);
        try {
            new GpuHostCsrBuilder(new OrderOfSolution[] { solution });
            fail("label overflow was truncated");
        } catch (UnsupportedOperationException expected) { }
    }

    private static GpuHostCsrBuilder empty() {
        final OrderOfSolution solution = new OrderOfSolution(new LNEven[0]);
        solution.setCheckState(new LiveExprNode[0]);
        solution.setCheckAction(new LiveExprNode[0]);
        return new GpuHostCsrBuilder(new OrderOfSolution[] { solution });
    }

    private static final class CountingExpr extends LiveExprNode {
        final int level;
        final boolean constant;
        int calls;
        CountingExpr(final int level, final boolean constant) { this.level = level; this.constant = constant; }
        public int getLevel() { return level; }
        public boolean containAction() { return level == 2; }
        public boolean eval(final ITool tool, final TLCState s, final TLCState t) {
            calls++;
            return constant || calls % 2 == 0;
        }
        public void toString(final StringBuffer sb, final String padding) { sb.append("CountingExpr"); }
        public boolean equals(final LiveExprNode other) { return this == other; }
    }
}
