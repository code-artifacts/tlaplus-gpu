package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import org.junit.Assume;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/** Small semantic oracles for the actual GPU product/SCC/witness kernels. */
public class GpuCheckedSemanticLivenessDeviceTest {
    @Before
    public void requireDevice() {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.device=true",
                Boolean.getBoolean("tlc.gpu.checked.test.device"));
        GpuCheckedSemanticRuntime.reset();
        GpuCheckedNativeBackend.select(true);
    }

    @After
    public void resetBackend() {
        GpuCheckedSemanticRuntime.reset();
        GpuCheckedNativeBackend.select(false);
    }

    @Test
    public void parallelCanonicalEdgesCannotCombineEventualAlwaysLabels() {
        final int[] witness = run(new int[][] { { 0, 0 } }, new long[][] { { 1, 2 } },
                new boolean[] { true }, new long[] { 0 }, new boolean[] { false },
                new long[] { 0 }, 3, 0, 0, new int[] { 0, 1 },
                new int[] { 0 }, new long[] { 0 }, new long[] { 0 }, 0);
        assertEquals(0, witness[0]);
    }

    @Test
    public void parallelSelfActionsCanSatisfyDifferentRecurrentObligations() {
        final int[] witness = run(new int[][] { { 0, 0 } }, new long[][] { { 1, 2 } },
                new boolean[] { true }, new long[] { 0 }, new boolean[] { false },
                new long[] { 0 }, 0, 3, 0, new int[] { 0, 1 },
                new int[] { 0 }, new long[] { 0 }, new long[] { 0 }, 0);
        assertEquals(1, witness[0]);
        assertTrue(witness[2] >= 3);
        for (int index = 4; index < witness.length; index++) assertEquals(1, witness[index]);
    }

    @Test
    public void unreachableAcceptingComponentIsIgnored() {
        final int[] witness = run(new int[][] { {}, {} }, new long[][] { {}, {} },
                new boolean[] { true, false }, new long[] { 0, 1 },
                new boolean[] { false, true }, new long[] { 0, 0 },
                1, 0, 0, new int[] { 0, 1 }, new int[] { 0 },
                new long[] { 0 }, new long[] { 0 }, 0);
        assertEquals(0, witness[0]);
    }

    @Test
    public void prefixMayViolateAnEventualAlwaysPredicate() {
        final int[] witness = run(new int[][] { { 1 }, {} }, new long[][] { { 0 }, {} },
                new boolean[] { true, false }, new long[] { 0, 1 },
                new boolean[] { false, true }, new long[] { 0, 0 },
                1, 0, 0, new int[] { 0, 1 }, new int[] { 0 },
                new long[] { 0 }, new long[] { 0 }, 0);
        assertEquals(1, witness[0]);
        assertEquals(1, witness[4]);
        assertEquals(2, witness[4 + witness[1] - 1]);
    }

    @Test
    public void tableauPromiseCycleSurvivesConservativeGpuTrim() {
        final int[] witness = run(new int[][] { {} }, new long[][] { {} },
                new boolean[] { true }, new long[] { 0 }, new boolean[] { true },
                new long[] { 3 }, 0, 0, 0, new int[] { 0, 1, 2 },
                new int[] { 1, 0 }, new long[] { 1, 2 }, new long[] { 1, 2 }, 3);
        assertEquals(1, witness[0]);
        assertTrue(witness[2] >= 3);
    }

    private static int[] run(final int[][] targets, final long[][] actions,
            final boolean[] initial, final long[] self, final boolean[] selfPresence,
            final long[] states, final long ea, final long aa, final long as,
            final int[] tableauOffsets, final int[] tableauTargets,
            final long[] consistency, final long[] promises, final long allPromises) {
        int edges = 0;
        for (int[] row : targets) edges += row.length;
        final ByteBuffer rows = ByteBuffer.allocateDirect(targets.length * 32)
                .order(ByteOrder.nativeOrder());
        final ByteBuffer edgeData = ByteBuffer.allocateDirect(Math.max(16, edges * 16))
                .order(ByteOrder.nativeOrder());
        int cursor = 0;
        for (int vertex = 0; vertex < targets.length; vertex++) {
            rows.putInt(vertex * 32, cursor);
            rows.putInt(vertex * 32 + 4, cursor + targets[vertex].length);
            rows.putLong(vertex * 32 + 8, states[vertex]);
            rows.putLong(vertex * 32 + 16, self[vertex]);
            rows.putInt(vertex * 32 + 24, selfPresence[vertex] ? 1 : 0);
            rows.putInt(vertex * 32 + 28, initial[vertex] ? 1 : 0);
            for (int edge = 0; edge < targets[vertex].length; edge++) {
                edgeData.putInt(cursor * 16, targets[vertex][edge]);
                edgeData.putLong(cursor * 16 + 8, actions[vertex][edge]);
                cursor++;
            }
        }
        try (GpuCsrCycleFilter filter = GpuCsrCycleFilter.open(targets.length, edges)) {
            assertNotNull("GPU workspace must initialize", filter);
            filter.uploadRows(0, targets.length, rows);
            if (edges > 0) filter.uploadEdges(0, edges, edgeData);
            filter.finishUpload();
            final int[] witness = filter.acceptingCycle(1, tableauOffsets,
                    tableauTargets, consistency, promises, allPromises, ea, aa, as, 128);
            assertNotNull("GPU SCC must complete without CPU fallback", witness);
            return witness;
        }
    }
}
