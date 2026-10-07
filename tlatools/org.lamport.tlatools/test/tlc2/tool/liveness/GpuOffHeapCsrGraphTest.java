package tlc2.tool.liveness;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class GpuOffHeapCsrGraphTest {
    private static final long MAGIC = 0x4750554353523031L;
    private static final int HEADER_WORDS = 16;

    @Rule
    public final TemporaryFolder temporary = new TemporaryFolder();

    @Test
    public void appendsAndIndexesOneSharedCsrTopology() throws Exception {
        final GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                temporary.getRoot().getAbsolutePath(),
                new int[] { 0, 2 }, new int[] { 0, 1 },
                new long[][] { { 1L, 0L } });
        try {
            graph.append(packet(
                    new long[] { 101L, 102L },
                    new int[] { 11, 42 },
                    new long[] { 1L, 0L },
                    new long[] { 2L, 4L },
                    new byte[] { 1, 1 },
                    new int[] { 0, 2, 3 },
                    new int[] { 42, 11, 42 },
                    new long[] { 1L, 2L, 3L }), 7);

            assertEquals(2L, graph.sourceCount());
            assertEquals(3L, graph.edgeCount());
            assertEquals(1, graph.chunks().size());
            final GpuOffHeapCsrGraph.Chunk chunk = graph.chunks().get(0);
            assertEquals(7, chunk.depth());
            assertEquals(0, chunk.edgeOffset(0));
            assertEquals(2, chunk.edgeOffset(1));
            assertEquals(3, chunk.edgeOffset(2));
            assertEquals(3L, chunk.actionLabels(2));
            assertEquals(42, chunk.targetId(0));

            final GpuOffHeapCsrGraph.SourceRef source = graph.source(42);
            assertNotNull(source);
            assertEquals(1, source.ordinal);
            assertEquals(102L,
                    source.chunk.sourceFingerprint(source.ordinal));
        } finally {
            graph.close();
        }
    }

    @Test(expected = IllegalStateException.class)
    public void rejectsAStableSourceIdAppearingTwice() throws Exception {
        final GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                temporary.getRoot().getAbsolutePath(),
                new int[] { 0, 0 }, new int[] { 0, 0 },
                new long[][] { new long[0] });
        try {
            final ByteBuffer packet = packet(
                    new long[] { 101L }, new int[] { 11 },
                    new long[] { 0L }, new long[] { 0L }, new byte[] { 0 },
                    new int[] { 0, 1 }, new int[] { 11 },
                    new long[] { 0L });
            graph.append(packet, 0);
            graph.append(packet, 1);
        } finally {
            graph.close();
        }
    }

    @Test
    public void retainsImplicitSelfLoopWhenOrdinaryEdgesAreEmpty() throws Exception {
        final GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                temporary.getRoot().getAbsolutePath(),
                new int[] { 0 }, new int[] { 0 },
                new long[][] { { 1L } });
        try {
            graph.append(packet(
                    new long[] { 201L, 202L, 203L },
                    new int[] { 11, 42, 102 },
                    new long[] { 1L, 0L, 0L },
                    new long[] { 8L, 0L, 0L },
                    new byte[] { 1, 0, 0 },
                    new int[] { 0, 1, 1, 1 },
                    new int[] { 42 },
                    new long[] { 4L }), 3);

            final GpuOffHeapCsrGraph.DirectView view = graph.directView();
            assertNotNull(view);
            assertEquals(3, view.vertexCount());
            assertEquals(2, view.targetId(1, 0));
            assertEquals(1, view.edgeFirst(2));
            assertEquals(1, view.edgeLimit(2));
            assertEquals(1, view.edgeFirst(3));
            assertEquals(1, view.edgeLimit(3));
            assertEquals(8L, view.selfActionLabels(1));
            if (!view.hasSelfLoop(1)) {
                throw new AssertionError("expected implicit self loop");
            }
        } finally {
            graph.close();
        }
    }

    @Test
    public void readsV3FairnessEnabledMaskWithoutChangingV2Layout() throws Exception {
        final GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                temporary.getRoot().getAbsolutePath(),
                new int[] { 0, 1 }, new int[] { 0, 1 },
                new long[][] { new long[0] });
        try {
            graph.append(packet(
                    new long[] { 301L, 302L },
                    new int[] { 17, 23 },
                    new long[] { 0L, 0L },
                    new long[] { 0L, 0L },
                    new byte[] { 0, 0 },
                    new int[] { 0, 1, 1 },
                    new int[] { 23 },
                    new long[] { 5L },
                    new long[] { 3L, 1L }), 0);

            final GpuOffHeapCsrGraph.Chunk chunk = graph.chunks().get(0);
            assertEquals(3L, chunk.sourceFairnessEnabledMask(0));
            assertEquals(1L, chunk.sourceFairnessEnabledMask(1));
            assertEquals(3L, graph.directView().fairnessEnabledLabels(1));
        } finally {
            graph.close();
        }
    }

    static ByteBuffer packet(final long[] sourceFingerprints,
            final int[] sourceIds, final long[] sourceLabels,
            final long[] sourceSelfActionMasks,
            final byte[] sourceSelfLoopPresence, final int[] edgeOffsets,
            final int[] targetIds, final long[] actionLabels) {
        return packet(sourceFingerprints, sourceIds, sourceLabels,
                sourceSelfActionMasks, sourceSelfLoopPresence, edgeOffsets,
                targetIds, actionLabels, null);
    }

    static ByteBuffer packet(final long[] sourceFingerprints,
            final int[] sourceIds, final long[] sourceLabels,
            final long[] sourceSelfActionMasks,
            final byte[] sourceSelfLoopPresence, final int[] edgeOffsets,
            final int[] targetIds, final long[] actionLabels,
            final long[] sourceFairnessMasks) {
        final int sources = sourceIds.length;
        final int edges = targetIds.length;
        if (sourceFingerprints.length != sources
                || sourceLabels.length != sources
                || sourceSelfActionMasks.length != sources
                || sourceSelfLoopPresence.length != sources
                || edgeOffsets.length != sources + 1
                || actionLabels.length != edges
                || edgeOffsets[sources] != edges
                || (sourceFairnessMasks != null
                        && sourceFairnessMasks.length != sources)) {
            throw new IllegalArgumentException("mismatched CSR test packet");
        }
        final long version = sourceFairnessMasks == null ? 2L : 3L;
        int offset = HEADER_WORDS * Long.BYTES;
        final int sourceFingerprintsOffset = align(offset, Long.BYTES);
        offset = sourceFingerprintsOffset + sources * Long.BYTES;
        final int sourceIdsOffset = align(offset, Integer.BYTES);
        offset = sourceIdsOffset + sources * Integer.BYTES;
        final int sourceLabelsOffset = align(offset, Long.BYTES);
        offset = sourceLabelsOffset + sources * Long.BYTES;
        final int sourceSelfActionMasksOffset = align(offset, Long.BYTES);
        offset = sourceSelfActionMasksOffset + sources * Long.BYTES;
        final int sourceSelfLoopPresenceOffset = align(offset, 1);
        offset = sourceSelfLoopPresenceOffset + sources;
        final int sourceFairnessOffset = sourceFairnessMasks == null ? 0
                : align(offset, Long.BYTES);
        if (sourceFairnessMasks != null) {
            offset = sourceFairnessOffset + sources * Long.BYTES;
        }
        final int edgeOffsetsOffset = align(offset, Integer.BYTES);
        offset = edgeOffsetsOffset + (sources + 1) * Integer.BYTES;
        final int targetIdsOffset = align(offset, Integer.BYTES);
        offset = targetIdsOffset + edges * Integer.BYTES;
        final int actionLabelsOffset = align(offset, Long.BYTES);
        offset = actionLabelsOffset + edges * Long.BYTES;
        final int bytes = align(offset,
                Long.BYTES);

        final ByteBuffer packet = ByteBuffer.allocateDirect(bytes)
                .order(ByteOrder.nativeOrder());
        packet.putLong(0, MAGIC);
        packet.putLong(Long.BYTES, version);
        packet.putLong(2 * Long.BYTES, 0L);
        packet.putLong(3 * Long.BYTES, 0L);
        packet.putLong(4 * Long.BYTES, sources);
        packet.putLong(5 * Long.BYTES, edges);
        packet.putLong(6 * Long.BYTES, sourceFingerprintsOffset);
        packet.putLong(7 * Long.BYTES, sourceIdsOffset);
        packet.putLong(8 * Long.BYTES, sourceLabelsOffset);
        packet.putLong(9 * Long.BYTES, sourceSelfActionMasksOffset);
        packet.putLong(10 * Long.BYTES, sourceSelfLoopPresenceOffset);
        packet.putLong(11 * Long.BYTES, edgeOffsetsOffset);
        packet.putLong(12 * Long.BYTES, targetIdsOffset);
        packet.putLong(13 * Long.BYTES, actionLabelsOffset);
        packet.putLong(14 * Long.BYTES, bytes);
        packet.putLong(15 * Long.BYTES, sourceFairnessOffset);
        putLongs(packet, sourceFingerprintsOffset, sourceFingerprints);
        putInts(packet, sourceIdsOffset, sourceIds);
        putLongs(packet, sourceLabelsOffset, sourceLabels);
        putLongs(packet, sourceSelfActionMasksOffset, sourceSelfActionMasks);
        putBytes(packet, sourceSelfLoopPresenceOffset, sourceSelfLoopPresence);
        if (sourceFairnessMasks != null) {
            putLongs(packet, sourceFairnessOffset, sourceFairnessMasks);
        }
        putInts(packet, edgeOffsetsOffset, edgeOffsets);
        putInts(packet, targetIdsOffset, targetIds);
        putLongs(packet, actionLabelsOffset, actionLabels);
        return packet;
    }

    private static int align(final int value, final int alignment) {
        return (value + alignment - 1) & ~(alignment - 1);
    }

    private static void putLongs(final ByteBuffer buffer, final int offset,
            final long[] values) {
        for (int i = 0; i < values.length; i++) {
            buffer.putLong(offset + i * Long.BYTES, values[i]);
        }
    }

    private static void putInts(final ByteBuffer buffer, final int offset,
            final int[] values) {
        for (int i = 0; i < values.length; i++) {
            buffer.putInt(offset + i * Integer.BYTES, values[i]);
        }
    }

    private static void putBytes(final ByteBuffer buffer, final int offset,
            final byte[] values) {
        for (int i = 0; i < values.length; i++) {
            buffer.put(offset + i, values[i]);
        }
    }
}
