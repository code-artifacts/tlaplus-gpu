package tlc2.tool.liveness;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import tlc2.tool.ITool;
import tlc2.tool.TLCState;

/** Labels already generated edges on the CPU without assigning state identities. */
final class GpuHostCsrBuilder {
    private final OrderOfSolution[] solutions;
    final int[] actionOffsets;
    final int actionBitCount;
    final int actionWordCount;
    final int[] stateOffsets;
    final long[][] tableauMasks;

    GpuHostCsrBuilder(final OrderOfSolution[] solutions) {
        this.solutions = solutions.clone();
        actionOffsets = new int[solutions.length + 1];
        stateOffsets = new int[solutions.length + 1];
        tableauMasks = new long[solutions.length][];
        int actions = 0;
        int states = 0;
        for (int checker = 0; checker < solutions.length; checker++) {
            actionOffsets[checker] = actions;
            stateOffsets[checker] = states;
            actions = Math.addExact(actions, solutions[checker].getCheckAction().length);
            states = Math.addExact(states, solutions[checker].getCheckState().length);
        }
        actionOffsets[solutions.length] = actions;
        stateOffsets[solutions.length] = states;
        for (int checker = 0; checker < solutions.length; checker++) {
            final int nodes = solutions[checker].hasTableau()
                    ? solutions[checker].getTableau().size() : 0;
            tableauMasks[checker] = new long[nodes];
            for (int node = 0; node < nodes; node++) {
                if (states >= Long.SIZE) throw capacity();
                tableauMasks[checker][node] = 1L << states++;
            }
        }
        if (states > Long.SIZE) throw capacity();
        actionBitCount = actions;
        actionWordCount = Math.max(1, Math.toIntExact((actions + 63L) / 64L));
    }

    private static UnsupportedOperationException capacity() {
        return new UnsupportedOperationException("canonical-ID CSR requires at most 64 state/tableau label bits");
    }

    ByteBuffer build(final ITool tool, final TLCState[] sources,
            final int[] sourceIds, final long[] sourceFingerprints,
            final int[] sourceOrdinals, final TLCState[] targets,
            final int[] targetIds, final boolean[] stuttering) {
        final int count = sources.length;
        final int edges = targets.length;
        if (count == 0 || sourceIds.length != count || sourceFingerprints.length != count
                || sourceOrdinals.length != edges || targetIds.length != edges
                || stuttering.length != edges) {
            throw new IllegalArgumentException("mismatched canonical-ID edge batch");
        }
        final long[] stateLabels = new long[count];
        final long[] selfLabels = new long[Math.multiplyExact(count, actionWordCount)];
        final boolean[] selfPresent = new boolean[count];
        final long[] edgeLabels = new long[Math.multiplyExact(edges, actionWordCount)];
        final int[] offsets = new int[count + 1];
        for (int source = 0; source < count; source++) {
            if (sources[source] == null || sourceIds[source] <= 0) {
                throw new IllegalArgumentException("missing canonical source identity");
            }
            long labels = 0L;
            for (int checker = 0; checker < solutions.length; checker++) {
                final OrderOfSolution solution = solutions[checker];
                final boolean[] checked = solution.checkState(tool, sources[source]);
                for (int bit = 0; bit < checked.length; bit++) {
                    if (checked[bit]) labels |= 1L << (stateOffsets[checker] + bit);
                }
                for (int node = 0; node < tableauMasks[checker].length; node++) {
                    if (solution.getTableau().getNode(node).isConsistent(sources[source], tool)) {
                        labels |= tableauMasks[checker][node];
                    }
                }
            }
            stateLabels[source] = labels;
        }
        int ordinaryEdges = 0;
        for (int edge = 0; edge < edges; edge++) {
            final int source = sourceOrdinals[edge];
            if (source < 0 || source >= count || targets[edge] == null || targetIds[edge] <= 0
                    || (stuttering[edge] && targetIds[edge] != sourceIds[source])) {
                throw new IllegalArgumentException("invalid canonical edge identity");
            }
            final int labelBase = Math.multiplyExact(edge, actionWordCount);
            for (int checker = 0; checker < solutions.length; checker++) {
                final boolean[] checked = solutions[checker].checkAction(
                        tool, sources[source], targets[edge]);
                for (int bit = 0; bit < checked.length; bit++) {
                    final int index = actionOffsets[checker] + bit;
                    if (checked[bit]) edgeLabels[labelBase + (index >>> 6)] |= 1L << (index & 63);
                }
            }
            if (stuttering[edge]) {
                final int selfBase = source * actionWordCount;
                for (int word = 0; word < actionWordCount; word++) {
                    if (selfPresent[source] && selfLabels[selfBase + word] != edgeLabels[labelBase + word]) {
                        throw new IllegalStateException("inconsistent synthetic stuttering labels");
                    }
                    selfLabels[selfBase + word] = edgeLabels[labelBase + word];
                }
                selfPresent[source] = true;
            } else {
                offsets[source + 1]++;
                ordinaryEdges++;
            }
        }
        for (int source = 0; source < count; source++) {
            if (!selfPresent[source]) throw new IllegalStateException("missing synthetic stuttering edge");
            offsets[source + 1] += offsets[source];
        }
        // v2 retains the compact ABI. v4 adds explicit multiword action dimensions.
        // State IDs/topology are identical; these labels never deduplicate states.
        final int headerWords = actionWordCount == 1 ? 16 : 18;
        final int[] positions = new int[8];
        final long[] lengths = { count * 8L, count * 4L, count * 8L, count * 8L * actionWordCount,
                count, (count + 1L) * 4L, ordinaryEdges * 4L, ordinaryEdges * 8L * actionWordCount };
        long bytes = headerWords * (long) Long.BYTES;
        for (int section = 0; section < lengths.length; section++) {
            bytes = (bytes + 7L) & ~7L;
            positions[section] = Math.toIntExact(bytes);
            bytes = Math.addExact(bytes, lengths[section]);
        }
        bytes = (bytes + 7L) & ~7L;
        final ByteBuffer packet = ByteBuffer.allocateDirect(Math.toIntExact(bytes))
                .order(ByteOrder.nativeOrder());
        packet.putLong(0, 0x4750554353523031L);
        packet.putLong(8, actionWordCount == 1 ? 2L : 4L);
        if (actionWordCount > 1) {
            packet.putLong(128, actionBitCount);
            packet.putLong(136, actionWordCount);
        }
        packet.putLong(16, -1L);
        packet.putLong(32, count);
        packet.putLong(40, ordinaryEdges);
        for (int section = 0; section < lengths.length; section++) {
            packet.putLong((6 + section) * 8, positions[section]);
        }
        packet.putLong(112, bytes);
        for (int source = 0; source < count; source++) {
            packet.putLong(positions[0] + source * 8, sourceFingerprints[source]);
            packet.putInt(positions[1] + source * 4, sourceIds[source]);
            packet.putLong(positions[2] + source * 8, stateLabels[source]);
            for (int word = 0; word < actionWordCount; word++) {
                final int index = source * actionWordCount + word;
                packet.putLong(positions[3] + index * 8, selfLabels[index]);
            }
            packet.put(positions[4] + source, (byte) 1);
        }
        for (int source = 0; source <= count; source++) {
            packet.putInt(positions[5] + source * 4, offsets[source]);
        }
        final int[] cursor = offsets.clone();
        for (int edge = 0; edge < edges; edge++) {
            if (stuttering[edge]) continue;
            final int index = cursor[sourceOrdinals[edge]]++;
            packet.putInt(positions[6] + index * 4, targetIds[edge]);
            for (int word = 0; word < actionWordCount; word++) {
                packet.putLong(positions[7] + (index * actionWordCount + word) * 8,
                        edgeLabels[edge * actionWordCount + word]);
            }
        }
        return packet;
    }
}
