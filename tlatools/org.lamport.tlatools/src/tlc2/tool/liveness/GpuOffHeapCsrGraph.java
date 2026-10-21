package tlc2.tool.liveness;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** One shared, memory-mapped CSR topology produced by checked-auto. */
final class GpuOffHeapCsrGraph implements AutoCloseable {
    private static final long MAGIC = 0x4750554353523031L;
    private static final int VERSION = 3;
    private static final int MIN_VERSION = 2;
    private static final int HEADER_WORDS = 16;

    private final File file;
    private final RandomAccessFile storage;
    private final FileChannel channel;
    private final List<Chunk> chunks = new ArrayList<Chunk>();
    private final IntRefMap sources = new IntRefMap(1024);
    private final int[] checkerActionOffsets;
    private final int[] checkerStateOffsets;
    private final long[][] tableauNodeMasks;
    private final long growthBytes = Math.max(1L << 20, Long.getLong(
            "tlc.gpu.checked.csr.file.grow.bytes", 1L << 28));
    private long writePosition;
    private long allocatedBytes;
    private long sourceCount;
    private long edgeCount;

    GpuOffHeapCsrGraph(final String metadir,
            final int[] checkerActionOffsets,
            final int[] checkerStateOffsets,
            final long[][] tableauNodeMasks) throws IOException {
        this.checkerActionOffsets = checkerActionOffsets.clone();
        this.checkerStateOffsets = checkerStateOffsets.clone();
        this.tableauNodeMasks = clone2d(tableauNodeMasks);
        this.file = new File(metadir, "gpu-checked-shared.csr");
        this.storage = new RandomAccessFile(file, "rw");
        this.storage.setLength(0L);
        this.channel = storage.getChannel();
    }

    synchronized void append(final ByteBuffer nativePacket, final int depth)
            throws IOException {
        final ByteBuffer source = nativePacket.duplicate()
                .order(ByteOrder.nativeOrder());
        validateHeader(source);
        final int bytes = Math.toIntExact(source.getLong(14 * Long.BYTES));
        final long position = writePosition;
        final long required = Math.addExact(position, bytes);
        ensureStorage(required);
        final MappedByteBuffer mapped = channel.map(
                FileChannel.MapMode.READ_WRITE, position, bytes);
        mapped.order(ByteOrder.nativeOrder());
        source.position(0);
        source.limit(bytes);
        mapped.put(source);
        mapped.position(0);

        final Chunk chunk = new Chunk(mapped, depth);
        final int chunkIndex = chunks.size();
        sources.ensureCapacity(sourceCount + chunk.sourceCount());
        for (int ordinal = 0; ordinal < chunk.sourceCount(); ordinal++) {
            final int stableId = chunk.sourceId(ordinal);
            final long reference = (((long) chunkIndex + 1L) << 32)
                    | ((ordinal + 1L) & 0xffffffffL);
            if (!sources.put(stableId, reference)) {
                throw new IllegalStateException(
                        "duplicate source stable ID in GPU CSR graph: "
                                + stableId);
            }
        }
        chunks.add(chunk);
        writePosition = required;
        sourceCount += chunk.sourceCount();
        edgeCount += chunk.edgeCount();
    }

    private void ensureStorage(final long required) throws IOException {
        if (required <= allocatedBytes) return;
        final long blocks = Math.addExact(required, growthBytes - 1L)
                / growthBytes;
        allocatedBytes = Math.multiplyExact(blocks, growthBytes);
        storage.setLength(allocatedBytes);
    }

    List<Chunk> chunks() {
        return Collections.unmodifiableList(chunks);
    }

    SourceRef source(final int stableId) {
        final long reference = sources.get(stableId);
        if (reference == 0L) return null;
        final int chunk = (int) ((reference >>> 32) - 1L);
        final int ordinal = (int) reference - 1;
        return new SourceRef(chunks.get(chunk), ordinal);
    }

    /**
     * Builds the compact ID index used by the checked-auto liveness fast
     * path. GPU state IDs are visited-table slots and can be sparse. The
     * index is deliberately one primitive array of references rather than a
     * Java object per state.
     */
    DirectView directView() {
        return directView(Long.MAX_VALUE);
    }

    DirectView directView(final long maxBytes) {
        if (sourceCount <= 0L || sourceCount > Integer.MAX_VALUE - 1L) {
            return null;
        }
        final int count = (int) sourceCount;
        if ((count + 1L) * Long.BYTES > maxBytes) return null;
        final long[] references = new long[count + 1];
        int base = 0;
        for (int chunkIndex = 0; chunkIndex < chunks.size(); chunkIndex++) {
            final Chunk chunk = chunks.get(chunkIndex);
            for (int ordinal = 0; ordinal < chunk.sourceCount(); ordinal++) {
                references[base + ordinal + 1] = (((long) chunkIndex + 1L) << 32)
                        | ((ordinal + 1L) & 0xffffffffL);
            }
            base += chunk.sourceCount();
        }
        boolean identityStableIds = true;
        boolean denseStableIds = true;
        for (int dense = 1; dense <= count; dense++) {
            final long reference = references[dense];
            final int stableId = chunks.get((int) (reference >>> 32) - 1)
                    .sourceId((int) reference - 1);
            identityStableIds &= stableId == dense;
            denseStableIds &= stableId > 0 && stableId <= count;
        }
        long bytes = (count + 1L) * Long.BYTES;
        final boolean needsMap = !identityStableIds && !denseStableIds;
        if (needsMap) {
            long capacity = 1L;
            while (capacity < (long) count * 2L + 1L) capacity <<= 1;
            if (capacity > (1L << 30)) return null;
            bytes += capacity * (Integer.BYTES + Long.BYTES);
        } else if (!identityStableIds) {
            bytes += (count + 1L) * Integer.BYTES;
        }
        if (bytes > maxBytes) return null;
        final int[] denseByStableId = denseStableIds && !identityStableIds
                ? new int[count + 1] : null;
        final IntRefMap denseIds = identityStableIds || denseByStableId != null
                ? null : new IntRefMap((long) count * 2L + 1L);
        for (int dense = 1; dense <= count; dense++) {
            final long reference = references[dense];
            final int stableId = chunks.get((int) (reference >>> 32) - 1)
                    .sourceId((int) reference - 1);
            if (denseByStableId != null) {
                if (denseByStableId[stableId] != 0) {
                    throw new IllegalStateException(
                            "duplicate GPU CSR stable ID in direct view: "
                                    + stableId);
                }
                denseByStableId[stableId] = dense;
            } else if (denseIds != null && !denseIds.put(stableId, dense)) {
                throw new IllegalStateException(
                        "duplicate GPU CSR stable ID in direct view: "
                                + stableId);
            }
        }
        return new DirectView(this, references, identityStableIds,
                denseByStableId, denseIds);
    }

    private SourceRef sourceAt(final long reference) {
        if (reference == 0L) return null;
        final int chunk = (int) ((reference >>> 32) - 1L);
        final int ordinal = (int) reference - 1;
        return new SourceRef(chunks.get(chunk), ordinal);
    }

    int[] checkerActionOffsets() {
        return checkerActionOffsets;
    }

    int[] checkerStateOffsets() {
        return checkerStateOffsets;
    }

    long[] tableauNodeMasks(final int checker) {
        return tableauNodeMasks[checker];
    }

    long sourceCount() {
        return sourceCount;
    }

    long edgeCount() {
        return edgeCount;
    }

    private static void validateHeader(final ByteBuffer packet) {
        if (packet.capacity() < HEADER_WORDS * Long.BYTES
                || packet.getLong(0) != MAGIC
                || packet.getLong(Long.BYTES) < MIN_VERSION
                || packet.getLong(Long.BYTES) > VERSION) {
            throw new IllegalArgumentException("invalid GPU CSR packet header");
        }
        final long bytes = packet.getLong(14 * Long.BYTES);
        final long sourceCount = packet.getLong(4 * Long.BYTES);
        final long edgeCount = packet.getLong(5 * Long.BYTES);
        if (bytes != packet.capacity() || bytes > Integer.MAX_VALUE
                || sourceCount <= 0L || sourceCount > Integer.MAX_VALUE
                || edgeCount < 0L || edgeCount > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("invalid GPU CSR packet size");
        }
    }

    private static long[][] clone2d(final long[][] values) {
        final long[][] copy = new long[values.length][];
        for (int i = 0; i < values.length; i++) {
            copy[i] = values[i] == null ? null : values[i].clone();
        }
        return copy;
    }

    @Override
    public void close() throws IOException {
        if (Boolean.getBoolean("tlc.gpu.checked.csr.keep")) {
            storage.setLength(writePosition);
        }
        channel.close();
        storage.close();
        if (!Boolean.getBoolean("tlc.gpu.checked.csr.keep")) {
            file.delete();
        }
    }

    static final class SourceRef {
        final Chunk chunk;
        final int ordinal;

        SourceRef(final Chunk chunk, final int ordinal) {
            this.chunk = chunk;
            this.ordinal = ordinal;
        }
    }

    static final class DirectView {
        private final GpuOffHeapCsrGraph graph;
        private final long[] references;
        private final boolean identityStableIds;
        private final int[] denseByStableId;
        private final IntRefMap denseIds;

        private DirectView(final GpuOffHeapCsrGraph graph,
                final long[] references, final boolean identityStableIds,
                final int[] denseByStableId, final IntRefMap denseIds) {
            this.graph = graph;
            this.references = references;
            this.identityStableIds = identityStableIds;
            this.denseByStableId = denseByStableId;
            this.denseIds = denseIds;
        }

        boolean usesDenseStableIdIndex() {
            return denseByStableId != null;
        }

        int vertexCount() {
            return references.length - 1;
        }

        long residentBytes() {
            return (long) references.length * Long.BYTES
                    + (denseByStableId == null ? 0L
                        : (long) denseByStableId.length * Integer.BYTES)
                    + (denseIds == null ? 0L
                        : (long) denseIds.keys.length * (Integer.BYTES + Long.BYTES));
        }

        long edgeCount() {
            return graph.edgeCount;
        }

        boolean isInitial(final int vertex) {
            return chunk(vertex).depth() == 0;
        }

        boolean contains(final int vertex) {
            return vertex > 0 && vertex < references.length
                    && references[vertex] != 0L;
        }

        long sourceFingerprint(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.sourceFingerprint(ordinal(vertex));
        }

        int stableId(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.sourceId(ordinal(vertex));
        }

        long sourceStateLabels(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.sourceStateLabels(ordinal(vertex));
        }

        boolean hasSelfLoop(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.hasSelfLoop(ordinal(vertex));
        }

        long selfActionLabels(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.sourceSelfActionMask(ordinal(vertex));
        }

        long fairnessEnabledLabels(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.sourceFairnessEnabledMask(ordinal(vertex));
        }

        int edgeFirst(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.edgeOffset(ordinal(vertex));
        }

        int edgeLimit(final int vertex) {
            final Chunk chunk = chunk(vertex);
            return chunk.edgeOffset(ordinal(vertex) + 1);
        }

        int targetId(final int vertex, final int edge) {
            final int stableId = chunk(vertex).targetId(edge);
            if (identityStableIds) {
                return stableId > 0 && stableId < references.length
                        ? stableId : 0;
            }
            if (denseByStableId != null) {
                return stableId > 0 && stableId < denseByStableId.length
                        ? denseByStableId[stableId] : 0;
            }
            final long dense = denseIds.get(stableId);
            return dense == 0L ? 0 : (int) dense;
        }

        long actionLabels(final int vertex, final int edge) {
            return chunk(vertex).actionLabels(edge);
        }

        private Chunk chunk(final int vertex) {
            if (vertex <= 0 || vertex >= references.length) {
                throw new IllegalArgumentException(
                        "GPU CSR vertex is outside the direct view: " + vertex);
            }
            final long reference = references[vertex];
            if (reference == 0L) {
                throw new IllegalArgumentException(
                        "GPU CSR vertex has no source row: " + vertex);
            }
            final int chunk = (int) ((reference >>> 32) - 1L);
            return graph.chunks.get(chunk);
        }

        private int ordinal(final int vertex) {
            return (int) references[vertex] - 1;
        }
    }

    static final class Chunk {
        private final ByteBuffer data;
        private final int depth;
        private final int sourceCount;
        private final int edgeCount;
        private final int sourceFingerprints;
        private final int sourceIds;
        private final int sourceStateLabels;
        private final int sourceSelfActionMask;
        private final int sourceSelfLoopPresence;
        private final int sourceFairnessEnabledMask;
        private final int edgeOffsets;
        private final int targetIds;
        private final int actionLabels;

        private Chunk(final ByteBuffer data, final int depth) {
            this.data = data;
            this.depth = depth;
            this.sourceCount = Math.toIntExact(data.getLong(4 * Long.BYTES));
            this.edgeCount = Math.toIntExact(data.getLong(5 * Long.BYTES));
            this.sourceFingerprints = offset(data, 6);
            this.sourceIds = offset(data, 7);
            this.sourceStateLabels = offset(data, 8);
            this.sourceSelfActionMask = offset(data, 9);
            this.sourceSelfLoopPresence = offset(data, 10);
            final long version = data.getLong(Long.BYTES);
            this.sourceFairnessEnabledMask = version >= 3 ? offset(data, 15) : 0;
            // Header words 11-14 retain their v2 meaning.  The v3 fairness
            // section is carried through the formerly reserved word 15.
            this.edgeOffsets = offset(data, 11);
            this.targetIds = offset(data, 12);
            this.actionLabels = offset(data, 13);
            validateSections();
        }

        private static int offset(final ByteBuffer data, final int word) {
            return Math.toIntExact(data.getLong(word * Long.BYTES));
        }

        private void validateSections() {
            require(sourceFingerprints, (long) sourceCount * Long.BYTES);
            require(sourceIds, (long) sourceCount * Integer.BYTES);
            require(sourceStateLabels, (long) sourceCount * Long.BYTES);
            require(sourceSelfActionMask, (long) sourceCount * Long.BYTES);
            require(sourceSelfLoopPresence, sourceCount);
            if (sourceFairnessEnabledMask != 0) {
                require(sourceFairnessEnabledMask,
                        (long) sourceCount * Long.BYTES);
            }
            require(edgeOffsets, (long) (sourceCount + 1) * Integer.BYTES);
            require(targetIds, (long) edgeCount * Integer.BYTES);
            require(actionLabels, (long) edgeCount * Long.BYTES);
            if (edgeOffset(0) != 0 || edgeOffset(sourceCount) != edgeCount) {
                throw new IllegalArgumentException(
                        "invalid GPU CSR edge offsets");
            }
            for (int source = 0; source < sourceCount; source++) {
                if (edgeOffset(source) > edgeOffset(source + 1)) {
                    throw new IllegalArgumentException(
                            "unordered GPU CSR edge offsets");
                }
            }
        }

        private void require(final int offset, final long length) {
            if (offset < HEADER_WORDS * Long.BYTES || length < 0L
                    || offset > data.capacity() - length) {
                throw new IllegalArgumentException(
                        "GPU CSR section is outside its packet");
            }
        }

        int depth() { return depth; }
        int sourceCount() { return sourceCount; }
        int edgeCount() { return edgeCount; }
        long sourceFingerprint(final int source) {
            return data.getLong(sourceFingerprints + source * Long.BYTES);
        }
        int sourceId(final int source) {
            return data.getInt(sourceIds + source * Integer.BYTES);
        }
        long sourceStateLabels(final int source) {
            return data.getLong(sourceStateLabels + source * Long.BYTES);
        }
        long sourceSelfActionMask(final int source) {
            return data.getLong(sourceSelfActionMask + source * Long.BYTES);
        }
        long sourceFairnessEnabledMask(final int source) {
            return sourceFairnessEnabledMask == 0 ? 0L
                    : data.getLong(sourceFairnessEnabledMask
                            + source * Long.BYTES);
        }
        boolean hasSelfLoop(final int source) {
            return data.get(sourceSelfLoopPresence + source) != 0;
        }
        int edgeOffset(final int source) {
            return data.getInt(edgeOffsets + source * Integer.BYTES);
        }
        int targetId(final int edge) {
            return data.getInt(targetIds + edge * Integer.BYTES);
        }
        long actionLabels(final int edge) {
            return data.getLong(actionLabels + edge * Long.BYTES);
        }
    }

    private static final class IntRefMap {
        private int[] keys;
        private long[] values;
        private int mask;
        private int size;

        private IntRefMap(final long requested) {
            int capacity = 1;
            while (capacity < requested) capacity <<= 1;
            keys = new int[capacity];
            values = new long[capacity];
            mask = capacity - 1;
        }

        private void ensureCapacity(final long requested) {
            if (requested * 10L < (long) keys.length * 6L) return;
            int capacity = keys.length;
            while (requested * 10L >= (long) capacity * 6L) {
                if (capacity >= (1 << 30)) {
                    throw new OutOfMemoryError(
                            "GPU CSR stable-ID index exceeds Java array capacity");
                }
                capacity <<= 1;
            }
            rehash(capacity);
        }

        private boolean put(final int key, final long value) {
            if (key <= 0 || value == 0L) {
                throw new IllegalArgumentException("invalid GPU stable-ID entry");
            }
            int slot = mix(key) & mask;
            while (keys[slot] != 0) {
                if (keys[slot] == key) return false;
                slot = (slot + 1) & mask;
            }
            keys[slot] = key;
            values[slot] = value;
            size++;
            return true;
        }

        private long get(final int key) {
            int slot = mix(key) & mask;
            while (keys[slot] != 0) {
                if (keys[slot] == key) return values[slot];
                slot = (slot + 1) & mask;
            }
            return 0L;
        }

        private void rehash(final int capacity) {
            final int[] oldKeys = keys;
            final long[] oldValues = values;
            keys = new int[capacity];
            values = new long[capacity];
            mask = capacity - 1;
            size = 0;
            for (int i = 0; i < oldKeys.length; i++) {
                if (oldKeys[i] != 0) put(oldKeys[i], oldValues[i]);
            }
        }

        private static int mix(final int value) {
            int x = value;
            x ^= x >>> 16;
            x *= 0x7feb352d;
            x ^= x >>> 15;
            x *= 0x846ca68b;
            return x ^ (x >>> 16);
        }
    }
}
