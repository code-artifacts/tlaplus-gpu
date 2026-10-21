package tlc2.tool.gpu;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;

/** Overlaps native CSR production with CPU liveness graph ingestion. */
final class GpuCsrEdgePipeline implements AutoCloseable {
    static final long MAGIC = 0x4750554353523031L;
    static final int VERSION = 3;
    static final int MIN_VERSION = 2;
    static final int HEADER_WORDS = 16;

    private static final Item STOP = new Item(null, -1);

    private final GpuCheckedSemanticSidecar sidecar;
    private final boolean semanticLibrary;
    private final BlockingQueue<Item> queue;
    private final Thread consumer;
    private final Object completion = new Object();
    private volatile RuntimeException failure;
    private volatile int depth;
    private long submitted;
    private long completed;
    private boolean closed;

    GpuCsrEdgePipeline(final GpuCheckedSemanticSidecar sidecar,
            final GpuCheckedTlaSuccessorIR ir) {
        if (sidecar == null || ir == null || !ir.supportsCompactLiveness()) {
            throw new IllegalArgumentException(
                    "GPU CSR pipeline requires compact liveness metadata");
        }
        this.sidecar = sidecar;
        this.semanticLibrary = GpuCheckedNativeBackend.usesSemanticLibrary();
        this.queue = new ArrayBlockingQueue<Item>(Math.max(2,
                Integer.getInteger("tlc.gpu.checked.csr.ring.slots", 2)));
        this.consumer = new Thread(this::consume,
                "TLC-GPU-CSR-LiveCheck");
        this.consumer.setDaemon(true);
        this.consumer.start();
    }

    void beginDepth(final int currentDepth) {
        checkFailure();
        depth = currentDepth;
    }

    /** Called directly by JNI; keep this method public and allocation-light. */
    public void acceptNativeCsr(final ByteBuffer nativeBuffer) {
        checkFailure();
        if (nativeBuffer == null || !nativeBuffer.isDirect()) {
            throw new IllegalArgumentException(
                    "checked GPU CSR packet must be a direct buffer");
        }
        final ByteBuffer packet = nativeBuffer.duplicate()
                .order(ByteOrder.nativeOrder());
        validateHeader(packet);
        synchronized (completion) {
            if (closed) {
                throw new IllegalStateException("GPU CSR pipeline is closed");
            }
            submitted++;
        }
        try {
            queue.put(new Item(packet, depth));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            release(packet);
            synchronized (completion) {
                completed++;
                completion.notifyAll();
            }
            throw new IllegalStateException(
                    "interrupted while enqueuing a GPU CSR packet", e);
        }
    }

    void awaitDrained() {
        synchronized (completion) {
            while (completed < submitted && failure == null) {
                try {
                    completion.wait();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IllegalStateException(
                            "interrupted while draining GPU CSR packets", e);
                }
            }
        }
        checkFailure();
    }

    private void consume() {
        try {
            while (true) {
                final Item item = queue.take();
                if (item == STOP) return;
                try {
                    sidecar.addCsrEdges(item.packet, item.depth);
                } finally {
                    release(item.packet);
                    synchronized (completion) {
                        completed++;
                        completion.notifyAll();
                    }
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            recordFailure(new IllegalStateException(
                    "GPU CSR consumer was interrupted", e));
        } catch (RuntimeException e) {
            recordFailure(e);
            Item item;
            while ((item = queue.poll()) != null && item != STOP) {
                release(item.packet);
                synchronized (completion) {
                    completed++;
                }
            }
            synchronized (completion) {
                completion.notifyAll();
            }
        }
    }

    private void recordFailure(final RuntimeException error) {
        failure = error;
        synchronized (completion) {
            completion.notifyAll();
        }
    }

    private void checkFailure() {
        final RuntimeException error = failure;
        if (error != null) throw error;
    }

    private void release(final ByteBuffer packet) {
        final int slot = (int) packet.getLong(2 * Long.BYTES);
        GpuCheckedNativeBackend.releaseCsrBuffer(semanticLibrary, slot);
    }

    static void validateHeader(final ByteBuffer packet) {
        if (packet.capacity() < HEADER_WORDS * Long.BYTES) {
            throw new IllegalStateException(
                    "checked GPU CSR packet has a truncated header (bytes="
                    + packet.capacity() + ", required="
                    + HEADER_WORDS * Long.BYTES + ")");
        }
        final long magic = packet.getLong(0);
        final long version = packet.getLong(Long.BYTES);
        if (magic != MAGIC || version < MIN_VERSION || version > VERSION) {
            throw new IllegalStateException(
                    "checked GPU CSR packet has an invalid header (magic=0x"
                    + Long.toHexString(magic) + ", version=" + version
                    + ", supported=" + MIN_VERSION + ".." + VERSION + ")");
        }
        final long bytes = packet.getLong(14 * Long.BYTES);
        final long sources = packet.getLong(4 * Long.BYTES);
        final long edges = packet.getLong(5 * Long.BYTES);
        if (bytes != packet.capacity() || sources <= 0L || edges < 0L) {
            throw new IllegalStateException(
                    "checked GPU CSR packet has invalid dimensions (bytes="
                    + bytes + ", capacity=" + packet.capacity()
                    + ", sources=" + sources + ", edges=" + edges + ")");
        }
    }

    @Override
    public void close() {
        if (closed) return;
        awaitDrained();
        closed = true;
        try {
            queue.put(STOP);
            consumer.join();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(
                    "interrupted while closing GPU CSR pipeline", e);
        }
        checkFailure();
    }

    private static final class Item {
        private final ByteBuffer packet;
        private final int depth;

        private Item(final ByteBuffer packet, final int depth) {
            this.packet = packet;
            this.depth = depth;
        }
    }
}
