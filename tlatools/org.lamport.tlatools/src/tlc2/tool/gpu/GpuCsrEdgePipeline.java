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

    interface PacketConsumer { void accept(ByteBuffer packet, int depth); }
    interface PacketReleaser { void release(ByteBuffer packet); }
    private final PacketConsumer packetConsumer;
    private final PacketReleaser packetReleaser;
    private final Runnable beforeAdmission;
    private final BlockingQueue<Item> queue;
    private final Thread consumer;
    private final Object completion = new Object();
    private volatile Throwable failure;
    private volatile int depth;
    private long submitted;
    private long completed;
    private boolean closed;
    private boolean consumerExited;

    GpuCsrEdgePipeline(final GpuCheckedSemanticSidecar sidecar,
            final GpuCheckedTlaSuccessorIR ir) {
        if (sidecar == null || ir == null || !ir.supportsCompactLiveness()) {
            throw new IllegalArgumentException(
                    "GPU CSR pipeline requires compact liveness metadata");
        }
        final boolean semanticLibrary = GpuCheckedNativeBackend.usesSemanticLibrary();
        final int failPacket = Boolean.getBoolean("tlc.gpu.checked.test.hooks")
                ? Integer.getInteger("tlc.gpu.checked.test.csr.fail.packet", -1) : -1;
        this.packetConsumer = new PacketConsumer() {
            private int packets;
            public void accept(final ByteBuffer packet, final int currentDepth) {
                if (++packets == failPacket) throw new IllegalStateException("injected CSR consumer failure");
                sidecar.addCsrEdges(packet, currentDepth);
            }
        };
        this.packetReleaser = packet -> GpuCheckedNativeBackend.releaseCsrBuffer(
                semanticLibrary, (int) packet.getLong(2 * Long.BYTES));
        this.beforeAdmission = () -> { };
        this.queue = new ArrayBlockingQueue<Item>(Math.max(2,
                Integer.getInteger("tlc.gpu.checked.csr.ring.slots", 2)));
        this.consumer = new Thread(this::consume,
                "TLC-GPU-CSR-LiveCheck");
        this.consumer.setDaemon(true);
        this.consumer.start();
    }

    // Package-local deterministic ownership tests; the production constructor
    // always uses the real sidecar and JNI ring release.
    GpuCsrEdgePipeline(final PacketConsumer handler, final PacketReleaser releaser,
            final int capacity, final Runnable admission) {
        packetConsumer = handler;
        packetReleaser = releaser;
        beforeAdmission = admission;
        queue = new ArrayBlockingQueue<Item>(capacity);
        consumer = new Thread(this::consume, "TLC-GPU-CSR-Test");
        consumer.start();
    }

    void beginDepth(final int currentDepth) {
        synchronized (completion) {
            checkAdmission();
            depth = currentDepth;
        }
    }

    /** Called directly by JNI; keep this method public and allocation-light. */
    public void acceptNativeCsr(final ByteBuffer nativeBuffer) {
        if (nativeBuffer == null || !nativeBuffer.isDirect()) {
            throw new IllegalArgumentException(
                    "checked GPU CSR packet must be a direct buffer");
        }
        final ByteBuffer packet = nativeBuffer.duplicate()
                .order(ByteOrder.nativeOrder());
        validateHeader(packet);
        beforeAdmission.run();
        final Item item = new Item(packet, depth);
        synchronized (completion) {
            checkAdmission();
            while (!queue.offer(item)) {
                try { completion.wait(); }
                catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    final IllegalStateException error = new IllegalStateException(
                            "interrupted while enqueuing a GPU CSR packet", e);
                    recordFailure(error);
                    throw error;
                }
                checkAdmission();
            }
            // Admission and failure share this monitor. A normal callback return
            // transfers ownership; on any pre-admission throw JNI still owns it.
            submitted++;
            completion.notifyAll();
        }
    }

    void awaitDrained() {
        synchronized (completion) {
            while (completed < submitted || (failure != null && !consumerExited)) {
                try {
                    completion.wait();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    final IllegalStateException error = new IllegalStateException(
                            "interrupted while draining GPU CSR packets", e);
                    recordFailure(error);
                    throw error;
                }
            }
        }
        checkFailure();
    }

    private void consume() {
        try {
            while (true) {
                final Item item;
                synchronized (completion) {
                    while (queue.isEmpty() && !closed && failure == null) completion.wait();
                    if (queue.isEmpty()) return;
                    item = queue.remove();
                    completion.notifyAll();
                }
                try {
                    if (failure == null) packetConsumer.accept(item.packet, item.depth);
                } catch (RuntimeException | Error error) {
                    recordFailure(error);
                } finally {
                    try { packetReleaser.release(item.packet); }
                    catch (RuntimeException | Error error) { recordFailure(error); }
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
        } finally {
            synchronized (completion) {
                consumerExited = true;
                completion.notifyAll();
            }
        }
    }

    private void recordFailure(final Throwable error) {
        synchronized (completion) {
            if (failure == null) failure = error;
            else if (failure != error) failure.addSuppressed(error);
            completion.notifyAll();
        }
    }

    private void checkFailure() {
        final Throwable error = failure;
        if (error instanceof Error) throw (Error) error;
        if (error != null) throw (RuntimeException) error;
    }

    private void checkAdmission() {
        checkFailure();
        if (closed) throw new IllegalStateException("GPU CSR pipeline is closed");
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
            if (magic == MAGIC && version == 4) {
                throw new IllegalStateException("multiword CSR v4 requires host canonical-ID ingestion; "
                        + "the native ring accepts single-word v2/v3 packets");
            }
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
        synchronized (completion) {
            closed = true;
            completion.notifyAll();
        }
        boolean interrupted = false;
        while (consumer.isAlive()) {
            try { consumer.join(); }
            catch (InterruptedException e) {
                interrupted = true;
                recordFailure(new IllegalStateException(
                        "interrupted while closing GPU CSR pipeline", e));
            }
        }
        if (interrupted) Thread.currentThread().interrupt();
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
