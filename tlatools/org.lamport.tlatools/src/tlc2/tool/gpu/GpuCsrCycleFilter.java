package tlc2.tool.gpu;

import java.nio.ByteBuffer;

/** Bounded GPU cyclic-core trimming; the caller retains the shared host CSR. */
public final class GpuCsrCycleFilter implements AutoCloseable {
    private long handle;

    private GpuCsrCycleFilter(final long handle) {
        this.handle = handle;
    }

    public static GpuCsrCycleFilter open(final int vertices, final int edges) {
        if (!Boolean.parseBoolean(System.getProperty(
                "tlc.gpu.checked.live.gpu.trim", "true"))) return null;
        final long handle;
        try {
            handle = GPUCheckedKernel.csrCycleFilterCreate(vertices, edges,
                    Long.getLong("tlc.gpu.checked.live.gpu.max.bytes", 0L));
        } catch (UnsatisfiedLinkError | NoClassDefFoundError unavailable) {
            return null;
        }
        return handle == 0L ? null : new GpuCsrCycleFilter(handle);
    }

    public void uploadRows(final int first, final int count,
            final ByteBuffer rows) {
        GPUCheckedKernel.csrCycleFilterUpload(handle, true, first, count, rows);
    }

    public void uploadEdges(final int first, final int count,
            final ByteBuffer edges) {
        GPUCheckedKernel.csrCycleFilterUpload(handle, false, first, count, edges);
    }

    public void finishUpload() {
        GPUCheckedKernel.csrCycleFilterFinish(handle);
    }

    public int[] candidates(final long eaAction, final long aeAction,
            final long aeState) {
        return GPUCheckedKernel.csrCycleFilterCandidates(handle,
                eaAction, aeAction, aeState);
    }

    /**
     * Returns {0} when no accepting SCC exists, or
     * {1,prefixLength,cycleLength,tableauNode,denseVertex...} for a lasso.
     * A null result is a workspace/capacity failure. Unified may run CPU SCC
     * on the same canonical-ID graph.
     */
    public int[] acceptingCycle(final int tableauInitialCount,
            final int[] tableauNextOffsets, final int[] tableauNextTargets,
            final long[] tableauConsistency, final long[] tableauPromises,
            final long allPromises, final long eaAction, final long aeAction,
            final long aeState, final int maxWitnessStates) {
        try {
            return GPUCheckedKernel.csrCycleFilterAcceptingCycle(handle,
                    tableauInitialCount, tableauNextOffsets,
                    tableauNextTargets, tableauConsistency,
                    tableauPromises, allPromises, eaAction, aeAction,
                    aeState, maxWitnessStates);
        } catch (OutOfMemoryError | IllegalArgumentException capacity) {
            System.out.println("GPU semantic liveness fallback: "
                    + capacity.getMessage());
            return null;
        }
    }

    @Override
    public void close() {
        if (handle != 0L) {
            GPUCheckedKernel.csrCycleFilterDestroy(handle);
            handle = 0L;
        }
    }
}
