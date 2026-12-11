package tlc2.tool.gpu;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/** Batched identity kernel input. See run_new_legacy64_microbenchmark.py for CUDA event extraction. */
public final class GpuNewLegacy64Microbenchmark {
    private static final int STATES = 65536;
    private static final int WARMUP = 3;
    private static final int SAMPLES = 11;

    private static int integers(final GpuLegacy64Checks.Heap heap, final int size, final int stride,
            final int distinct) {
        final long[] entries = new long[size];
        for (int i = 0; i < size; ++i) {
            entries[i] = heap.object(2, 0, (i % distinct) * stride - 32);
        }
        return heap.object(5, size, 0, entries);
    }

    public static void main(final String[] args) {
        final var tool = GpuLegacy64Checks.tool("gpu_generic_tests", "GGpuSharedChecks", "GGpuSharedCapacity");
        GpuCheckedAutoFrontier.init(1024, 1, tool, GpuCheckedExecutionPlan.select(tool, 1, true, false), null, null);
        GpuCheckedAutoFrontier.appendInitial(tool.getInitStates().first());
        GpuCheckedAutoFrontier.finishInitial();
        final var heap = new GpuLegacy64Checks.Heap();
        final Map<String, Integer> cases = new LinkedHashMap<>();
        cases.put("interval-8", heap.object(8, 0, 0, 1, 8));
        cases.put("interval-1000000", heap.object(8, 0, 0, 1, 1000000));
        cases.put("continuous-64", integers(heap, 64, 1, 64));
        cases.put("sparse-64", integers(heap, 64, 2, 64));
        cases.put("sparse-low-duplicates", integers(heap, 64, 3, 60));
        cases.put("sparse-high-duplicates", integers(heap, 64, 17, 8));
        final long[] nested = new long[32];
        for (int i = 0; i < nested.length; ++i) {
            final int number = heap.object(2, 0, i % 8);
            final int interval = heap.object(8, 0, 0, i % 4, i % 4 + 5);
            nested[i] = i < 16 ? heap.object(4, 2, 0, number, interval)
                    : heap.object(6, 2, 1, 1, 2, number, interval);
        }
        cases.put("nested-tuple-and-function", heap.object(5, nested.length, 0, nested));
        final long[] words = heap.array();
        final long[] roots = new long[STATES];
        for (Map.Entry<String, Integer> entry : cases.entrySet()) {
            Arrays.fill(roots, entry.getValue());
            for (int i = 0; i < WARMUP + SAMPLES; ++i) {
                final long start = System.nanoTime();
                final long[] keys = GPUCheckedKernel.semanticValidationIdentity(words, roots, 1, false);
                final long duration = System.nanoTime() - start;
                if (keys.length != 2 * STATES || keys[0] != keys[keys.length - 2]) throw new AssertionError(entry);
                System.out.printf("SAMPLE %s %s %d %d %016x%n", entry.getKey(),
                        i < WARMUP ? "warmup" : "measure", STATES, duration, keys[0]);
            }
        }
    }
}
