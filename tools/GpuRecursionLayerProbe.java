package tlc2.tool.gpu;

import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.Arrays;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Diagnostic driver only. A nonempty frontier at the budget is never a model verdict. */
public final class GpuRecursionLayerProbe {
    private static long encodedBytes() throws Exception {
        long bytes = 0;
        for (Object batch : (Iterable<?>) GpuCurrentFrontierOracle.field(
                GpuTlaCheckedFrontier.class, "gpuCurrentSegments")) {
            bytes = Math.addExact(bytes, Math.multiplyExact(8L,
                    ((long[]) GpuCurrentFrontierOracle.field(batch, "dynamicHeap")).length));
            bytes = Math.addExact(bytes, Math.multiplyExact(4L,
                    ((int[]) GpuCurrentFrontierOracle.field(batch, "absoluteRoots")).length));
            bytes = Math.addExact(bytes, Math.multiplyExact(4L,
                    ((int[]) GpuCurrentFrontierOracle.field(batch, "segmentDescriptors")).length));
        }
        return bytes;
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 5) throw new IllegalArgumentException("model module config layers output");
        Path model = Paths.get(args[0]).toAbsolutePath(), out = Paths.get(args[4]);
        int limit = Integer.parseInt(args[3]);
        if (limit < 1) throw new IllegalArgumentException("positive layer budget required");
        Files.createDirectories(out);
        ToolIO.setUserDir(model.toString());
        FP64.Init(80);
        FastTool tool = new FastTool("", args[1], args[2],
                new SimpleFilenameToStream(new String[]{model.toString()}), Tool.Mode.MC);
        StateVec init = tool.getInitStates();
        LiveCheck live = tool.livenessIsTrue() ? null : new LiveCheck(tool,
                Files.createDirectory(out.resolve("live")).toString(), new DummyBucketStatistics());
        long start = System.nanoTime();
        try {
            GpuCheckedAutoFrontier.init(131072, init.first().getVars().length, tool,
                    GpuCheckedExecutionPlan.select(tool, init.size(),
                            tool.getModelConfig().getCheckDeadlock(), live != null), null, live);
            for (int i = 0; i < init.size(); i++) {
                GpuModelWorkloadProbe.check(tool, init.elementAt(i));
                GpuCheckedAutoFrontier.appendInitial(init.elementAt(i));
            }
            GpuCheckedAutoFrontier.finishInitial();
            System.out.printf("RECURSION_PROBE_INIT ms=%.6f stats=%s%n",
                    (System.nanoTime() - start) / 1e6, Arrays.toString(GpuCheckedAutoFrontier.stats()));
            int depth = 0;
            while (depth < limit && GpuCheckedAutoFrontier.stats()[2] > 0) {
                long[] before = GpuCheckedAutoFrontier.stats();
                long sourceBytes = encodedBytes();
                long begin = System.nanoTime();
                GpuCheckedAutoFrontier.step();
                double wall = (System.nanoTime() - begin) / 1e6;
                long[] after = GpuCheckedAutoFrontier.stats();
                long generated = after[0] - before[0], accepted = after[1] - before[1];
                System.out.printf("RECURSION_PROBE_LAYER depth=%d sources=%d source_bytes=%d generated=%d accepted=%d duplicate_fraction=%.9f wall_ms=%.6f heap_used_bytes=%d stats=%s transfers=%s%n",
                        ++depth, before[2], sourceBytes, generated, accepted,
                        generated == 0 ? 0 : (double) (generated - accepted) / generated, wall,
                        ManagementFactory.getMemoryMXBean().getHeapMemoryUsage().getUsed(),
                        Arrays.toString(after), Arrays.toString(GpuCheckedAutoFrontier.transferStats()));
                System.out.flush();
            }
            boolean complete = GpuCheckedAutoFrontier.stats()[2] == 0;
            if (complete && live != null && live.finalCheck(tool) != 0)
                throw new AssertionError("final liveness failed");
            System.out.printf("RECURSION_PROBE_END full_model=%s depth=%d temporal_decision=%s%n",
                    complete, depth, complete && live != null ? "CHECKED" : "NOT_REQUESTED");
        } finally {
            AutoCloseable pipeline = (AutoCloseable) GpuCurrentFrontierOracle.field(
                    GpuTlaCheckedFrontier.class, "csrPipeline");
            if (pipeline != null) pipeline.close();
            GPUCheckedKernel.genericFrontierInit(0, 0, 0, 0, 0, false,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0,
                    0L, null, null, false, false, false, false);
            if (live != null) live.close();
        }
        System.exit(0);
    }
}
