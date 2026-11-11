package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Actual properties, visited-target failures and GPU-label JNI/CSR smoke checks. */
public final class GpuSharedRuntimeChecks {
    static void need(boolean condition, String reason) { if (!condition) throw new AssertionError(reason); }
    static void rejectContinuation(long depth) {
        for (boolean drain : new boolean[]{false, true}) {
            boolean rejected = false;
            try { if (drain) GpuCheckedAutoFrontier.drain(); else GpuCheckedAutoFrontier.step(); }
            catch (RuntimeException expected) { rejected = true; }
            System.out.println("SHARED_CONTINUATION operation=" + (drain ? "drain" : "step")
                    + " rejected=" + rejected + " state=" + GpuCheckedSemanticRuntime.state()
                    + " before=" + depth + " after=" + GpuCheckedAutoFrontier.stats()[3]);
            need(rejected && GpuCheckedSemanticRuntime.state() == GpuCheckedSemanticRuntime.State.FAILED
                    && GpuCheckedAutoFrontier.stats()[3] == depth, "FAILED runtime accepted continuation");
        }
    }
    public static void main(String[] args) throws Exception {
        String test = args[0]; boolean fairness = test.startsWith("fair-");
        boolean liveTest = test.equals("live") || test.equals("fair-live");
        String config = liveTest || test.equals("empty") ? "GGpuSharedLive" :
                test.equals("gpu-action") ? "GGpuSharedGpuAction" :
                test.equals("host-action") ? "GGpuSharedHostAction" :
                test.equals("accepted") ? "GGpuSharedHostReject" : "GGpuSharedCapacity";
        Path root = Paths.get(System.getProperty("java.io.tmpdir"));
        Path model = Paths.get("gpu_generic_tests").toAbsolutePath();
        if (test.equals("visited")) System.setProperty("tlc.gpu.generic.hash.capacity", "2");
        ToolIO.setUserDir(model.toString()); FP64.Init(80);
        String module = fairness ? "GGpuFairnessLabelsSmall" : "GGpuSharedChecks";
        if (fairness) config = module;
        FastTool tool = new FastTool("", module, config,
                new SimpleFilenameToStream(new String[]{model.toString()}), Tool.Mode.MC);
        LiveCheck live = tool.livenessIsTrue() ? null : new LiveCheck(tool,
                Files.createTempDirectory(root, "shared-live-").toString(), new DummyBucketStatistics());
        StateVec init = tool.getInitStates(); Throwable primary = null;
        try {
            GpuCheckedAutoFrontier.init(1024, init.first().getVars().length, tool,
                    GpuCheckedExecutionPlan.select(tool, init.size(), tool.getModelConfig().getCheckDeadlock(), live != null), null, live);
            for (int i = 0; i < init.size(); i++) GpuCheckedAutoFrontier.appendInitial(init.elementAt(i));
            GpuCheckedAutoFrontier.finishInitial();
            if (liveTest || test.equals("empty") || test.equals("fair-empty")) {
                Object pipeline = GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class, "csrPipeline");
                need(pipeline != null, "GPU-label asynchronous CSR path not enabled");
                need(GpuCheckedAutoFrontier.step() == (fairness ? 1 : 2) && GpuCheckedAutoFrontier.step() == 0, "finite graph");
                long depth = GpuCheckedAutoFrontier.stats()[3];
                if (test.endsWith("empty")) {
                    need(GpuCheckedAutoFrontier.step() == 0 && GpuCheckedAutoFrontier.stats()[3] == depth,
                            "terminal layer committed more than once");
                }
                long submitted = (Long)GpuCurrentFrontierOracle.field(pipeline, "submitted");
                long completed = (Long)GpuCurrentFrontierOracle.field(pipeline, "completed");
                need(submitted > 0 && submitted == completed, "CSR packet drain");
                int gpuResult = live.finalCheck(tool);
                LiveCheck cpu = new LiveCheck(tool, Files.createTempDirectory(root, "shared-cpu-live-").toString(), new DummyBucketStatistics());
                try {
                    Map<Long,TLCState> visited = new LinkedHashMap<>(); Deque<TLCState> queue = new ArrayDeque<>();
                    for (int i=0;i<init.size();i++) { TLCState s=init.elementAt(i); visited.put(s.fingerPrint(tool),s);queue.add(s);cpu.addInitState(tool,s,s.fingerPrint(tool)); }
                    while (!queue.isEmpty()) {
                        TLCState source=queue.remove();SetOfStates targets=new SetOfStates(16);
                        for (Action action:tool.getActions()) {
                            StateVec next=tool.getNextStates(action,source);
                            for (int i=0;i<next.size();i++) {
                                TLCState target=next.elementAt(i);targets.put(target);
                                if(visited.putIfAbsent(target.fingerPrint(tool),target)==null)queue.add(target);
                            }
                        }
                        targets.put(source);cpu.addNextStates(tool,new TLCState[]{source},new SetOfStates[]{targets});
                        need(visited.size()<=3,"CPU bound");
                    }
                    need(gpuResult == cpu.finalCheck(tool), "final SCC/tableau mismatch");
                } finally { cpu.close(); }
                System.out.println("SHARED_GPU_CSR_PASS packets=" + submitted + " completed=" + completed + " final_result=" + gpuResult);
            } else {
                if (test.endsWith("action")) need(GpuCheckedAutoFrontier.step() == 2, "first layer");
                long depth = GpuCheckedAutoFrontier.stats()[3]; boolean failed = false;
                try { GpuCheckedAutoFrontier.step(); } catch (RuntimeException expected) {
                    System.out.println("EXPECTED_PROPERTY_OR_CAPACITY " + expected); failed = true;
                }
                need(failed && GpuCheckedSemanticRuntime.state() == GpuCheckedSemanticRuntime.State.FAILED
                        && GpuCheckedAutoFrontier.stats()[3] == depth, "failure committed/fell back");
                System.out.println("SHARED_FAILURE_DETECTED case=" + test + " depth=" + depth);
                rejectContinuation(depth);
            }
            System.out.println("SHARED_RUNTIME_PASS case=" + test);
        } catch (Exception|Error error) { primary = error; throw error; }
        finally {
            try {
                AutoCloseable pipeline = (AutoCloseable)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"csrPipeline");
                if (pipeline != null) pipeline.close();
                GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
                if (live != null) live.close();
            } catch (Exception|Error cleanup) { if(primary!=null)primary.addSuppressed(cleanup);else throw cleanup; }
        }
    }
}
